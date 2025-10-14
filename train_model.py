#!/usr/bin/env python3
import os
import torch
import yaml
import wandb
import time
import glob
import numpy as np
import torch.nn.functional as F

from datetime import datetime
from tqdm import tqdm
from loguru import logger

from irene.model import Model
from irene.optimizer import AdamW, cosine_scheduler, gradient_clipping
from irene.trainer import data_loading, save_checkpoint
from irene.tokenizer import Tokenizer


def tokenize_dataset_and_save(file_path: str, save_path: str, tokenizer: Tokenizer) -> np.ndarray:
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    dataset = np.array(tokenizer.encode(text, parallel=True))
    dataset_saved = np.memmap(save_path, dtype=np.int32, mode='write', shape=len(dataset))
    dataset_saved[:] = dataset
    del dataset_saved


def manage_checkpoints(checkpoint_dir, max_checkpoints=10):
    checkpoint_pattern = os.path.join(checkpoint_dir, "checkpoint_step_*.pt")
    checkpoint_files = glob.glob(checkpoint_pattern)
    
    if len(checkpoint_files) <= max_checkpoints:
        return

    checkpoint_files.sort(key=os.path.getmtime, reverse=True)
    files_to_delete = checkpoint_files[max_checkpoints:]
    for file_path in files_to_delete:
        try:
            os.remove(file_path)
            logger.info(f"删除旧检查点: {file_path}")
        except OSError as e:
            logger.warning(f"删除检查点失败 {file_path}: {e}")
    torch.cuda.empty_cache()


def evaluate(model, val_data, args, device):
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for _ in range(min(100, len(val_data) // (args['batch_size'] * args['context_length']))):
            inputs, targets = data_loading(val_data, args['batch_size'], args['context_length'], device)
            logits = model(inputs)
            logits = logits.view(-1, logits.size(-1))
            targets = targets.view(-1)
            loss = F.cross_entropy(logits, targets)
            total_loss += loss.item()
            num_batches += 1

            del inputs, targets, logits, loss

    torch.cuda.empty_cache()
    model.train()
    return total_loss / num_batches if num_batches > 0 else 0.0


def main(args):
    project = "irene-llm-training"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_args, train_args = args['model_args'], args['train_args']
    run_name = f"irene_{model_args['embedding_dim']}d_{model_args['num_layers']}L_{timestamp}"
    checkpoint_dir = os.path.join(train_args['checkpoint_dir'], project, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    vocab_size = model_args.get('vocab_size', 10000)
    d_model = model_args['embedding_dim']
    num_layers = model_args['num_layers']
    d_ff = model_args['ffn_dim'] if 'ffn_dim' in model_args else int(8 / 3 * d_model)

    param_count = (
        vocab_size * d_model +  # embedding
        num_layers * (4 * d_model * d_model + 2 * d_model * d_ff + 6 * d_model) +  # transformer layers
        vocab_size * d_model  # output layer
    )

    run = wandb.init(
        project=project,
        name=run_name,
        config={
            **args,
            "model_params_count": param_count,
            "model_params_M": round(param_count / 1e6, 2),
            "timestamp": timestamp,
            "framework": "pytorch",
            "model_type": "transformer"
        },
        tags=["transformer", "llm", f"{num_layers}layers", f"{d_model}dim"],
        notes=f"Training Irene LLM with {num_layers} layers, {d_model} embedding dim, ~{param_count/1e6:.1f}M parameters"
    )
    
    device = train_args['device']
    logger.info(f"开始实验: {run_name}")
    logger.info(f"预估模型参数数量: {param_count:,} (~{param_count/1e6:.1f}M)")

    tokenizer = Tokenizer.from_files(train_args['vocab_filepath'], train_args['merges_filepath'], special_tokens=['<|endoftext|>'])
    model_args['vocab_size'] = tokenizer.vocab_size

    if not os.path.exists(train_args['train_dataset_tokenized_file_path']):
        tokenize_dataset_and_save(train_args['train_dataset_file_path'], train_args['train_dataset_tokenized_file_path'], tokenizer)
    if not os.path.exists(train_args['valid_dataset_tokenized_file_path']):
        tokenize_dataset_and_save(train_args['valid_dataset_file_path'], train_args['valid_dataset_tokenized_file_path'], tokenizer)

    train_dataset = np.memmap(train_args['train_dataset_tokenized_file_path'], dtype=np.int32, mode='r')
    valid_dataset = np.memmap(train_args['valid_dataset_tokenized_file_path'], dtype=np.int32, mode='r')

    model = Model(
        d_model=d_model,
        num_heads=model_args['num_heads'],
        d_ff=d_ff,
        theta=model_args['rope_theta'],
        max_seq_len=model_args['max_seq_len'],
        num_layers=model_args['num_layers'],
        vocab_size=model_args['vocab_size'],
        device=device
    ).to(device)

    wandb.watch(model, log="all", log_freq=100)

    actual_param_count = sum(p.numel() for p in model.parameters())
    wandb.config.update({"actual_params_count": actual_param_count, "actual_params_M": round(actual_param_count / 1e6, 2)})
    logger.info(f"实际模型参数数量: {actual_param_count:,} (~{actual_param_count/1e6:.1f}M)")
 
    optimizer = AdamW(model.parameters(), lr=train_args['lr'], weight_decay=train_args['weight_decay'])

    context_length = model_args['max_seq_len']
    train_args['context_length'] = context_length
    steps_per_epoch = len(train_dataset) // (train_args['batch_size'] * context_length)
    total_steps = steps_per_epoch * train_args['epochs']

    logger.info(f"开始训练: {train_args['epochs']} epochs, {steps_per_epoch} steps/epoch, 总共 {total_steps} steps")
    logger.info(f"模型参数: vocab_size={model_args['vocab_size']}, d_model={model_args['embedding_dim']}, layers={model_args['num_layers']}")

    training_start_time = time.time()

    best_val_loss = float('inf')
    steps_since_improvement = 0
    
    model.train()
    global_step = 0
    for epoch in range(train_args['epochs']):
        epoch_loss = 0.0
        epoch_steps = 0
        epoch_start_time = time.time()

        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch+1}/{train_args['epochs']}")
        for step_in_epoch, _ in enumerate(pbar):
            inputs, targets = data_loading(train_dataset, train_args['batch_size'], context_length, device)
            logits = model(inputs)

            logits = logits.view(-1, logits.size(-1))  # [batch_size * seq_len, vocab_size]
            targets = targets.view(-1)  # [batch_size * seq_len]
            loss = F.cross_entropy(logits, targets)

            optimizer.zero_grad()
            loss.backward()

            gradient_clipping(model.parameters(), train_args['max_grad_norm'])

            lr = cosine_scheduler(
                global_step,
                train_args['lr'], 
                train_args['lr'] * 0.1,
                train_args['warmup_steps'],
                total_steps - train_args['warmup_steps']
            )

            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            optimizer.step()

            epoch_loss += loss.item()
            epoch_steps += 1
            global_step += 1

            total_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'))  # 计算梯度范数
            loss_value = loss.item()
            del inputs, targets, logits, loss

            pbar.set_postfix({
                'loss': f'{loss_value:.4f}',
                'lr': f'{lr:.2e}',
                'step': global_step,
                'grad_norm': f'{total_grad_norm:.3f}'
            })

            log_dict = {
                "train/loss": loss_value,
                "train/lr": lr,
                "train/grad_norm": total_grad_norm,
                "train/epoch": epoch,
                "train/step_in_epoch": step_in_epoch,
                "train/global_step": global_step,
                "train/tokens_seen": global_step * train_args['batch_size'] * context_length,
                "system/epoch_progress": (step_in_epoch + 1) / steps_per_epoch,
                "system/training_time_hours": (time.time() - training_start_time) / 3600
            }

            if global_step % 100 == 0:
                perplexity = torch.exp(torch.tensor(loss_value)).item()
                log_dict.update({
                    "train/perplexity": perplexity,
                    "train/bits_per_token": loss_value / np.log(2)
                })
                del perplexity

            wandb.log(log_dict)

            if global_step % 1000 == 0:
                val_loss = evaluate(model, valid_dataset, train_args, device)
                val_perplexity = torch.exp(torch.tensor(val_loss)).item()
        
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    steps_since_improvement = 0
                else:
                    steps_since_improvement += 1000

                logger.info(f"Step {global_step}: train_loss={loss_value:.4f}, val_loss={val_loss:.4f}, lr={lr:.2e}")

                wandb.log({
                    "val/loss": val_loss,
                    "val/perplexity": val_perplexity,
                    "val/bits_per_token": val_loss / np.log(2),
                    "val/best_loss": best_val_loss,
                    "val/steps_since_improvement": steps_since_improvement,
                })
                del val_loss, val_perplexity

                checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_step_{global_step}.pt")
                save_checkpoint(model, optimizer, global_step, checkpoint_path)
                manage_checkpoints(checkpoint_dir, max_checkpoints=10)
                logger.info(f"保存检查点: {checkpoint_path}")

                if is_best:
                    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
                    save_checkpoint(model, optimizer, global_step, best_model_path)
                    logger.info(f"发现更好的模型，已保存检查点: {best_model_path}")

        avg_epoch_loss = epoch_loss / epoch_steps
        val_loss = evaluate(model, valid_dataset, train_args, device)
        epoch_time = time.time() - epoch_start_time

        epoch_log = {
            "epoch_summary/epoch": epoch + 1,
            "epoch_summary/train_loss": avg_epoch_loss,
            "epoch_summary/val_loss": val_loss,
            "epoch_summary/train_perplexity": np.exp(avg_epoch_loss),
            "epoch_summary/val_perplexity": np.exp(val_loss),
            "epoch_summary/epoch_time_minutes": epoch_time / 60,
            "epoch_summary/steps_per_second": steps_per_epoch / epoch_time,
            "epoch_summary/tokens_per_second": (steps_per_epoch * train_args['batch_size'] * context_length) / epoch_time,
            "system/total_training_time_hours": (time.time() - training_start_time) / 3600,
        }

        wandb.log(epoch_log)
        logger.info(f"Epoch {epoch+1} 完成: avg_loss={avg_epoch_loss:.4f}, val_loss={val_loss:.4f}, 用时={epoch_time/60:.1f}分钟")

    total_training_time = time.time() - training_start_time
    final_stats = {
        "training_summary/total_steps": global_step,
        "training_summary/total_epochs": train_args['epochs'],
        "training_summary/total_training_time_hours": total_training_time / 3600,
        "training_summary/total_tokens_processed": global_step * train_args['batch_size'] * context_length,
        "training_summary/best_val_loss": best_val_loss,
        "training_summary/final_val_loss": val_loss,
        "training_summary/avg_tokens_per_second": (global_step * train_args['batch_size'] * context_length) / total_training_time
    }

    wandb.log(final_stats)
    logger.info(f"训练完成！")
    logger.info(f"总训练时间: {total_training_time/3600:.2f} 小时")
    logger.info(f"最佳验证损失: {best_val_loss:.4f}")
    logger.info(f"平均处理速度: {(global_step * train_args['batch_size'] * context_length) / total_training_time:.0f} tokens/秒")
    wandb.finish()
    logger.info("wandb 运行已结束")


if __name__ == "__main__":
    config = yaml.load(open("config/base_0910.yaml", "r"), Loader=yaml.FullLoader)
    main(config)
