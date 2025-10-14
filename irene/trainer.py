import os
import torch
import numpy as np

from typing import Tuple, Union, BinaryIO, IO


def data_loading(x: np.ndarray, batch_size: int, context_length: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    if len(x) < context_length + 1:
        raise ValueError(f"数据长度 {len(x)} 对于上下文长度 {context_length} 来说太短")

    max_start_idx = len(x) - context_length
    start_indices = np.random.randint(0, max_start_idx, size=batch_size)
    input_sequences = np.zeros((batch_size, context_length), dtype=np.int64)
    target_sequences = np.zeros((batch_size, context_length), dtype=np.int64)
    for i, start_idx in enumerate(start_indices):
        end_idx = start_idx + context_length
        input_sequences[i] = x[start_idx:end_idx]
        target_sequences[i] = x[start_idx + 1:end_idx + 1]
    input_tensor = torch.from_numpy(input_sequences).to(device)
    target_tensor = torch.from_numpy(target_sequences).to(device)
    return input_tensor, target_tensor


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: Union[str, os.PathLike, BinaryIO, IO[bytes]]) -> None:
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(checkpoint, out)
    del checkpoint
    torch.cuda.empty_cache()


def load_checkpoint(src: Union[str, os.PathLike, BinaryIO, IO[bytes]], model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> int:
    checkpoint = torch.load(src, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['iteration']
