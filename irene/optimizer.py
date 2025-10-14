import math
import torch

from torch.optim import Optimizer
from typing import Optional, Callable


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = torch.max(x, dim=dim, keepdim=True)[0]
    x_shifted = x - x_max
    exp_x = torch.exp(x_shifted)
    sum_exp = torch.sum(exp_x, dim=dim, keepdim=True)
    return exp_x / sum_exp


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor):
    logits = softmax(logits, dim=-1)
    log_probs = torch.log(logits)
    loss = -torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return loss.mean()


def perplexity(logits: torch.Tensor, targets: torch.Tensor):
    loss = cross_entropy_loss(logits, targets)
    return torch.exp(loss)


class SGD(Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError("Learning rate must be greater than 0")
        default = {"lr": lr}
        super().__init__(params, default)

    def step(self, closure: Optional[Callable] = None):
        loss = closure() if closure else None
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        return loss


class AdamW(Optimizer):
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-2):
        if lr < 0:
            raise ValueError("Learning rate must be greater than 0")
        default = {"lr": lr, "beta1": beta1, "beta2": beta2, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, default)
    
    def step(self, closure: Optional[Callable] = None):
        loss = closure() if closure else None
        for group in self.param_groups:
            alpha = group['lr']
            beta1 = group['beta1']
            beta2 = group['beta2']
            eps = group['eps']
            weight_decay = group['weight_decay']
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                    state['exp_avg_sq'] = torch.zeros_like(p.data)
                step = state['step']
                exp_avg = state['exp_avg']
                exp_avg_sq = state['exp_avg_sq']
                grad = p.grad.data
                step += 1
                exp_avg = beta1 * exp_avg + (1 - beta1) * grad
                exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad ** 2
                alpha_t = alpha * math.sqrt(1 - beta2 ** step) / (1 - beta1 ** step)
                p.data -= alpha_t * exp_avg / (torch.sqrt(exp_avg_sq) + eps)
                p.data -= alpha * weight_decay * p.data
                state['step'] = step
                state['exp_avg'] = exp_avg
                state['exp_avg_sq'] = exp_avg_sq
            return loss


def cosine_scheduler(t: int, alpha_max: float, alpha_min: float, t_warmup: int, t_cycle: int):
    if t < t_warmup:
        return alpha_max * t / t_warmup
    if t < t_warmup + t_cycle:
        return alpha_min + (alpha_max - alpha_min) * (1 + math.cos(math.pi * (t - t_warmup) / t_cycle)) / 2
    return alpha_min


def gradient_clipping(parameters, max_norm: float, eps: float = 1e-6):
    gradients = []
    for p in parameters:
        if p.grad is not None:
            gradients.append(p.grad.view(-1))
    if not gradients:
        return
    total_norm = torch.norm(torch.cat(gradients), 2)
    clip_coef = max_norm / (total_norm + eps)
    if total_norm > max_norm:
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(clip_coef)
    # del total_norm,  gradients
    # torch.cuda.empty_cache()


if __name__ == "__main__":
    # Test cross-entropy loss and perplexity
    logits = torch.randn(10, 1000)
    targets = torch.randint(0, 1000, (10,))
    loss = cross_entropy_loss(logits, targets)
    print(f"Cross-entropy loss: {loss}")
    
    ppl = perplexity(logits, targets)
    print(f"Perplexity: {ppl}")
    
    # Test SGD optimizer
    print("\n=== Testing SGD ===")
    weight_sgd = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt_sgd = SGD([weight_sgd], lr=1e0)
    for i in range(5):
        opt_sgd.zero_grad()
        loss = (weight_sgd ** 2).mean()
        print(f"SGD Step {i+1}, Loss: {loss.cpu().item():.6f}")
        loss.backward()
        opt_sgd.step()
    
    # Test AdamW optimizer
    print("\n=== Testing AdamW ===")
    weight_adamw = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt_adamw = AdamW([weight_adamw], lr=1e-1, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-2)
    for i in range(5):
        opt_adamw.zero_grad()
        loss = (weight_adamw ** 2).mean()
        print(f"AdamW Step {i+1}, Loss: {loss.cpu().item():.6f}")
        loss.backward()
        opt_adamw.step()
    
    print("\n=== Optimizer Comparison ===")
    print(f"Final SGD weight norm: {weight_sgd.norm().item():.6f}")
    print(f"Final AdamW weight norm: {weight_adamw.norm().item():.6f}")
    
    # Test gradient clipping
    print("\n=== Testing Gradient Clipping ===")
    
    # Create a simple model with large gradients
    weight = torch.nn.Parameter(torch.randn(5, 5))
    
    # Create a loss that will produce large gradients
    loss = (weight * 100).sum()  # Large multiplier to create large gradients
    loss.backward()
    
    print(f"Before clipping - gradient norm: {weight.grad.norm().item():.6f}")
    
    # Apply gradient clipping with max_norm = 1.0
    gradient_clipping([weight], max_norm=1.0)
    
    print(f"After clipping - gradient norm: {weight.grad.norm().item():.6f}")
    print(f"Expected: close to 1.0 (should be slightly less due to epsilon)")
    
    # Test with no gradients
    weight_no_grad = torch.nn.Parameter(torch.randn(3, 3))
    print(weight_no_grad)
    gradient_clipping([weight_no_grad], max_norm=1.0)  # Should handle gracefully
    print("Gradient clipping with no gradients: OK")
    print(weight_no_grad)
