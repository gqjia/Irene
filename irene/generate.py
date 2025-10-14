import torch
import torch.nn.functional as F
from typing import Optional, List
import numpy as np

from .model import Model
from .tokenizer import Tokenizer


def softmax_with_temperature(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    Apply temperature scaling to logits and return softmax probabilities.
    
    Args:
        logits: Raw model outputs of shape (..., vocab_size)
        temperature: Temperature parameter for scaling. Lower values make the distribution more peaked.
    
    Returns:
        Probability distribution after temperature scaling and softmax
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    
    scaled_logits = logits / temperature
    return F.softmax(scaled_logits, dim=-1)


def top_p_sampling(probs: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    """
    Apply nucleus (top-p) sampling to probability distribution.
    
    Args:
        probs: Probability distribution of shape (..., vocab_size)
        p: Cumulative probability threshold for nucleus sampling
    
    Returns:
        Modified probability distribution with low-probability tokens set to 0
    """
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    
    # Sort probabilities in descending order
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    
    # Calculate cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # Find the cutoff point where cumulative probability exceeds p
    # We keep tokens until we reach the threshold
    cutoff_mask = cumulative_probs <= p
    
    # Always keep at least the top token
    cutoff_mask[..., 0] = True
    
    # Zero out probabilities beyond the cutoff
    sorted_probs = sorted_probs * cutoff_mask.float()
    
    # Scatter back to original order
    filtered_probs = torch.zeros_like(probs)
    filtered_probs.scatter_(-1, sorted_indices, sorted_probs)
    
    # Renormalize
    filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)
    
    return filtered_probs


def sample_from_distribution(probs: torch.Tensor) -> torch.Tensor:
    """
    Sample a token from the probability distribution.
    
    Args:
        probs: Probability distribution of shape (..., vocab_size)
    
    Returns:
        Sampled token indices
    """
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def generate_text(
    model: Model,
    tokenizer: Tokenizer,
    prompt: str = "",
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    device: torch.device = torch.device('cuda')
) -> str:
    """
    Generate text from the language model.
    
    Args:
        model: The trained language model
        tokenizer: Tokenizer for encoding/decoding text
        prompt: Input prompt string
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Temperature for softmax scaling (lower = more deterministic)
        top_p: Threshold for nucleus sampling (None to disable)
        device: Device to run inference on
    
    Returns:
        Generated text string
    """
    model.eval()
    
    # Encode the prompt
    if prompt:
        input_ids = tokenizer.encode(prompt)
    else:
        # Start with empty sequence or a special start token if available
        input_ids = []
    
    # Convert to tensor
    if input_ids:
        input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
    else:
        # If no prompt, start with a random token or special token
        # For simplicity, we'll start with token 0
        input_tensor = torch.tensor([[0]], dtype=torch.long, device=device)
    
    generated_tokens = []
    
    # Get endoftext token id
    endoftext_token = None
    if '<|endoftext|>' in tokenizer.special_tokens:
        try:
            endoftext_token = tokenizer.token_to_idx[b'<|endoftext|>']
        except KeyError:
            endoftext_token = None
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Get model predictions
            logits = model(input_tensor)  # Shape: (batch_size, seq_len, vocab_size)
            
            # Get logits for the last position (next token prediction)
            next_token_logits = logits[0, -1, :]  # Shape: (vocab_size,)
            
            # Apply temperature scaling
            probs = softmax_with_temperature(next_token_logits, temperature)
            
            # Apply top-p sampling if specified
            if top_p is not None:
                probs = top_p_sampling(probs, top_p)
            
            # Sample next token
            next_token = sample_from_distribution(probs)
            next_token_id = next_token.item()
            
            # Check for end of text token
            if endoftext_token is not None and next_token_id == endoftext_token:
                break
            
            # Add to generated tokens
            generated_tokens.append(next_token_id)
            
            # Update input tensor for next iteration
            next_token_tensor = torch.tensor([[next_token_id]], dtype=torch.long, device=device)
            input_tensor = torch.cat([input_tensor, next_token_tensor], dim=1)
            
            # Truncate if sequence gets too long (to fit model's max_seq_len)
            max_seq_len = getattr(model, 'max_seq_len', 1024)
            if input_tensor.shape[1] > max_seq_len:
                input_tensor = input_tensor[:, -max_seq_len:]
    
    # Decode generated tokens
    if generated_tokens:
        generated_text = tokenizer.decode(generated_tokens)
        return prompt + generated_text
    else:
        return prompt


def generate_completion(
    model: Model,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_p: Optional[float] = None,
    device: torch.device = torch.device('cuda')
) -> str:
    """
    Generate a completion for the given prompt.
    
    This is a convenience function that wraps generate_text with a focus on completion.
    
    Args:
        model: The trained language model
        tokenizer: Tokenizer for encoding/decoding text
        prompt: Input prompt string
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Temperature for softmax scaling
        top_p: Threshold for nucleus sampling (None to disable)
        device: Device to run inference on
    
    Returns:
        Complete text (prompt + generated completion)
    """
    return generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        device=device
    )


if __name__ == '__main__':
    # Example usage
    import yaml
    from pathlib import Path
    
    # Load configuration
    config_path = Path(__file__).parent.parent / 'config' / 'base_0905.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    model_args = config['model_args']
    train_args = config['train_args']
    
    # Initialize tokenizer
    tokenizer = Tokenizer.from_files(
        vocab_filepath=train_args['vocab_filepath'],
        merges_filepath=train_args['merges_filepath']
    )
    
    # Initialize model
    device = torch.device(train_args['device'] if torch.cuda.is_available() else 'cpu')
    model = Model(
        d_model=model_args['embedding_dim'],
        num_heads=model_args['num_heads'],
        d_ff=model_args['ffn_dim'],
        theta=model_args['rope_theta'],
        max_seq_len=model_args['max_seq_len'],
        num_layers=model_args['num_layers'],
        vocab_size=model_args['vocab_size'],
        device=device
    ).to(device)
    
    # Example generations
    prompts = [
        "Once upon a time",
        "The little girl",
        "In a magical forest"
    ]
    
    print("=== Text Generation Examples ===")
    
    for i, prompt in enumerate(prompts):
        print(f"\nPrompt {i+1}: '{prompt}'")
        
        # Generate with different settings
        print("\n1. Default settings (temperature=1.0):")
        result1 = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=50,
            temperature=1.0,
            device=device
        )
        print(f"Result: {result1}")
        
        print("\n2. Lower temperature (temperature=0.7):")
        result2 = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=50,
            temperature=0.7,
            device=device
        )
        print(f"Result: {result2}")
        
        print("\n3. With nucleus sampling (top_p=0.9):")
        result3 = generate_completion(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=50,
            temperature=1.0,
            top_p=0.9,
            device=device
        )
        print(f"Result: {result3}")
        
        print("-" * 80)