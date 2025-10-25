import torch


def create_padding_mask(seq_lens: torch.Tensor, max_len: int) -> torch.Tensor:
    """Creates padding mask (batch_size, seq_len) where True indicates valid tokens."""
    return torch.arange(max_len, device=seq_lens.device)[None, :] < seq_lens[:, None]


def create_causal_mask(seq_len: int) -> torch.Tensor:
    """Creates a boolean causal mask (seq_len, seq_len) where True indicates allowed attention."""
    upper = torch.triu(torch.ones(seq_len, seq_len, device='cpu'), diagonal=1).bool()
    return ~upper.to(torch.bool)


def combine_masks(padding_mask: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
    """Combines padding (B, L) and causal (L, L) into (B, L, L)."""
    return padding_mask.unsqueeze(-1) & causal_mask


def get_sequence_lengths(sequences: torch.Tensor, padding_value: int = 0) -> torch.Tensor:
    """Estimate lengths from padded sequences of shape (B, L, *)."""
    mask = sequences != padding_value
    lengths = mask.sum(dim=tuple(range(1, mask.dim())))
    return lengths


