import torch
from typing import Tuple

def random_masking(
    x: torch.Tensor,
    mask_ratio: float,
    patch_t_his: int,
    patch_t_pre: int,
    mode: str = "training",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform per-sample random masking by shuffling.

    Behavior by mode:
        - 'training' / 'training_valid': random masking with ratio ``mask_ratio``.
        - 'turning' / 'turning_valid' / 'inference': causal masking,
          keep all historical patches and all prediction patches.

    Args:
        x: Input tensor of shape (N, L, D).
        mask_ratio: Fraction of tokens to mask (training modes only).
        patch_t_his: Number of historical temporal patches.
        patch_t_pre: Number of prediction temporal patches.
        mode: One of 'training', 'training_valid', 'turning',
            'turning_valid', 'inference'.

    Returns:
        x_masked: Kept tokens, shape (N, len_keep, D).
        mask: Binary mask of shape (N, L); 0 = keep, 1 = remove.
        ids_restore: Indices to restore original order, shape (N, L).
        ids_keep: Indices of kept tokens, shape (N, len_keep).
    """
    N, L, D = x.shape
    if mode in ("training", "training_valid"):
        len_keep = int(L * (1 - mask_ratio))
        if mode == "training_valid":
            torch.manual_seed(1111)
        his_noise = torch.rand(N, len_keep, device=x.device)
        pre_noise = torch.rand(N, L-len_keep, device=x.device)
    else:
        # Causal masking: deterministic ordering keeps all tokens.
        len_keep = int(L * patch_t_his / (patch_t_his + patch_t_pre))
        his_noise = (
            torch.arange(len_keep, device=x.device, dtype=x.dtype) / max(len_keep, 1)
        ).unsqueeze(0).repeat(N, 1)
        pre_noise = (
            torch.arange(1, L - len_keep + 1, device=x.device, dtype=x.dtype)
        ).unsqueeze(0).repeat(N, 1)

    noise = torch.cat((his_noise, pre_noise), dim=1)
    ids_shuffle = torch.argsort(noise, dim=1)  # Small noise = keep.
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    ids_keep = ids_shuffle[:, :len_keep]
    x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

    # Build binary mask: 0 = keep, 1 = remove.
    mask = torch.ones(N, L, device=x.device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return x_masked, mask, ids_restore, ids_keep

def mix_masking(
    x: torch.Tensor,
    mask_ratio_rand: float,
    len_his: int,
    len_pre: int,
    t_patch_size: int,
    mode: str = "training",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wrapper for ``random_masking`` using raw sequence lengths."""
    patch_t_his = len_his // t_patch_size
    patch_t_pre = len_pre // t_patch_size
    assert x.shape[1] % (patch_t_his + patch_t_pre) == 0, (
        "Token length must be divisible by total temporal patches."
    )
    return random_masking(x, mask_ratio_rand, patch_t_his, patch_t_pre, mode)


def random_restore(
    x: torch.Tensor,
    ids_restore: torch.Tensor,
    N: int,
    T: int,
    H: int,
    W: int,
    mask_token: torch.Tensor,
) -> torch.Tensor:
    """Restore masked tokens to the original token order."""
    num_masked = T * H * W - x.shape[1]
    mask_tokens = mask_token.repeat(N, num_masked, 1)
    x_ = torch.cat([x, mask_tokens], dim=1)
    x_ = torch.gather(
        x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x_.shape[2])
    )
    return x_