import torch

# Instance reversible normalisation
def revin_norm(x, eps=1e-5):
    assert x.dim() >= 3, "revin_norm expects (B, C, ...) with at least 3 dims."
    # Reduce over all dims after the channel dim, keep (B, C, 1, ...).
    reduce_dims = tuple(range(2, x.dim()))
    mean = x.mean(dim=reduce_dims, keepdim=True).detach()
    stdev = torch.sqrt(
        x.var(dim=reduce_dims, keepdim=True, unbiased=False) + eps
        ).detach()
    x_norm = (x - mean) / stdev
    return x_norm, (mean, stdev)

def revin_norm_target(x, stats, eps=1e-5):
    """Standardize ``x`` using precomputed RevIN statistics."""
    mean, stdev = stats
    x_norm = (x - mean) / stdev
    return x_norm

def revin_denorm(x, stats, eps=1e-5):
    mean, stdev = stats
    return x * stdev + mean