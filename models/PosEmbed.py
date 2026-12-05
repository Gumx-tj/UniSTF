"""Sinusoidal positional embeddings for spatio-temporal patches."""
import torch
import torch.nn as nn
import numpy as np

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    #print('emb shape is {}'.format(emb.shape))
    return emb

def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb

# 栅格位置编码，2D
def get_2d_sincos_pos_embed(embed_dim, Hgrid_size1, Wgrid_size2):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim]
    """
    grid_h = np.arange(Hgrid_size1, dtype=np.float32)
    grid_w = np.arange(Wgrid_size2, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, Hgrid_size1, Wgrid_size2])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    return pos_embed

def get_weights_sincos(num_t_patch, Hgrid_size1, Wgrid_size2,d_model):
    # initialize (and freeze) pos_embed by sin-cos embedding

    pos_embed = get_2d_sincos_pos_embed(d_model,Hgrid_size1,Wgrid_size2)
    pos_embed_spatial = nn.Parameter(torch.zeros(1, Hgrid_size1 * Wgrid_size2, d_model))
    pos_embed_spatial.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

    pos_temporal_emb = get_1d_sincos_pos_embed_from_grid(d_model, np.arange(num_t_patch, dtype=np.float32))
    pos_embed_temporal = nn.Parameter(torch.zeros(1, num_t_patch, d_model))
    pos_embed_temporal.data.copy_(torch.from_numpy(pos_temporal_emb).float().unsqueeze(0))

    pos_embed_spatial.requires_grad = False
    pos_embed_temporal.requires_grad = False

    return pos_embed_spatial, pos_embed_temporal

# batch : B * C
def pos_embedding(batch,embed3d_size,d_model,ids_keep):
    pos_embed_spatial, pos_embed_temporal = get_weights_sincos(embed3d_size[0], embed3d_size[1],embed3d_size[2],d_model)
    pos_embed = pos_embed_spatial.repeat(1, embed3d_size[0], 1
            ) + torch.repeat_interleave(pos_embed_temporal,embed3d_size[1] * embed3d_size[2],dim=1)
    pos_embed = pos_embed.expand(batch, -1, -1).to(ids_keep.device)
    pos_embed_unmask = torch.gather(pos_embed,dim=1,index=ids_keep.unsqueeze(-1).expand(-1, -1, pos_embed.shape[2]))
    return pos_embed, pos_embed_unmask