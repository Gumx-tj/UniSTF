import torch
import torch.nn as nn
import torch.nn.functional as F

def zero_pad_to_patch_size(x, patch_size):
    H, W = x.shape[-2:]
    P_H, P_W = patch_size
    pad_H = (P_H - H % P_H) % P_H
    pad_W = (P_W - W % P_W) % P_W
    x = F.pad(x, (0, pad_W, 0, pad_H), mode='constant', value=0)
    return x

def pad_to_patch_size(x, patch_size, pad_value=-1):
    """Pad the spatial dimensions (H, W) so they are divisible by the patch size."""
    H, W = x.shape[-2:]
    P_H, P_W = patch_size
    # Calculate the number of rows and columns to pad
    pad_H = (P_H - H % P_H) % P_H
    pad_W = (P_W - W % P_W) % P_W
    # Pad spatial dimensions
    x = F.pad(x, (0, pad_W, 0, pad_H), mode='constant', value=pad_value)
    return x

class TokenEmbedding(nn.Module):
    """Generic Token Embedding layer. Maps flattened spatio-temporal patches to the d_model dimension."""

    def __init__(self, d_model=512, t_patch_size=2, patch_sizeH=2, patch_sizeW=2):
        super(TokenEmbedding, self).__init__()
        self.proj = nn.Linear(t_patch_size * patch_sizeH * patch_sizeW, d_model)
        # Embedded variant
        # self.proj = nn.Sequential(
        #     nn.Linear(t_patch_size * patch_sizeH * patch_sizeW, 192), # 192 for aligning embedding module parameters
        #     nn.GELU(),
        #     nn.Linear(192, d_model))

    def forward(self, x):
        # x: [B, C, S, P_t*P_s]
        return self.proj(x)


class TemporalLinEmbed(nn.Module):
    """Temporal feature encoder: normalizes inputs, then extracts temporal patch features via a linear layer and 1D convolution."""

    def __init__(self, tem_dim, d_model, t_patch_size=1):
        super(TemporalLinEmbed, self).__init__()
        self.time_embed = nn.Linear(tem_dim, d_model)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.timeconv1 = nn.Conv1d(
            in_channels=d_model, out_channels=d_model,
            kernel_size=t_patch_size, stride=t_patch_size
        )

    def forward(self, x, time_top):
        # x: [B, T, tem_dim], time_top: maximum values for each temporal attribute
        divisors = time_top[0].to(x.device, dtype=x.dtype)
        x = x / divisors  # Normalization
        x = self.leaky_relu(self.time_embed(x)).transpose(1, 2)  # [B, d_model, T]
        x = self.timeconv1(x).transpose(1, 2)  # [B, T', d_model]
        return x


class GDpoi_embedding(nn.Module):
    """POI feature encoder: extracts spatial patch features using 2D convolution."""

    def __init__(self, d_model, gdPOI_dim=11, patch_sizeH=2, patch_sizeW=2):
        super(GDpoi_embedding, self).__init__()
        kernel_size = (patch_sizeH, patch_sizeW)
        self.tokenConv = nn.Conv2d(
            in_channels=gdPOI_dim, out_channels=d_model,
            kernel_size=kernel_size, stride=kernel_size
        )

    def forward(self, x):
        # Handle both 3D [C, H, W] and 4D [B, C, H, W] inputs
        if x.dim() == 3:
            x = x.unsqueeze(0)
        # [B, d_model, H', W'] -> [B, d_model, P_s] -> [B, P_s, d_model]
        x = self.tokenConv(x).flatten(2).transpose(1, 2)
        return x


class STdataEmbedding(nn.Module):
    """Joint Embedding module for spatio-temporal and POI features."""

    def __init__(self, d_model, tem_dim=6, gdPOI_dim=11, t_patch_size=2, patch_sizeH=4, patch_sizeW=4):
        super(STdataEmbedding, self).__init__()
        self.patch_sizeH, self.patch_sizeW = patch_sizeH, patch_sizeW
        self.poi_embedding = GDpoi_embedding(d_model, gdPOI_dim, patch_sizeH, patch_sizeW)
        self.temporal_embedding = TemporalLinEmbed(tem_dim, d_model, t_patch_size)

        # Unified weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv3d):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv1d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)

    def forward(self, x_time, time_top, x_poi):
        # 1. Pad POI features for spatial alignment
        x_poi = pad_to_patch_size(x_poi, (self.patch_sizeH, self.patch_sizeW))
        # 2. Extract temporal and POI features separately
        TimeEmb = self.temporal_embedding(x_time, time_top)  # [B, P_t, E]
        PoiEmb = self.poi_embedding(x_poi)  # [B, P_s, E]
        return TimeEmb, PoiEmb


def STA_reshape(x,t_patch_size, patch_sizeH, patch_sizeW):
    '''x : B,C,P,l*h*w
    '''
    patches = x.view(x.shape[0], x.shape[1], -1, t_patch_size, patch_sizeH, patch_sizeW)
    patches_t1 = patches.mean(dim=[-1]).reshape(patches.shape[0], patches.shape[1], patches.shape[2], -1)
    patches_t2 = patches.mean(dim=[-2]).reshape(patches.shape[0], patches.shape[1], patches.shape[2], -1)
    patches_s = patches.mean(dim=[-3]).reshape(patches.shape[0], patches.shape[1], patches.shape[2], -1)
    patches_t3 = patches.mean(dim=[-3, -1])
    patches_t4 = patches.mean(dim=[-3, -2])
    patches_s1 = patches.mean(dim=[-2, -1])  # [B, C, num_patches, 1]
    patches_all = patches.mean(dim=[-3, -2, -1]).unsqueeze(-1)
    patches = torch.cat([patches_all, patches_t3, patches_t4, patches_s1, patches_t1, patches_t2, patches_s], dim=-1)
    return patches
