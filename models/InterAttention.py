import torch
import torch.nn as nn
from functools import partial
import copy
import math

def clones(module: nn.Module, n: int) -> nn.ModuleList:
    """Return n identical (deep-copied) layers."""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])

def generate_cross_channel_mask(num_channels: int, patches_per_channel: int) -> torch.Tensor:
    domain_tensor = torch.tensor([i + 1 for i in range(num_channels) for _ in range(patches_per_channel)])
    domain_matrix = domain_tensor.view(-1, 1) * domain_tensor.view(1, -1)
    mask = torch.where(domain_matrix == domain_matrix.diagonal(), torch.zeros_like(domain_matrix), domain_matrix)
    return mask

def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e8)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dp=0.2):
        "Take in model size and number of heads."
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dp)

    def forward(self, hidden_states, mask=None):
        nbatches = hidden_states.size(0)
        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (hidden_states, hidden_states, hidden_states))]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        # 3) "Concat" using a view and apply a final linear.
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)


class cross_stAtten(nn.Module):
    def __init__(self, embed_dim, heads, norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super(cross_stAtten, self).__init__()
        self.embed_dim = embed_dim
        self.self_attn_ct = MultiHeadedAttention(heads, embed_dim)
        self.self_attn_cs = MultiHeadedAttention(heads, embed_dim)
        self.c_norm = clones(norm_layer(embed_dim), 2)
        self.dropout = nn.Dropout(p=0.1)
        self.fc = clones(nn.Linear(embed_dim, embed_dim), 2)
        self.gelu = nn.ReLU()

    def forward(self, hidden_states, domain_c, patch_size):
        # hidden_states original shape: B*C,T_his*H*W,E
        T_his, H, W = patch_size
        # cross-domain temporal
        hidden_states = hidden_states.reshape(-1, domain_c, T_his, H, W, self.embed_dim)
        nbatches = hidden_states.shape[0]
        hidden_states = hidden_states.permute(0, 3, 4, 1, 2, 5).reshape(-1, domain_c * T_his, self.embed_dim)
        mask = generate_cross_channel_mask(domain_c, T_his).to(hidden_states)
        residual = hidden_states
        hidden_states = self.c_norm[0](hidden_states)
        hidden_states = self.self_attn_ct(hidden_states=hidden_states, mask=mask)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states  # B*H*W,C*T_his,E

        residual = hidden_states
        hidden_states = self.dropout(self.gelu(self.fc[0](hidden_states)))
        hidden_states = residual + hidden_states

        # cross domain spatial
        hidden_states = hidden_states.reshape(nbatches, H, W, domain_c, T_his, -1).permute(0, 4, 3, 1, 2, 5
                                                       ).reshape(-1,domain_c * H * W,self.embed_dim)
        mask = generate_cross_channel_mask(domain_c, H * W).to(hidden_states)
        residual = hidden_states
        hidden_states = self.c_norm[1](hidden_states)
        hidden_states = self.self_attn_cs(hidden_states=hidden_states, mask=mask)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states  # B*T_his,C*H*W,E

        # MLP
        hidden_states = hidden_states.reshape(nbatches, T_his, domain_c, H, W, -1).permute(0, 2, 1, 3, 4, 5
                                                        ).reshape(-1,T_his * H * W,self.embed_dim)
        residual = hidden_states
        hidden_states = self.dropout(self.gelu(self.fc[1](hidden_states)))
        hidden_states = residual + hidden_states  # B*C,T_his*H*W,E
        return hidden_states


class Cross_ST(nn.Module):
    def __init__(self, embed_dim, cross_atten_layers, heads):
        super(Cross_ST, self).__init__()
        self.CrossST_layers = nn.ModuleList([cross_stAtten(embed_dim, heads) for i in range(cross_atten_layers)])

    def forward(self, x_unmask, domain_c, patch_size):
        for encoder_layer in self.CrossST_layers:
            x_unmask = encoder_layer(x_unmask, domain_c, patch_size)
        return x_unmask