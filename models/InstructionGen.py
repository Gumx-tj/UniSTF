"""Two-token instruction generator."""
import torch
import torch.nn as nn

class InstructionGenerator(nn.Module):
    def __init__(self, d_model, num_heads=8):
        super().__init__()
        self.cross_attn_pos = nn.MultiheadAttention(
            d_model, num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attn_pool = nn.MultiheadAttention(
            d_model, num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.st_proj = nn.Linear(d_model, d_model)
        self.norm_st = nn.LayerNorm(d_model)

        self.pos_instr   = nn.Parameter(torch.randn(2, d_model) * 0.02)

    def forward(self, st_bg_vis, fused_vis):
        """Build instruction tokens.
        Args:
            st_bg_vis: Spatio-temporal background features, shape (B, P_vis, E).
            fused_vis: Fused visual features, shape (B, P_fused, E).
        Returns:
            Instruction tokens of shape (B, 2, E).
        """
        B, P_vis, E = st_bg_vis.shape
        attn_out, _ = self.cross_attn_pos(
            query=st_bg_vis,
            key=fused_vis,
            value=fused_vis,
        )
        attn_out = self.norm1(attn_out)
        # Pool attended tokens into a single summary token.
        pool_q = self.pool_query.expand(B, -1, -1)
        summary, _ = self.cross_attn_pool(
            query=pool_q,
            key=attn_out,
            value=attn_out,
        )
        # Global ST background
        st_global = self.st_proj(st_bg_vis)
        st_global = st_global.mean(dim=1, keepdim=True)

        # Concatenate and add positional embeddings.
        instr = torch.cat([summary, st_global], dim=1)   # [B, 2, E]
        instr = instr + self.pos_instr.unsqueeze(0)
        return instr