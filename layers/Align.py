import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

"""
Input: [B*N, Patch_num, d_model] [num_tokens, llm_dim]
Output: [B*N, patch_num, d_model]
"""
class Reprogramming(nn.Module):
    def __init__(self, d_model, n_heads, d_keys, llm_dim, attention_dropout=0.1):
        super(Reprogramming, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.value_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, llm_dim)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)
        # Single-GPU mode

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads
        # [B*N, Patch_num, d_model] -> [B*N, Patch_num, n_heads, d_keys]
        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        # [num_tokens, llm_dim] -> [num_tokens, n_heads, d_keys]
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        # [num_tokens, llm_dim] -> [num_tokens, n_heads, d_keys]
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)
        out = self.cross(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def cross(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        cross_align_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return cross_align_embedding

"""
Input: [B*N, Patch_num, llm_dim] [B*N, Token_num, llm_dim]
Output: [B*N, Patch_num, llm_dim]
"""
class CrossAlign(nn.Module):
    def __init__(self, llm_dim, n_heads, d_keys=None, attention_dropout=0.1):
    
        super(CrossAlign, self).__init__()

        d_keys = d_keys or (llm_dim // n_heads)

        self.query_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.key_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.value_projection = nn.Linear(llm_dim, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, llm_dim)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)
        # Single-GPU mode

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, P, _ = target_embedding.shape
        B, T, _ = source_embedding.shape
        H = self.n_heads
        # [B*N, Patch_num, llm_dim] -> [B*N, Patch_num, n_heads, d_keys]
        target_embedding = self.query_projection(target_embedding).view(B, P, H, -1)
        # [B*N, Token_num, llm_dim] -> [B*N, Token_num, n_heads, d_keys]
        source_embedding = self.key_projection(source_embedding).view(B, T, H, -1)
        # [B*N, Token_num, llm_dim] -> [B*N, Token_num, n_heads, d_keys]
        value_embedding = self.value_projection(value_embedding).view(B, T, H, -1)
        out = self.cross(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, P, -1)

        return self.out_projection(out)

    def cross(self, target_embedding, source_embedding, value_embedding):
        B, P, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("bphe,bthe->bhpt", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        cross_align_embedding = torch.einsum("bhpt,bthe->bphe", A, value_embedding)

        return cross_align_embedding

class AdaptivePromptFusion(nn.Module):
    """Sample-adaptive three-way fusion with MLP gating.

    Instead of global scalar weights, produces per-sample fusion
    coefficients conditioned on pooled representations of each branch.

    Input:
        x0 (enc_out):       [B*N, P, D]
        x1 (enc_out_hard):  [B*N, P, D]
        x2 (enc_out_soft):  [B*N, P, D]
    Output:
        fused:               [B*N, P, D]
    """
    def __init__(self, d_model, bottleneck=64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 3, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 3),
        )

    def forward(self, x0, x1, x2):
        x0_pool = x0.mean(dim=1)
        x1_pool = x1.mean(dim=1)
        x2_pool = x2.mean(dim=1)
        gate_input = torch.cat([x0_pool, x1_pool, x2_pool], dim=-1)
        weights = torch.softmax(self.gate(gate_input), dim=-1)
        w0 = weights[:, 0:1].unsqueeze(-1)
        w1 = weights[:, 1:2].unsqueeze(-1)
        w2 = weights[:, 2:3].unsqueeze(-1)
        return w0 * x0 + w1 * x1 + w2 * x2


class AdaptiveDualFusion(nn.Module):
    """Sample-adaptive two-way fusion with MLP gating.

    Dynamically decides per-sample how much to trust the original
    patch tokens vs. the prompt-aligned tokens.

    Input:
        x0: [B*N, P, D]
        x1: [B*N, P, D]
    Output:
        fused: [B*N, P, D]
    """
    def __init__(self, d_model, bottleneck=64):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 2),
        )

    def forward(self, x0, x1):
        x0_pool = x0.mean(dim=1)
        x1_pool = x1.mean(dim=1)
        gate_input = torch.cat([x0_pool, x1_pool], dim=-1)
        weights = torch.softmax(self.gate(gate_input), dim=-1)
        w0 = weights[:, 0:1].unsqueeze(-1)
        w1 = weights[:, 1:2].unsqueeze(-1)
        return w0 * x0 + w1 * x1


class HardPromptPooling(nn.Module):
    """Attention-based pooling for hard prompt embeddings.

    Replaces naive last-k token truncation with learned query
    attention over all prompt tokens, preserving information from
    the entire prompt instead of just the tail.

    Input:
        prompt_embeddings: [B*N, token_len, d_llm]
    Output:
        pooled: [B*N, num_queries, d_llm]
    """
    def __init__(self, d_llm, num_queries, dropout=0.1):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, d_llm) * 0.02)
        self.scale = d_llm ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(self, prompt_embeddings):
        Q = self.queries.expand(prompt_embeddings.size(0), -1, -1)
        attn = torch.matmul(Q, prompt_embeddings.transpose(-2, -1)) * self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))
        return torch.matmul(attn, prompt_embeddings)
