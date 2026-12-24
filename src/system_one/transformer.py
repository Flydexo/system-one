import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from functools import reduce
from torch.nn.functional import scaled_dot_product_attention

class RoPE(nn.Module):
    """Rotate adjacent Q/K pairs within each head, leaving V unchanged."""

    def __init__(self, head_dim, context_len):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")
        freq = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(context_len, dtype=torch.float32), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, qkv, cu_seqlens=None):
        # Merge Q and K heads for one rotation over [B,T,2H,D] or [C,2H,D].
        qk = qkv[..., :2, :, :].flatten(-3, -2)
        if qkv.is_cuda and cu_seqlens is not None:
            # Only packed attention requires FlashAttention. Dense batches use native RoPE.
            from flash_attn.layers.rotary import apply_rotary_emb

            rotated = apply_rotary_emb(
                qk, self.cos, self.sin, interleaved=True, inplace=False,
                cu_seqlens=cu_seqlens, max_seqlen=self.cos.size(0),
            )
        else:
            if cu_seqlens is None:
                positions = slice(0, qk.size(1))
            else:
                # Subtract each sequence's packed start to reset its chunk positions.
                starts = torch.repeat_interleave(
                    cu_seqlens[:-1], cu_seqlens.diff(), output_size=qk.size(0)
                )
                positions = torch.arange(qk.size(0), device=qk.device) - starts
            cos = self.cos[positions].unsqueeze(-2)
            sin = self.sin[positions].unsqueeze(-2)
            even, odd = qk[..., ::2], qk[..., 1::2]
            rotated = torch.stack(
                (even * cos - odd * sin, even * sin + odd * cos), dim=-1
            ).flatten(-2).to(qkv.dtype)

        rotated = rotated.unflatten(-2, (2, qkv.size(-2)))
        return torch.cat((rotated, qkv[..., 2:, :, :]), dim=-3)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, window_size=128, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.window_size = window_size
        self.qkv = nn.Linear(d_hidden, 3 * d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.rope = RoPE(self.d_head, context_len)

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0
        self.softmax_scale = mup_attention_numerator / self.d_head if use_mup else None
        if window_size < 1:
            raise ValueError("window_size must be positive")

    def forward(self, x, cu=None, attn_mask=None):
        batch, length, channels = x.shape
        assert length <= self.context_len

        qkv = self.rope(self.qkv(x).reshape(batch, length, 3, self.n_heads, self.d_head))
        q,k,v = torch.split(qkv, [1,1,1], dim=2)
        q = q.squeeze(2).transpose(1, 2)
        k = k.squeeze(2).transpose(1, 2)
        v = v.squeeze(2).transpose(1, 2)

        output = scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0,
        is_causal=attn_mask == None, scale=self.softmax_scale, enable_gqa=False) # B, H, T, D

        return self.w(output.transpose(1, 2).reshape(batch, length, channels))

class NormedAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False, window_size=128, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.norm = nn.RMSNorm(d_hidden)
        if varlen:
            self.mla = VariableLengthMultiHeadAttention(d_hidden, n_heads, context_len, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator)
        else:
            self.mla = MultiHeadAttention(d_hidden, n_heads, context_len, window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator)

    def forward(self, x, cu=None, attn_mask=None):
        normed = self.norm(x)
        return self.mla(normed, cu, attn_mask=attn_mask)

class NormedFFN(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.norm = nn.RMSNorm(d_hidden)
        self.ffn = SwiGLU(d_hidden)

    def forward(self, x, cu, attn_mask=None):
        return self.ffn(self.norm(x))

class TransformerBlock(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, varlen=False, window_size=128, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.layers = nn.ModuleList([
            NormedAttention(d_hidden, n_heads, context_len, varlen, window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator),
            NormedFFN(d_hidden)
        ])

    def forward(self, x, cu=None, attn_mask=None):
        return reduce(lambda x, layer: layer(x, cu, attn_mask=attn_mask)+x, self.layers, x)

class VariableLengthMultiHeadAttention(nn.Module):
    def __init__(self, d_hidden, n_heads, context_len, *, use_mup=False, mup_attention_numerator=1.0):
        super().__init__()
        self.n_heads = n_heads
        self.d_hidden = d_hidden
        self.qkv = nn.Linear(d_hidden, 3 * d_hidden, bias=False)
        self.w = nn.Linear(d_hidden, d_hidden, bias=False)
        self.d_head = d_hidden // n_heads
        self.context_len = context_len
        self.rope = RoPE(self.d_head, context_len)

        assert d_hidden % n_heads == 0
        assert self.d_head % 2 == 0
        self.softmax_scale = mup_attention_numerator / self.d_head if use_mup else None


    def forward(self, x, cu):
        from flash_attn import flash_attn_varlen_qkvpacked_func

        C, D = x.shape # total chunks, d_hidden

        qkv = self.qkv(x).reshape(-1, 3, self.n_heads, self.d_head)
        output = flash_attn_varlen_qkvpacked_func(
            self.rope(qkv, cu_seqlens=cu), cu, self.context_len, causal=True,
            softmax_scale=self.softmax_scale,
        )

        return self.w(output.reshape(C, D))

class Transformer(nn.Module):
    def __init__(
        self, dict_size, d_hidden, n_layers, n_heads, context_len, varlen=False, window_size=128, *, use_mup=False, mup_attention_numerator=1.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(dict_size, d_hidden)
        self.layers = nn.ModuleList(
            TransformerBlock(d_hidden, n_heads, context_len, varlen, window_size, use_mup=use_mup, mup_attention_numerator=mup_attention_numerator)
            for _ in range(n_layers)
        )
        self.norm = nn.RMSNorm(d_hidden)
        self.varlen = varlen
        self.activation_checkpointing = False
        readout = nn.Linear
        if use_mup:
            from mup import MuReadout
            readout = MuReadout
        self.lm_head = readout(d_hidden, dict_size, bias=False)

    def initialize(self, layer_scaling):
        with torch.no_grad():
            for layer in self.layers:
                layer.layers[0].mla.w.weight.mul_(layer_scaling)
                layer.layers[1].ffn.w2.weight.mul_(layer_scaling)

    def compute_hidden_layer(self, x, attn_mask=None, embed=True, cu=None):
        if embed:
            x = self.embedding(x)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            for layer in self.layers:
                x = checkpoint(layer, x, cu, use_reentrant=False)
        else:
            x = reduce(lambda hidden, layer: layer(hidden, cu, attn_mask=attn_mask), self.layers, x)
        return self.norm(x)

    def forward(self, x, embed=True, cu=None):
        return self.lm_head(self.compute_hidden_layer(x, embed, cu))

class SwiGLU(nn.Module):
    def __init__(self, d_hidden):
        super().__init__()
        self.silu = nn.SiLU()
        h = (8*d_hidden)//3
        self.w = nn.Linear(d_hidden, h, bias=False)
        self.v = nn.Linear(d_hidden, h, bias=False)
        self.w2 = nn.Linear(h, d_hidden, bias=False)

    def forward(self,x):
        return self.w2(self.silu(self.w(x))*self.v(x))
