"""从 0 手写的 Qwen3 模型前向（纯 PyTorch，无 HF 模型黑盒）。

核心组件（与 MiniMind-3 架构同源）：
- RMSNorm（float32 计算保证 FP16 数值稳定）
- RotaryEmbedding（RoPE 旋转位置编码）
- Qwen3Attention（GQA 分组查询注意力 + QK-Norm + SDPA + v1 KV Cache 接入点）
- Qwen3MLP（SwiGLU 门控前馈网络）
- Qwen3ForCausalLM（带权重共享的 LM Head）
"""

import glob
import os
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """RoPE 位置编码：按需根据 position_ids 计算 (cos, sin)。"""

    def __init__(self, head_dim: int, max_position_embeddings: int, rope_theta: float):
        super().__init__()
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            position_ids: [B, L]
        Returns:
            cos, sin: [B, 1, L, head_dim]（广播到多头维度）
        """
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        emb = torch.cat([freqs, freqs], dim=-1)  # [B, L, head_dim]
        cos = emb.cos().to(dtype).unsqueeze(1)
        sin = emb.sin().to(dtype).unsqueeze(1)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """将 KV 头从 [B, num_kv_heads, L, D] 扩展为 [B, num_heads, L, D]。"""
    if n_rep == 1:
        return x
    b, n_kv, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, n_kv, n_rep, seq_len, head_dim)
        .reshape(b, n_kv * n_rep, seq_len, head_dim)
    )


class Qwen3Attention(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.n_rep = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        # Qwen3 特色：对每个 head 的 Q 和 K 独立做 RMSNorm
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Any] = None,
        start_pos: int = 0,
        slot_ids: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        paged_ctx: Optional[Any] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape

        # 1. 线性投影 + 拆多头: [B, L, num_heads, head_dim]
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        # 2. QK-Norm（在转置和 RoPE 之前）
        q = self.q_norm(q).transpose(1, 2)  # [B, num_heads, L, head_dim]
        k = self.k_norm(k).transpose(1, 2)  # [B, num_kv_heads, L, head_dim]
        v = v.transpose(1, 2)               # [B, num_kv_heads, L, head_dim]

        # 3. RoPE 位置编码（注意：KV 缓存存的是“旋转后”的 K，不是旋转前的！）
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # 4. Attention 计算（区分 v0 无缓存 vs v1 有静态 KV Cache）
        if kv_cache is None:
            # v0 路径（保持不变）
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(seq_len > 1))
        elif getattr(kv_cache, "is_paged", False):
            # v3 路径：PagedAttention（物理显存按页离散存储）
            kv_cache.write_kv(self.layer_idx, k, v, paged_ctx.slot_mapping)
            if paged_ctx.is_prefill:
                if getattr(paged_ctx, "num_cached_tokens", 0) > 0:
                    attn_out = kv_cache.paged_prefill_attention(
                        self.layer_idx,
                        q,
                        paged_ctx.block_tables,
                        paged_ctx.num_cached_tokens,
                        n_rep=self.n_rep,
                    )
                else:
                    k = repeat_kv(k, self.n_rep)
                    v = repeat_kv(v, self.n_rep)
                    attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                attn_out = kv_cache.paged_decode_attention(
                    self.layer_idx,
                    q,
                    paged_ctx.block_tables,
                    paged_ctx.context_lens,
                    n_rep=self.n_rep,
                )
        elif getattr(kv_cache, "is_batched", False):
            # v2 路径：BatchedKVCache（每条序列拥有独立的 slot_id 和变长 position）
            if seq_len > 1:
                k, v = kv_cache.update_prefill(self.layer_idx, k, v, slot_ids=slot_ids)
                k = repeat_kv(k, self.n_rep)
                v = repeat_kv(v, self.n_rep)
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                k, v, attn_mask = kv_cache.update_decode(
                    self.layer_idx, k, v, slot_ids=slot_ids, positions=positions
                )
                k = repeat_kv(k, self.n_rep)
                v = repeat_kv(v, self.n_rep)
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=False
                )
        else:
            # ==================================================================
            # TODO 2 (v1): 接入 StaticKVCache 并计算 Prefill / Decode Attention
            #
            # 已知张量形状：
            #   q: [B, num_heads, L_new, head_dim]
            #   k: [B, num_kv_heads, L_new, head_dim]（已经过 QK-Norm 和 RoPE）
            #   v: [B, num_kv_heads, L_new, head_dim]
            #   self.layer_idx: 当前层号 (0 ~ 27)
            #   start_pos: 本次写入的起始位置（Prefill 时为 0，Decode 时为历史长度）
            #
            # 你需要完成 3 步：
            #   1) 调用 kv_cache.update(self.layer_idx, k, v, start_pos)，
            #      写入当前步的新 K/V，并取回覆盖 [0 : start_pos + L_new] 的完整 (k, v)
            #   2) 用 repeat_kv(k, self.n_rep) 和 repeat_kv(v, self.n_rep) 做 GQA 广播
            #   3) 调用 F.scaled_dot_product_attention(q, k, v, is_causal=...)
            #      思考：Prefill (seq_len > 1, start_pos == 0) 时 is_causal 应为 True 还是 False？
            #            Decode  (seq_len == 1)                时 is_causal 应为 True 还是 False？
            # ==================================================================
            k, v = kv_cache.update(
                self.layer_idx, k, v, start_pos=start_pos
            )
            k = repeat_kv(k, self.n_rep)
            v = repeat_kv(v, self.n_rep)

            # Prefill 是普通的方形 causal attention；Decode 每个 query 都能看见
            # 包含当前 token 在内的全部历史 KV，因此不额外做 causal mask。
            is_causal = seq_len > 1
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal
            )

        # 5. 合并多头 + 输出投影
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out)


class Qwen3MLP(nn.Module):
    """SwiGLU 前馈网络: down(silu(gate(x)) * up(x))"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen3MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: Optional[Any] = None,
        start_pos: int = 0,
        slot_ids: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        paged_ctx: Optional[Any] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states),
            cos,
            sin,
            kv_cache=kv_cache,
            start_pos=start_pos,
            slot_ids=slot_ids,
            positions=positions,
            paged_ctx=paged_ctx,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Any] = None,
        start_pos: int = 0,
        slot_ids: Optional[torch.Tensor] = None,
        paged_ctx: Optional[Any] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(start_pos, start_pos + seq_len, device=input_ids.device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )

        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(position_ids, dtype=hidden_states.dtype)

        decode_positions = position_ids[:, 0] if (slot_ids is not None and seq_len == 1) else None
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                cos,
                sin,
                kv_cache=kv_cache,
                start_pos=start_pos,
                slot_ids=slot_ids,
                positions=decode_positions,
                paged_ctx=paged_ctx,
            )

        return self.norm(hidden_states)


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        kv_cache: Optional[Any] = None,
        start_pos: int = 0,
        slot_ids: Optional[torch.Tensor] = None,
        paged_ctx: Optional[Any] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids,
            position_ids=position_ids,
            kv_cache=kv_cache,
            start_pos=start_pos,
            slot_ids=slot_ids,
            paged_ctx=paged_ctx,
        )
        return self.lm_head(hidden_states)


def load_qwen3_from_hf(
    model_dir: str,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> Qwen3ForCausalLM:
    """直接读取 safetensors 权重装载进手写 Qwen3ForCausalLM（不调用 AutoModel）。"""
    config = ModelConfig.from_pretrained(model_dir)
    model = Qwen3ForCausalLM(config).to(dtype=dtype)

    st_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    state_dict = {}
    for st_file in st_files:
        with safe_open(st_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                state_dict[key] = f.get_tensor(key).to(dtype=dtype)

    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch! missing={missing}, unexpected={unexpected}")

    if config.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model.to(device)
    model.eval()
    return model
