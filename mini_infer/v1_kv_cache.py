"""v1: 静态 KV Cache + 拆分 Prefill / Decode（动手练手版）。

本关共有 4 个 TODO（本文件 3 个 + model.py 1 个）：
- TODO 1: StaticKVCache.update()           — 原地写入新 K/V 并切片返回完整历史 K/V
- TODO 2: model.py Qwen3Attention.forward  — 接入 kv_cache.update() 并正确设置 causal mask
- TODO 3: KVCacheGenerator.generate()      — Prefill 阶段（一次性喂入整段 Prompt）
- TODO 4: KVCacheGenerator.generate()      — Decode 阶段（每次仅喂入 1 个最新 Token + 正确 position_ids）

完成后运行验收：
    python tests/test_v1_correctness.py
再跑长文本测速对比 v0 vs v1：
    python scripts/run_v1.py
"""

import time
from typing import List, Tuple

import torch

from .config import ModelConfig
from .v0_naive import GenerationMetrics, NaiveGenerator


class StaticKVCache:
    """为所有 Transformer 层预分配连续显存的静态 KV Cache。

    张量布局：
        k_cache: [num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim]
        v_cache: [num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim]
    """

    def __init__(
        self,
        config: ModelConfig,
        max_batch_size: int = 1,
        max_seq_len: int = 2048,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.num_layers = config.num_hidden_layers
        self.max_batch_size = max_batch_size
        self.num_kv_heads = config.num_key_value_heads
        self.max_seq_len = max_seq_len
        self.head_dim = config.head_dim

        cache_shape = (
            self.num_layers,
            max_batch_size,
            self.num_kv_heads,
            max_seq_len,
            self.head_dim,
        )
        self.k_cache = torch.zeros(cache_shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(cache_shape, device=device, dtype=dtype)

    def memory_mb(self) -> float:
        """计算当前预分配的静态 KV Cache 显存占用（MB）。"""
        total_bytes = (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )
        return total_bytes / (1024 ** 2)

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_pos: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """将当前步新算出的 K/V 写入缓存，并返回 [0 : start_pos + seq_len] 的完整 K/V 切片。

        Args:
            layer_idx: 层索引 [0, num_layers)
            k_new:     [B, num_kv_heads, L_new, head_dim]
            v_new:     [B, num_kv_heads, L_new, head_dim]
            start_pos: 写入起始位置（Prefill 时为 0，Decode 第 t 步时为 L_prompt + t - 1）

        Returns:
            k_full:    [B, num_kv_heads, start_pos + L_new, head_dim]
            v_full:    [B, num_kv_heads, start_pos + L_new, head_dim]
        """
        # ==================================================================
        # TODO 1 (v1): 实现 StaticKVCache.update()
        #
        # 提示：
        #   1) 取出 bsz = k_new.shape[0], seq_len = k_new.shape[2], end_pos = start_pos + seq_len
        #   2) 边界检查：确保 bsz <= self.max_batch_size 且 end_pos <= self.max_seq_len
        #   3) 将 k_new / v_new 写入：
        #      self.k_cache[layer_idx, :bsz, :, start_pos:end_pos, :] = k_new
        #      self.v_cache[layer_idx, :bsz, :, start_pos:end_pos, :] = v_new
        #   4) 返回切片视图（注意：切片是 O(1) 零拷贝！）：
        #      k_full = self.k_cache[layer_idx, :bsz, :, :end_pos, :]
        #      v_full = self.v_cache[layer_idx, :bsz, :, :end_pos, :]
        # ==================================================================
        bsz, _, seq_len, _ = k_new.shape
        end_pos = start_pos + seq_len
        assert bsz <= self.max_batch_size and end_pos <= self.max_seq_len, "数据越界"
        self.k_cache[layer_idx, :bsz, :, start_pos:end_pos, :] = k_new
        self.v_cache[layer_idx, :bsz, :, start_pos:end_pos, :] = v_new
        k_full = self.k_cache[layer_idx, :bsz, :, :end_pos, :]
        v_full = self.v_cache[layer_idx, :bsz, :, :end_pos, :]
        return k_full, v_full
        


class KVCacheGenerator:
    """带静态 KV Cache 的两阶段生成器（Prefill + Decode）。"""

    def __init__(self, model: torch.nn.Module, eos_token_id: int):
        self.model = model
        self.eos_token_id = eos_token_id
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

    @torch.inference_mode()
    def generate(
        self,
        input_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
    ) -> Tuple[List[int], GenerationMetrics]:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        prompt_len = len(input_ids)
        kv_cache = StaticKVCache(
            config=self.model.config,
            max_batch_size=1,
            max_seq_len=prompt_len + max_new_tokens,
            device=str(self.device),
            dtype=self.dtype,
        )

        generated: List[int] = []
        step_times_ms: List[float] = []
        t_start = time.perf_counter()

        # ==================================================================
        # TODO 3 (v1): Prefill 阶段（首字生成，填满 Prompt 部分的 KV Cache）
        #
        # 你需要完成：
        #   1) 记录 t_p0 = time.perf_counter()
        #   2) 构造 prefill_ids: shape [1, prompt_len], dtype=torch.long, device=self.device
        #   3) 构造 prefill_pos: shape [1, prompt_len], 值为 [0, 1, ..., prompt_len - 1]
        #   4) 调用模型前向：
        #      logits = self.model(
        #          prefill_ids, position_ids=prefill_pos, kv_cache=kv_cache, start_pos=0
        #      )
        #   5) 用 NaiveGenerator.sample_next_token(logits[:, -1, :], temperature, top_p)
        #      采样出第一个新 token（shape [1, 1]），同步 CUDA 后把耗时写入 step_times_ms
        #   6) 把 token_id 加入 generated；如果命中 EOS 且 stop_on_eos，直接跳出不再 Decode
        #
        # 目标变量（供下方 TODO 4 使用）：
        #   next_token: Tensor[1, 1]  —— 刚刚采样出的最新 token
        #   cur_pos: int              —— 下一步 Decode 要写入的起始位置（等于 prompt_len）
        #   finished: bool            —— Prefill 这一步是否已经吐出 EOS
        # ==================================================================
        t_p0 = time.perf_counter()
        prefill_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        prefill_pos = torch.arange(prompt_len, dtype=torch.long, device=self.device).unsqueeze(0)

        logits = self.model(prefill_ids, position_ids=prefill_pos, kv_cache=kv_cache, start_pos=0)
        next_token = NaiveGenerator.sample_next_token( logits[:, -1, :], temperature=temperature, top_p=top_p )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        step_times_ms.append((time.perf_counter() - t_p0) * 1000.0)

        token_id = int(next_token.item())
        generated.append(token_id)
        cur_pos = prompt_len
        finished = stop_on_eos and token_id == self.eos_token_id

        # ==================================================================
        # TODO 4 (v1): Decode 阶段（逐 Token 自回归，每次仅喂入 1 个最新 Token！）
        #
        # 当 not finished 时，循环 range(max_new_tokens - 1)：
        #   1) 记录 t_d0 = time.perf_counter()
        #   2) 构造 pos_ids = torch.tensor([[cur_pos]], dtype=torch.long, device=self.device)
        #      （关键点：RoPE 需要知道这个新 token 在整句里的绝对位置 cur_pos！）
        #   3) 调用模型前向（只传 shape [1, 1] 的 next_token！）：
        #      logits = self.model(
        #          next_token, position_ids=pos_ids, kv_cache=kv_cache, start_pos=cur_pos
        #      )
        #   4) 采样出下一个 next_token = NaiveGenerator.sample_next_token(
        #          logits[:, -1, :], temperature=temperature, top_p=top_p
        #      )
        #   5) 同步 CUDA 记录本步耗时到 step_times_ms
        #   6) cur_pos += 1，把 token_id 加入 generated；如果命中 EOS 且 stop_on_eos，break
        # ==================================================================
        if not finished:
            for _ in range(max_new_tokens - 1):
                t_d0 = time.perf_counter()
                pos_ids = torch.tensor(
                    [[cur_pos]], dtype=torch.long, device=self.device
                )

                logits = self.model(
                    next_token,
                    position_ids=pos_ids,
                    kv_cache=kv_cache,
                    start_pos=cur_pos,
                )
                next_token = NaiveGenerator.sample_next_token(
                    logits[:, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                )

                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                step_times_ms.append((time.perf_counter() - t_d0) * 1000.0)

                cur_pos += 1
                token_id = int(next_token.item())
                generated.append(token_id)

                if stop_on_eos and token_id == self.eos_token_id:
                    break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        ttft_ms = step_times_ms[0] if step_times_ms else 0.0
        decode_steps = step_times_ms[1:]
        tpot_ms = sum(decode_steps) / len(decode_steps) if decode_steps else ttft_ms
        throughput = len(generated) / (total_ms / 1000.0) if total_ms > 0 else 0.0
        peak_mem_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            if self.device.type == "cuda"
            else 0.0
        )

        metrics = GenerationMetrics(
            prompt_tokens=prompt_len,
            generated_tokens=len(generated),
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tpot_ms=tpot_ms,
            throughput_tok_s=throughput,
            peak_mem_mb=peak_mem_mb,
            step_times_ms=step_times_ms,
        )
        return generated, metrics
