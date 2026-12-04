"""v0: Naive 自回归生成器（无 KV Cache，用作后续所有优化的基准线）。

每生成一个新 Token，都会把完整的历史序列 [1, cur_len] 重新送入模型前向计算，
因此总计算复杂度是 O(N^2)，单步延迟会随着生成长度线性变慢。
"""

from dataclasses import dataclass, field
import time
from typing import List, Optional

import torch


@dataclass
class GenerationMetrics:
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    total_ms: float
    tpot_ms: float
    throughput_tok_s: float
    peak_mem_mb: float
    step_times_ms: List[float] = field(default_factory=list)


class NaiveGenerator:
    def __init__(self, model: torch.nn.Module, eos_token_id: int):
        self.model = model
        self.eos_token_id = eos_token_id
        self.device = next(model.parameters()).device

    @staticmethod
    def sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, vocab_size]
        Returns:
            next_token: [B, 1]
        """
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        probs = torch.softmax(logits.float() / temperature, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum_probs - sorted_probs) > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            next_sorted = torch.multinomial(sorted_probs, num_samples=1)
            return sorted_indices.gather(-1, next_sorted)
        return torch.multinomial(probs, num_samples=1)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_on_eos: bool = True,
    ) -> tuple[List[int], GenerationMetrics]:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        cur_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        generated: List[int] = []
        step_times_ms: List[float] = []

        t_start = time.perf_counter()

        for step in range(max_new_tokens):
            t_step0 = time.perf_counter()

            # v0 核心特征：没有 KV Cache，每一步都把整条 cur_ids 重新前向计算一遍！
            logits = self.model(cur_ids)              # [1, cur_len, vocab_size]
            next_token_logits = logits[:, -1, :]      # 只用最后一个位置的预测结果
            next_token = self.sample_next_token(
                next_token_logits, temperature=temperature, top_p=top_p
            )

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t_step1 = time.perf_counter()
            step_times_ms.append((t_step1 - t_step0) * 1000.0)

            token_id = int(next_token.item())
            generated.append(token_id)
            cur_ids = torch.cat([cur_ids, next_token], dim=1)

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
            prompt_tokens=len(input_ids),
            generated_tokens=len(generated),
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            tpot_ms=tpot_ms,
            throughput_tok_s=throughput,
            peak_mem_mb=peak_mem_mb,
            step_times_ms=step_times_ms,
        )
        return generated, metrics
