"""第 6 关（v5）Profiling 解剖：用 PyTorch Profiler 亲眼看懂“33ms 到底花在哪”以及 CUDA Graph 消灭发射开销！"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoTokenizer

from mini_infer import FastPagedEngine, load_qwen3_from_hf


def profile_decode_steps(title: str, engine: FastPagedEngine, prompt_ids: list, steps: int = 16):
    # Prefill 1 条请求，再 profile 连续 steps 步 Decode
    engine.add_request(prompt_ids, max_new_tokens=steps + 4, temperature=0.0, stop_on_eos=False)
    engine.step()  # Prefill
    engine.step()  # Warmup 1 decode step
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        for _ in range(steps):
            engine.step()
        torch.cuda.synchronize()

    events = prof.key_averages()
    total_cpu_ms = sum(e.self_cpu_time_total for e in events) / 1000.0
    total_cuda_ms = sum(e.self_device_time_total for e in events) / 1000.0
    total_cuda_launches = sum(e.count for e in events if e.device_type.name == "CUDA")

    print(f"\n==================== {title} ({steps} 步 Decode 合计) ====================")
    print(f"  CPU 总耗时 (含 Python/Kernel 发射): {total_cpu_ms:7.2f} ms  (平均 {total_cpu_ms / steps:5.2f} ms/step)")
    print(f"  GPU 实际计算耗时 (CUDA Kernel)    : {total_cuda_ms:7.2f} ms  (平均 {total_cuda_ms / steps:5.2f} ms/step)")
    print(f"  Top 6 耗时算子（按 Self CPU Time 排序）:")
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=6))

    # 清空剩余请求
    engine.run_all()


def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompt_ids = tokenizer.encode("请简短解释什么是 GPU 的 CUDA Graph。", add_special_tokens=False)

    # 1. Eager 模式（无 Triton、无 CUDA Graph）
    m_eager = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    eng_eager = FastPagedEngine(
        m_eager, num_blocks=64, block_size=16, max_batch_size=4, use_triton=False, use_cuda_graph=False
    )
    profile_decode_steps("Before: Eager PyTorch (无 Triton / 无 CUDA Graph)", eng_eager, prompt_ids)
    del eng_eager, m_eager
    torch.cuda.empty_cache()

    # 2. 终极形态（Triton 融合算子 + CUDA Graph）
    m_fast = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    eng_fast = FastPagedEngine(
        m_fast, num_blocks=64, block_size=16, max_batch_size=4,
        max_graph_seq_len=256, use_triton=True, use_cuda_graph=True, capture_batch_sizes=(1, 2, 4),
    )
    profile_decode_steps("After : v5 终极形态 (Triton + CUDA Graph)", eng_fast, prompt_ids)


if __name__ == "__main__":
    main()
