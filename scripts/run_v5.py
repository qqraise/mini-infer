"""第 6 关（v5）终极速度榜：对比 Eager v4 vs 仅 Triton vs Triton + CUDA Graph！

重点观察两个炸裂数字：
1) 单请求 bs=1 的 Decode TPOT：从困扰我们整整 5 关的 ~33ms（30 tok/s）直接跳水！
2) 16 并发混合请求吞吐：看总吞吐能否一举冲破 500~1000+ tokens/s！
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import FastPagedEngine, load_qwen3_from_hf


@torch.inference_mode()
def bench_single(label: str, engine: FastPagedEngine, prompt_ids: list, gen_len: int = 128):
    # Warmup
    engine.add_request(prompt_ids, max_new_tokens=4, temperature=0.0, stop_on_eos=False)
    engine.run_all()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    engine.add_request(prompt_ids, max_new_tokens=gen_len, temperature=0.0, stop_on_eos=False)
    engine.step()  # Prefill
    torch.cuda.synchronize()
    t_prefill = time.perf_counter()
    while engine.scheduler.has_unfinished():
        engine.step()
    torch.cuda.synchronize()
    t_end = time.perf_counter()

    ttft_ms = (t_prefill - t0) * 1000.0
    decode_ms = (t_end - t_prefill) * 1000.0
    tpot_ms = decode_ms / (gen_len - 1)
    tok_s = gen_len / (t_end - t0)
    print(f"  {label:<32} TTFT={ttft_ms:6.2f}ms | TPOT={tpot_ms:6.2f}ms | {tok_s:7.1f} tok/s")
    return tpot_ms, tok_s


@torch.inference_mode()
def bench_batch16(label: str, engine: FastPagedEngine, prompts: list, gen_len: int = 96):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in prompts:
        engine.add_request(p, max_new_tokens=gen_len, temperature=0.0, stop_on_eos=False)
    engine.run_all()
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    total_toks = len(prompts) * gen_len
    tok_s = total_toks / sec
    print(f"  {label:<32} Total={sec:6.2f}s | {tok_s:8.1f} tok/s")
    return sec, tok_s


def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    prompt_single = tokenizer.encode("请详细解释 CUDA Graph 和 Triton 算子融合如何加速大模型推理。", add_special_tokens=False)
    sys_prefix = tokenizer.encode("你是一位大模型推理系统架构师，请简洁专业地回答以下问题。", add_special_tokens=False) * 4
    prompts_16 = [
        sys_prefix + tokenizer.encode(f"问题 {i}：请简短介绍 GPU 推理优化技术。", add_special_tokens=False)
        for i in range(16)
    ]

    configs = [
        ("1. Eager v4 (基准)", False, False),
        ("2. + Triton 融合算子", True, False),
        ("3. + Triton + CUDA Graph (v5)", True, True),
    ]

    single_res = []
    batch_res = []
    for label, use_triton, use_cg in configs:
        m = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
        eng = FastPagedEngine(
            m,
            num_blocks=256,
            block_size=16,
            max_batch_size=16,
            max_graph_seq_len=384,
            use_triton=use_triton,
            use_cuda_graph=use_cg,
            capture_batch_sizes=(1, 2, 4, 8, 16),
        )
        single_res.append((label, *bench_single(label, eng, prompt_single, gen_len=128)))
        batch_res.append((label, *bench_batch16(label, eng, prompts_16, gen_len=96)))
        del eng, m
        torch.cuda.empty_cache()

    print("\n================ 终极提速汇总（V100-32GB, Qwen3-0.6B FP16）================")
    base_tpot, base_single_tps = single_res[0][1], single_res[0][2]
    v5_tpot, v5_single_tps = single_res[-1][1], single_res[-1][2]
    base_batch_tps = batch_res[0][2]
    v5_batch_tps = batch_res[-1][2]
    print(f"  单请求 Decode TPOT : {base_tpot:.2f} ms -> {v5_tpot:.2f} ms  (延迟降低 {base_tpot / v5_tpot:.2f}x! | {base_single_tps:.1f} -> {v5_single_tps:.1f} tok/s)")
    print(f"  16 并发总吞吐      : {base_batch_tps:.1f} tok/s -> {v5_batch_tps:.1f} tok/s  (再加速 {v5_batch_tps / base_batch_tps:.2f}x!)")
    print(f"  相对最初 v0 (30 tok/s) 累计总吞吐提升: {v5_batch_tps / 30.0:.1f}x !!")


if __name__ == "__main__":
    main()
