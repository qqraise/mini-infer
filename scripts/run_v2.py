"""第 3 关（v2）压测对比：16 条长短不一的并发请求，
对比：1) v1 串行逐条跑  2) 模拟静态 Batching（每批必须等最长那条结束）  3) v2 Continuous Batching！
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import ContinuousBatchEngine, KVCacheGenerator, load_qwen3_from_hf


def build_mixed_workload(tokenizer):
    """构造 16 条长短悬殊的真实并发负载（生成长度从 16 到 192 不等），专门放大静态批处理的木桶效应。"""
    base_prompts = [
        "简短回答：什么是 GPU？",
        "请详细解释大模型推理中 Prefill 和 Decode 阶段的性能瓶颈差异。",
        "1+2+3 等于多少？",
        "请分点说明为什么 Continuous Batching 能显著提高 LLM 服务吞吐量。",
    ]
    # 故意混入短请求 (16~24) 和长请求 (160~192)，模拟真实线上流量
    gen_lengths = [16, 180, 20, 24, 16, 192, 20, 32, 16, 160, 24, 20, 180, 16, 24, 160]
    workload = []
    for i, max_tok in enumerate(gen_lengths):
        msg = [{"role": "user", "content": base_prompts[i % len(base_prompts)]}]
        p = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(p, add_special_tokens=False)
        workload.append((ids, max_tok))
    return workload


@torch.inference_mode()
def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    workload = build_mixed_workload(tokenizer)
    total_target_tokens = sum(m for _, m in workload)
    print(f"负载：16 条长短混合请求，计划总生成 {total_target_tokens} tokens（单条 16~192 不等）\n")

    # Warmup
    v1 = KVCacheGenerator(model, eos_token_id=model.config.eos_token_id)
    v1.generate(workload[0][0], max_new_tokens=4, temperature=0.0, stop_on_eos=False)

    # 1. Baseline A: v1 串行逐条处理
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    v1_total_toks = 0
    for ids, max_tok in workload:
        toks, _ = v1.generate(ids, max_new_tokens=max_tok, temperature=0.0, stop_on_eos=False)
        v1_total_toks += len(toks)
    torch.cuda.synchronize()
    v1_sec = time.perf_counter() - t0

    # 2. Baseline B: Static Batching (batch_size=8，整批必须等最长的请求跑完才放下一批)
    #    用 stop_on_eos=False + 每批所有请求都跑满该批 max_len 来模拟传统静态批处理的空转浪费
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    static_bs = 8
    static_useful_toks = 0
    for start in range(0, len(workload), static_bs):
        chunk = workload[start : start + static_bs]
        batch_max_gen = max(m for _, m in chunk)
        eng_static = ContinuousBatchEngine(model, max_batch_size=static_bs, max_seq_len=512)
        for ids, _ in chunk:
            eng_static.add_request(ids, max_new_tokens=batch_max_gen, temperature=0.0, stop_on_eos=False)
        eng_static.run_all()
        static_useful_toks += sum(m for _, m in chunk)
    torch.cuda.synchronize()
    static_sec = time.perf_counter() - t0

    # 3. Our v2: Continuous Batching (max_batch_size=8，随到随插，随完随走！)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    eng_cb = ContinuousBatchEngine(model, max_batch_size=8, max_seq_len=512)
    for ids, max_tok in workload:
        eng_cb.add_request(ids, max_new_tokens=max_tok, temperature=0.0, stop_on_eos=False)
    finished_map = eng_cb.run_all()
    torch.cuda.synchronize()
    cb_sec = time.perf_counter() - t0
    cb_toks = sum(s.num_generated for s in finished_map.values())
    avg_latency_ms = sum((s.finish_time - s.arrival_time) * 1000 for s in finished_map.values()) / len(finished_map)

    print(f"{'Mode':<28} {'Total Time':>11} {'Useful Tok/s':>14} {'Speedup vs v1':>14}")
    print("-" * 72)
    print(f"{'1. v1 串行 (bs=1)':<26} {v1_sec:10.2f}s {v1_total_toks / v1_sec:14.1f} {'1.00x':>14}")
    print(f"{'2. Static Batching (bs=8)':<26} {static_sec:10.2f}s {static_useful_toks / static_sec:14.1f} {v1_sec / static_sec:13.2f}x")
    print(f"{'3. v2 Continuous Batch (8)':<26} {cb_sec:10.2f}s {cb_toks / cb_sec:14.1f} {v1_sec / cb_sec:13.2f}x")
    print("-" * 72)
    print(f"Continuous Batching vs Static Batching 额外提速: {static_sec / cb_sec:.2f}x | 平均请求完成延迟: {avg_latency_ms:.0f} ms")


if __name__ == "__main__":
    main()
