"""第 2 关（v1）测速对比：在 V100 上直观对比 v0 (无缓存) vs v1 (静态 KV Cache) 在短/1K/2K 上下文下的性能差异。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import KVCacheGenerator, NaiveGenerator, StaticKVCache, load_qwen3_from_hf


def bench_case(name: str, input_ids: list, max_new_tokens: int, v0: NaiveGenerator, v1: KVCacheGenerator):
    print(f"\n================ {name} (Prompt={len(input_ids)}, Gen={max_new_tokens}) ================")
    t0, m0 = v0.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0.0, stop_on_eos=False)
    t1, m1 = v1.generate(input_ids, max_new_tokens=max_new_tokens, temperature=0.0, stop_on_eos=False)
    first_diff = next((i for i, (a, b) in enumerate(zip(t0, t1)) if a != b), len(t0))

    speedup = m0.total_ms / m1.total_ms if m1.total_ms > 0 else 0.0
    tpot_speedup = m0.tpot_ms / m1.tpot_ms if m1.tpot_ms > 0 else 0.0

    header = f"{'Engine':<16} {'TTFT (ms)':>10} {'TPOT (ms)':>10} {'Total (ms)':>11} {'Tok/s':>9} {'Peak MB':>10}"
    print(header)
    print("-" * len(header))
    print(f"{'v0 (Naive)':<16} {m0.ttft_ms:10.2f} {m0.tpot_ms:10.2f} {m0.total_ms:11.2f} {m0.throughput_tok_s:9.2f} {m0.peak_mem_mb:10.1f}")
    print(f"{'v1 (KV Cache)':<16} {m1.ttft_ms:10.2f} {m1.tpot_ms:10.2f} {m1.total_ms:11.2f} {m1.throughput_tok_s:9.2f} {m1.peak_mem_mb:10.1f}")
    print("-" * len(header))
    print(
        f"总耗时加速比: {speedup:.2f}x  |  Decode 单步 (TPOT) 加速比: {tpot_speedup:.2f}x  "
        f"|  FP16 贪心一致前缀: {first_diff}/{max_new_tokens}"
    )


def main():
    model_id = os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B")
    model_dir = snapshot_download(model_id, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    v0 = NaiveGenerator(model, eos_token_id=model.config.eos_token_id)
    v1 = KVCacheGenerator(model, eos_token_id=model.config.eos_token_id)

    demo_cache = StaticKVCache(model.config, max_batch_size=1, max_seq_len=2048, device="cpu", dtype=torch.float16)
    print(f"[显存账] Qwen3-0.6B (28层, 8 KV heads, d=128, FP16) B=1, L=2048 的 KV Cache 理论大小: {demo_cache.memory_mb():.1f} MB")

    warm_ids = tokenizer.encode("Hello", add_special_tokens=False)
    v0.generate(warm_ids, max_new_tokens=4, temperature=0.0, stop_on_eos=False)
    v1.generate(warm_ids, max_new_tokens=4, temperature=0.0, stop_on_eos=False)

    short_ids = tokenizer.encode("请简短解释什么是大模型推理优化？", add_special_tokens=False)
    bench_case("场景 1: 短上下文", short_ids, max_new_tokens=128, v0=v0, v1=v1)

    base_chunk = tokenizer.encode("在大语言模型推理服务中，Prefill 阶段是计算密集型，Decode 阶段是访存带宽密集型。", add_special_tokens=False)
    long_1k = (base_chunk * (1024 // len(base_chunk) + 1))[:1024]
    bench_case("场景 2: 长上下文 1K", long_1k, max_new_tokens=128, v0=v0, v1=v1)

    long_2k = (base_chunk * (2048 // len(base_chunk) + 1))[:2048]
    bench_case("场景 3: 长上下文 2K", long_2k, max_new_tokens=128, v0=v0, v1=v1)


if __name__ == "__main__":
    main()
