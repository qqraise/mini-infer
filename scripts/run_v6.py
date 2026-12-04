"""番外篇 A (v6) 长上下文大对决：
在 8 并发 × 1024 长上下文下，对比 v5 (PyTorch Gather+SDPA + CUDA Graph) vs v6 (零拷贝 Triton PagedAttention + CUDA Graph)！
重点看两件事：1) Decode 速度进一步飙升；2) 峰值显存明显下降（不再生成巨型 k_blocks/v_blocks 中间拷贝张量）！
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import UltraFastEngine, load_qwen3_from_hf


@torch.inference_mode()
def bench_long_batch(label: str, model_dir: str, prompts: list, use_triton_paged: bool, gen_len: int = 96):
    m = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    eng = UltraFastEngine(
        m,
        num_blocks=640,  # 640 * 16 = 10240 tokens 足够容纳 8 * 1152
        block_size=16,
        max_batch_size=8,
        max_graph_seq_len=1280,
        use_triton=True,
        use_triton_paged_attn=use_triton_paged,
        use_cuda_graph=True,
        capture_batch_sizes=(1, 8),
    )
    # 先把 8 条请求全部送入并完成 Prefill（避免 Prefill 干扰纯 Decode 对比）
    for p in prompts:
        eng.add_request(p, max_new_tokens=gen_len, temperature=0.0, stop_on_eos=False)
    for _ in range(len(prompts)):
        mode, _ = eng.step()
        assert mode == "prefill"

    # 纯 Batched Decode 阶段测速 + 峰值显存测量
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    decode_tokens = 0
    while eng.scheduler.has_unfinished():
        mode, n = eng.step()
        if mode == "decode":
            decode_tokens += n
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    tok_s = decode_tokens / sec
    print(f"  {label:<40} Decode={sec:6.3f}s | {tok_s:8.1f} tok/s | Peak={peak_mb:6.1f} MB")

    del eng, m
    torch.cuda.empty_cache()
    return sec, tok_s, peak_mb


def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # 8 条各 ~1024 token 的不同长文档（故意给不同前缀，避免只测 Prefix Cache，专测 8x1024 物理页读取压力！）
    chunk = tokenizer.encode("FlashAttention 使用 Online Softmax 在片上 SRAM 分块计算注意力，彻底避免了将巨大的中间矩阵写回 HBM。", add_special_tokens=False)
    prompts = [
        tokenizer.encode(f"文档编号 {i}：", add_special_tokens=False) + (chunk * 40)[:1000]
        for i in range(8)
    ]

    print("================ 长上下文 8×1K Batched Decode 对决（均开启 CUDA Graph + Triton RMSNorm/StoreKV）================")
    s5, tps5, mem5 = bench_long_batch("v5: PyTorch Gather + repeat_kv + SDPA", model_dir, prompts, use_triton_paged=False)
    s6, tps6, mem6 = bench_long_batch("v6: Zero-Copy Triton PagedAttention", model_dir, prompts, use_triton_paged=True)
    print("-" * 92)
    print(f"  长上下文 Decode 再加速: {s5 / s6:.2f}x ({tps5:.1f} -> {tps6:.1f} tok/s) | 峰值显存节省: {mem5 - mem6:.1f} MB")


if __name__ == "__main__":
    main()
