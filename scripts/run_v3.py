"""第 4 关（v3）终极对比：限定相同的 KV Cache 显存预算（128 MB，支持 max_seq_len=1024）！

算一笔真实显存账（Qwen3-0.6B, 28层, 8 KV heads, head_dim=128, FP16）：
- 1 个 token 的 KV Cache = 2 * 28 * 8 * 128 * 2B = 112 KB
- v2 静态槽位（max_seq_len=1024）：每条请求必须预留 1024 * 112KB = 112 MB
  -> 128 MB 预算下，v2 最多只能并发 max_batch_size = 1！
- v3 分页显存池（block_size=16，每页 1.75 MB）：
  -> 同样的 128 MB 可切出 73 个物理页（总计 1168 tokens 容量），
     按需分配可同时跑 12~16 条短中请求，显存利用率从 <10% 暴涨到 >90%！
"""

import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import ContinuousBatchEngine, PagedEngine, PagedKVCache, load_qwen3_from_hf


def build_24_requests(tokenizer):
    prompts = [
        "什么是 PagedAttention？",
        "简短说明 KV Cache 为什么占用大量显存。",
        "用两句话解释 GPU 的 HBM 和 SRAM 区别。",
        "Continuous Batching 解决了什么痛点？",
    ]
    gen_lens = [24, 48, 32, 64, 20, 40, 28, 56] * 3  # 24 条短中请求（单条总长 ~50~90 tokens）
    workload = []
    for i, m in enumerate(gen_lens):
        msg = [{"role": "user", "content": prompts[i % len(prompts)]}]
        p = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        workload.append((tokenizer.encode(p, add_special_tokens=False), m))
    return workload


@torch.inference_mode()
def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    kv_budget_mb = 128.0
    max_seq_len = 1024
    block_size = 16

    # 计算相同 128 MB KV 显存预算下，v2 和 v3 各自能承载的容量
    bytes_per_tok = 2 * model.config.num_hidden_layers * model.config.num_key_value_heads * model.config.head_dim * 2
    v2_mb_per_slot = (max_seq_len * bytes_per_tok) / (1024 ** 2)
    v2_max_bs = max(1, int(kv_budget_mb // v2_mb_per_slot))
    v3_num_blocks = PagedKVCache.num_blocks_for_memory_mb(model.config, kv_budget_mb, block_size=block_size)

    workload = build_24_requests(tokenizer)
    total_gen = sum(m for _, m in workload)
    avg_total_len = sum(len(ids) + m for ids, m in workload) / len(workload)

    print(f"================ 同显存预算大比拼（KV Budget = {kv_budget_mb:.0f} MB, max_seq_len = {max_seq_len}）================")
    print(f"负载：24 条并发请求，单条平均总长 {avg_total_len:.1f} tokens，总生成 {total_gen} tokens")
    print(f"  -> v2 Static Slot   : 每槽位固定占 {v2_mb_per_slot:.1f} MB -> 只能开 max_batch_size = {v2_max_bs}")
    print(f"  -> v3 PagedAttention: 切出 {v3_num_blocks} 个物理页 (block_size={block_size}, 容量 {v3_num_blocks * block_size} tokens) -> 可并发高达 16 条！\n")

    # Warmup
    warm = PagedEngine(model, num_blocks=16, block_size=16, max_batch_size=2)
    warm.add_request(workload[0][0], max_new_tokens=4, stop_on_eos=False)
    warm.run_all()
    del warm
    torch.cuda.empty_cache()

    # 1. 运行 v2（受限于 128 MB 预算，只能开 v2_max_bs=1）
    eng_v2 = ContinuousBatchEngine(model, max_batch_size=v2_max_bs, max_seq_len=max_seq_len)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ids, m in workload:
        eng_v2.add_request(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=False)
    eng_v2.run_all()
    torch.cuda.synchronize()
    v2_sec = time.perf_counter() - t0
    del eng_v2
    torch.cuda.empty_cache()

    # 2. 运行 v3（同样的 128 MB 预算，分页池按需分配，并发上限 16！）
    eng_v3 = PagedEngine(model, num_blocks=v3_num_blocks, block_size=block_size, max_batch_size=16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for ids, m in workload:
        eng_v3.add_request(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=False)
    eng_v3.run_all()
    torch.cuda.synchronize()
    v3_sec = time.perf_counter() - t0

    v2_mem_util = (avg_total_len / max_seq_len) * 100.0
    v3_mem_util = (avg_total_len / (math.ceil(avg_total_len / block_size) * block_size)) * 100.0

    print(f"{'Engine (同 128 MB KV 预算)':<30} {'KV 利用率':>10} {'Total Time':>11} {'Throughput':>13} {'Speedup':>9}")
    print("-" * 78)
    print(f"{f'v2 Static Slot (bs={v2_max_bs})':<30} {v2_mem_util:9.1f}% {v2_sec:10.2f}s {total_gen / v2_sec:10.1f} t/s {'1.00x':>9}")
    print(f"{f'v3 PagedAttention (bs<=16)':<30} {v3_mem_util:9.1f}% {v3_sec:10.2f}s {total_gen / v3_sec:10.1f} t/s {v2_sec / v3_sec:8.2f}x")
    print("-" * 78)
    print(f"同显存预算吞吐提升: {v2_sec / v3_sec:.2f}x | 抢占次数: {eng_v3.scheduler.num_preemptions} | 剩余空闲块: {eng_v3.block_manager.num_free_blocks}/{v3_num_blocks}")


if __name__ == "__main__":
    main()
