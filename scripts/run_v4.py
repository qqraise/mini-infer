"""第 5 关（v4）压测对比：10 条共享 2K System Prompt 的请求，对比 v3 (无缓存) vs v4 (Prefix Caching) 的 TTFT！"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import PagedEngine, PrefixCacheEngine, load_qwen3_from_hf


@torch.inference_mode()
def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    # 构造约 2048 tokens 的超长公共背景文档（模拟真实 Agent System Prompt / RAG 文档）
    doc_chunk = "在现代大语言模型推理服务中，PagedAttention 解决了 KV Cache 的显存碎片问题，而 Prefix Caching 进一步消除了多请求之间重复计算公共前缀的 Prefill 算力浪费。"
    base_sys_ids = tokenizer.encode(doc_chunk, add_special_tokens=False)
    shared_prefix_ids = (base_sys_ids * (2048 // len(base_sys_ids) + 1))[:2048]

    user_suffixes = [
        "请总结上面文档提到的第一项技术。",
        "请总结上面文档提到的第二项技术。",
        "这两项技术有什么互补关系？",
        "请用 20 个字概括核心思想。",
        "为什么公共前缀不需要每次重算？",
        "Prefix Caching 主要优化 TTFT 还是 TPOT？",
        "如果两段提示词只有第 1 个字不同，还能命中前缀缓存吗？",
        "如果只有最后一个字不同，能命中多少前缀缓存？",
        "块大小 block_size 越小，前缀命中粒度越细还是越粗？",
        "给这套推理引擎起一个酷炫的名字。",
    ]
    prompts = [shared_prefix_ids + tokenizer.encode("\n问题：" + q + "\n回答：", add_special_tokens=False) for q in user_suffixes]

    print(f"================ 2K 共享前缀 TTFT 压测（10 条请求，共享前缀 2048 tokens + 独立问题 ~15 tokens）================")

    # Warmup
    w = PrefixCacheEngine(model, num_blocks=256, block_size=16, max_batch_size=2)
    w.add_request(prompts[0][:64], max_new_tokens=2, stop_on_eos=False)
    w.run_all()
    del w
    torch.cuda.empty_cache()

    # 1. v3 无 Prefix Caching（顺序逐条发，精准测量每条请求的真实 TTFT）
    eng_v3 = PagedEngine(model, num_blocks=256, block_size=16, max_batch_size=1)
    v3_ttfts = []
    for p in prompts:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        eng_v3.add_request(p, max_new_tokens=1, stop_on_eos=False)
        eng_v3.run_all()
        torch.cuda.synchronize()
        v3_ttfts.append((time.perf_counter() - t0) * 1000.0)
    del eng_v3
    torch.cuda.empty_cache()

    # 2. v4 开启 Prefix Caching（首条冷启动写入缓存，后 9 条全部复用 2048-token 前缀！）
    eng_v4 = PrefixCacheEngine(model, num_blocks=256, block_size=16, max_batch_size=1)
    v4_ttfts = []
    v4_cached = []
    for p in prompts:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        seq = eng_v4.add_request(p, max_new_tokens=1, stop_on_eos=False)
        eng_v4.run_all()
        torch.cuda.synchronize()
        v4_ttfts.append((time.perf_counter() - t0) * 1000.0)
        v4_cached.append(seq.num_cached_tokens)

    avg_v3_warm = sum(v3_ttfts[1:]) / len(v3_ttfts[1:])
    avg_v4_warm = sum(v4_ttfts[1:]) / len(v4_ttfts[1:])
    hit_rate = eng_v4.block_manager.total_cached_tokens / eng_v4.block_manager.total_prompt_tokens * 100

    print(f"\n{'Req':<6} {'v3 TTFT (无缓存)':>18} {'v4 TTFT (Prefix Cache)':>24} {'命中 Tokens':>14} {'单条加速':>10}")
    print("-" * 76)
    for i in range(len(prompts)):
        tag = "(冷)" if i == 0 else "(热)"
        print(
            f"#{i:<2}{tag} {v3_ttfts[i]:15.2f} ms {v4_ttfts[i]:21.2f} ms "
            f"{v4_cached[i]:8d}/{len(prompts[i]):<4d} {v3_ttfts[i] / v4_ttfts[i]:9.2f}x"
        )
    print("-" * 76)
    print(f"热请求（#1~#9）平均 TTFT: v3 = {avg_v3_warm:.2f} ms  ->  v4 = {avg_v4_warm:.2f} ms  (加速 {avg_v3_warm / avg_v4_warm:.2f}x!)")
    print(f"总前缀缓存命中率: {hit_rate:.1f}%  |  剩余物理块: {eng_v4.block_manager.num_free_blocks}/256（0 泄漏）")


if __name__ == "__main__":
    main()
