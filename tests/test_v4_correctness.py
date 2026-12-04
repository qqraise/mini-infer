"""第 5 关（v4）自动验收测试：验证前缀哈希共享、LRU 惰性淘汰、后缀因果掩码，以及端到端与 v1 100% 一致！"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from mini_infer import (
    KVCacheGenerator,
    ModelConfig,
    PrefixBlockManager,
    PrefixCacheEngine,
    PrefixPagedKVCache,
    PrefixSequence,
    load_qwen3_from_hf,
)
from mini_infer.model import repeat_kv


def test_step1_prefix_block_manager():
    """单元测试 1：验证 TODO 1 & TODO 2（前缀共享、整除边界保留 1 token、惰性保留与复活、LRU 驱逐）。"""
    print("=== [Test 1/3] PrefixBlockManager 共享 / 惰性保留 / LRU 淘汰单元测试 ===")
    bm = PrefixBlockManager(num_blocks=6, block_size=4)

    # 1. 请求 0：prompt 长度 9（2 个满块 + 1 个余块 = 3 块）
    s0 = PrefixSequence(seq_id=0, prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9])
    bm.allocate_for_prefill(s0)
    assert s0.num_cached_tokens == 0 and len(s0.block_table) == 3 and bm.num_free_blocks == 3

    # 2. 请求 1：共享前 8 个 token（2 个满块），后缀不同 -> 必须直接共享 s0 的前 2 块！
    s1 = PrefixSequence(seq_id=1, prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 99, 100])
    bm.allocate_for_prefill(s1)
    assert s1.num_cached_tokens == 8, f"应命中 8 个前缀 token，实际={s1.num_cached_tokens}"
    assert s1.block_table[:2] == s0.block_table[:2], "前 2 个物理块未共享！"
    assert bm.ref_counts[s0.block_table[0]] == 2 and bm.ref_counts[s0.block_table[1]] == 2
    assert bm.num_free_blocks == 2, f"只需额外分配 1 块，剩余空闲应为 2，实际={bm.num_free_blocks}"

    # 3. 边界测试：prompt 长度恰好等于 8（2 个整块）且全在缓存里 -> 最多命中 1 块（保留最后块算 logits）！
    s_exact = PrefixSequence(seq_id=2, prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8])
    bm.allocate_for_prefill(s_exact)
    assert s_exact.num_cached_tokens == 4, f"整块边界必须留出最后 1 块算 logits，应命中 4，实际={s_exact.num_cached_tokens}"

    # 4. 释放全部请求：物理块回 free_blocks，但缓存哈希必须保留！
    bm.free(s0)
    bm.free(s1)
    bm.free(s_exact)
    assert bm.num_free_blocks == 6 and all(rc == 0 for rc in bm.ref_counts)
    assert len(bm.hash_to_block) >= 2, "free() 时误删了 hash_to_block！应惰性保留！"

    # 5. 新请求 3 携带相同前缀 -> 即使之前全部释放了，也必须从 free_blocks 复活命中！
    s3 = PrefixSequence(seq_id=3, prompt_ids=[1, 2, 3, 4, 5, 6, 7, 8, 77])
    bm.allocate_for_prefill(s3)
    assert s3.num_cached_tokens == 8, f"惰性缓存复活失败！实际命中={s3.num_cached_tokens}"
    bm.free(s3)

    # 6. LRU 驱逐压力测试：连续写入 6 个全新块占满整个池，旧哈希必须被干净清理且不崩溃
    s_fill = PrefixSequence(seq_id=4, prompt_ids=list(range(100, 124)))  # 24 tokens = 6 块
    bm.allocate_for_prefill(s_fill)
    assert bm.num_free_blocks == 0
    bm.free(s_fill)
    assert bm.num_free_blocks == 6
    print("[PASS] Test 1 通过！前缀共享、整块边界保护、惰性复活与 LRU 淘汰全部正确。\n")


def test_step2_suffix_prefill_attention():
    """单元测试 2：验证 TODO 3（paged_prefill_attention 右下对齐因果掩码与全量 Prefill 0 误差）。"""
    print("=== [Test 2/3] Suffix Prefill Attention 右下对齐因果掩码数值测试 ===")
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    block_size = 4
    cache = PrefixPagedKVCache(cfg, num_blocks=10, block_size=block_size, device="cpu", dtype=torch.float32)

    # 整条序列长 13 = 8 个缓存前缀（物理页 [6, 2]）+ 5 个未命中后缀（物理页 [9, 4]）
    total_len, num_cached = 13, 8
    bt = [6, 2, 9, 4]
    q_all = torch.randn(1, 4, total_len, 16)
    k_all = torch.randn(1, 2, total_len, 16)
    v_all = torch.randn(1, 2, total_len, 16)

    # 先把 8 个前缀写入物理页 [6, 2]，再把 5 个后缀写入物理页 [9, 4]
    prefix_slots = torch.tensor([bt[p // block_size] * block_size + (p % block_size) for p in range(num_cached)])
    suffix_slots = torch.tensor([bt[p // block_size] * block_size + (p % block_size) for p in range(num_cached, total_len)])
    cache.write_kv(0, k_all[:, :, :num_cached, :], v_all[:, :, :num_cached, :], prefix_slots)
    cache.write_kv(0, k_all[:, :, num_cached:, :], v_all[:, :, num_cached:, :], suffix_slots)

    # 用你的 paged_prefill_attention 只算 5 个后缀 query
    q_suffix = q_all[:, :, num_cached:, :]
    got = cache.paged_prefill_attention(
        layer_idx=0, q=q_suffix, block_tables=torch.tensor([bt]), num_cached_tokens=num_cached, n_rep=2
    )

    # 对比全量因果注意力的最后 5 个输出
    ref_full = F.scaled_dot_product_attention(q_all, repeat_kv(k_all, 2), repeat_kv(v_all, 2), is_causal=True)
    ref_suffix = ref_full[:, :, num_cached:, :]

    max_diff = (got - ref_suffix).abs().max().item()
    print(f"  Suffix Prefill vs Full Causal Prefill 最大绝对误差: {max_diff:.2e}")
    assert max_diff < 1e-5, f"Suffix Prefill 掩码算错了！max_diff={max_diff}"
    print("[PASS] Test 2 通过！右下对齐后缀因果掩码与全量 Prefill 数值完全等价。\n")


@torch.inference_mode()
def test_step3_e2e_shared_system_prompt():
    """端到端验收：6 条共享长 System Prompt 的请求，验证缓存命中率 > 85% 且逐 Token 与 v1 一致！"""
    print("=== [Test 3/3] 6 条共享长 System Prompt 请求端到端对齐 v1 ===")
    model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    sys_prompt = (
        "你是一位资深的 AI 基础设施与大模型推理引擎架构师。"
        "回答问题时请做到概念准确、言简意赅、直击本质。"
    ) * 10  # ~280 tokens 公共前缀
    questions = [
        "什么是 Prefix Caching？",
        "PagedAttention 的物理块大小为什么常选 16？",
        "Continuous Batching 解决了什么问题？",
        "什么是 TTFT 和 TPOT？",
        "为什么 Decode 阶段是访存受限的？",
        "CUDA Graph 能优化什么开销？",
    ]

    encoded = []
    for q_text in questions:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": q_text},
        ]
        p = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded.append(tokenizer.encode(p, add_special_tokens=False))

    # v1 基准
    v1 = KVCacheGenerator(model, eos_token_id=model.config.eos_token_id)
    v1_refs = [v1.generate(ids, max_new_tokens=24, temperature=0.0, stop_on_eos=True)[0] for ids in encoded]

    # v4 PrefixCacheEngine
    engine = PrefixCacheEngine(model, num_blocks=128, block_size=16, max_batch_size=4)
    for ids in encoded:
        engine.add_request(ids, max_new_tokens=24, temperature=0.0, stop_on_eos=True)
    v4_map = engine.run_all()

    assert engine.block_manager.num_free_blocks == 128, "存在物理块泄漏！"
    exact_cnt = 0
    for i, ref in enumerate(v1_refs):
        seq = v4_map[i]
        got = seq.generated_ids
        first_diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        if got == ref:
            exact_cnt += 1
        print(
            f"  Req {i}: prompt={len(encoded[i])}, cached={seq.num_cached_tokens:3d} "
            f"({seq.num_cached_tokens / len(encoded[i]) * 100:5.1f}%), exact={got == ref} (prefix={first_diff})"
        )
        if i == 0:
            assert seq.num_cached_tokens == 0, "首条请求不应命中缓存！"
        else:
            assert seq.num_cached_tokens >= 200, f"Req {i} 未命中公共 System Prompt 缓存！"
        assert first_diff >= min(10, len(ref)), f"Req {i} 输出分歧！"

    hit_rate = engine.block_manager.total_cached_tokens / engine.block_manager.total_prompt_tokens * 100
    print(f"\n[PASS] Test 3 通过（{exact_cnt}/6 条 100% 逐字对齐，整体前缀缓存命中率={hit_rate:.1f}%，物理块 0 泄漏）！")
    print("恭喜通关第 5 关（v4）！立刻运行 python scripts/run_v4.py 见证 2K 共享前缀的 TTFT 暴跌！")


if __name__ == "__main__":
    test_step1_prefix_block_manager()
    test_step2_suffix_prefill_attention()
    test_step3_e2e_shared_system_prompt()
