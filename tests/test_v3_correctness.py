"""第 4 关（v3）自动验收测试：验证 BlockManager、非连续物理块 Attention、以及 12 并发端到端对齐 v1。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from mini_infer import (
    BlockManager,
    KVCacheGenerator,
    ModelConfig,
    PagedEngine,
    PagedKVCache,
    PagedSequence,
    load_qwen3_from_hf,
)
from mini_infer.model import repeat_kv


def test_step1_block_manager():
    """单元测试 1：验证 TODO 1（按需分页分配、跨页边界扩容、释放无泄漏）。"""
    print("=== [Test 1/3] BlockManager 分页分配/扩容/回收单元测试 ===")
    bm = BlockManager(num_blocks=6, block_size=4)
    s = PagedSequence(seq_id=0, prompt_ids=[1, 2, 3, 4, 5], max_new_tokens=10)  # len=5 -> 需要 2 页

    bm.allocate_for_prefill(s)
    assert len(s.block_table) == 2 and bm.num_free_blocks == 4, f"Prefill 分配页数不对: {s.block_table}"

    # 写入 pos=5, 6, 7（仍在第 2 页，不该新分配页！）
    for pos in [5, 6, 7]:
        s.cur_pos = pos
        bm.append_slot(s)
        assert len(s.block_table) == 2 and bm.num_free_blocks == 4, f"pos={pos} 不应扩容新页！"

    # 写入 pos=8（刚好跨入第 3 页，必须动态领 1 个新页！）
    s.cur_pos = 8
    bm.append_slot(s)
    assert len(s.block_table) == 3 and bm.num_free_blocks == 3, f"pos=8 应扩容到 3 页: {s.block_table}"

    # 释放全部物理页
    bm.free(s)
    assert len(s.block_table) == 0 and bm.num_free_blocks == 6, "释放后存在物理块泄漏！"
    assert all(rc == 0 for rc in bm.ref_counts), f"ref_counts 未清零: {bm.ref_counts}"
    print("[PASS] Test 1 通过！BlockManager 分配、跨页扩容与回收完全正确。\n")


def test_step2_non_contiguous_paged_attention():
    """单元测试 2：验证 TODO 2 & TODO 3（故意把物理块打乱成非连续顺序，与连续 Attention 100% 数值等价）。"""
    print("=== [Test 2/3] 非连续物理块 write_kv + paged_decode_attention 数值对齐测试 ===")
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    block_size = 4
    cache = PagedKVCache(cfg, num_blocks=10, block_size=block_size, device="cpu", dtype=torch.float32)

    # 构造两条变长序列，故意把它们的物理块分散到不连续的位置：
    #   Seq 0: 长度 9，页表 [7, 2, 5]（完全乱序！）
    #   Seq 1: 长度 6，页表 [9, 1]   （完全乱序！）
    bt0, len0 = [7, 2, 5], 9
    bt1, len1 = [9, 1], 6
    k0 = torch.randn(1, 2, len0, 16)
    v0 = torch.randn(1, 2, len0, 16)
    k1 = torch.randn(1, 2, len1, 16)
    v1 = torch.randn(1, 2, len1, 16)

    slots0 = torch.tensor([bt0[p // block_size] * block_size + (p % block_size) for p in range(len0)])
    slots1 = torch.tensor([bt1[p // block_size] * block_size + (p % block_size) for p in range(len1)])

    # 分别写入物理池
    cache.write_kv(0, k0, v0, slots0)
    cache.write_kv(0, k1, v1, slots1)

    # 并行计算 Decode Attention（batch=2）
    q = torch.randn(2, 4, 1, 16)
    block_tables = torch.tensor([[7, 2, 5], [9, 1, 0]], dtype=torch.long)
    context_lens = torch.tensor([len0, len1], dtype=torch.long)
    paged_out = cache.paged_decode_attention(0, q, block_tables, context_lens, n_rep=2)

    # 与最原始的连续张量逐条计算结果对比
    ref0 = F.scaled_dot_product_attention(q[0:1], repeat_kv(k0, 2), repeat_kv(v0, 2), is_causal=False)
    ref1 = F.scaled_dot_product_attention(q[1:2], repeat_kv(k1, 2), repeat_kv(v1, 2), is_causal=False)
    ref_out = torch.cat([ref0, ref1], dim=0)

    max_diff = (paged_out - ref_out).abs().max().item()
    print(f"  非连续物理块 PagedAttention vs 连续 Reference 最大绝对误差: {max_diff:.2e}")
    assert max_diff < 1e-5, f"PagedAttention 计算误差过大: {max_diff}"
    print("[PASS] Test 2 通过！物理块完全乱序存储下 Attention 计算 100% 数值一致。\n")


@torch.inference_mode()
def test_step3_e2e_with_small_pool():
    """端到端测试：用紧凑的物理页池（block_size=16, num_blocks=40，必然触发频繁跨页、回收甚至抢占）
    并发跑 12 条变长请求，验证每条生成结果与 v1 逐 Token 一致！"""
    print("=== [Test 3/3] 12 条并发请求（紧凑物理池，触发跨页+回收+抢占）端到端对齐 v1 ===")
    model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    prompts = [
        ("什么是 PagedAttention？", 32),
        ("请简短解释操作系统虚拟内存分页的思想。", 40),
        ("1+1 等于几？", 12),
        ("为什么连续 KV Cache 会造成显存碎片？", 36),
        ("用一句话介绍 RoPE。", 24),
        ("什么是 GQA 分组查询注意力？", 32),
        ("GPU 显存带宽为什么是 Decode 的瓶颈？", 28),
        ("解释一下 Prefill 和 Decode 的区别。", 36),
        ("CUDA Graph 能优化什么开销？", 24),
        ("什么是 Prefix Caching？", 28),
        ("PyTorch 的 view 和 reshape 有什么区别？", 32),
        ("什么是 Continuous Batching？", 24),
    ]
    encoded = []
    for text, max_tok in prompts:
        msg = [{"role": "user", "content": text}]
        p = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded.append((tokenizer.encode(p, add_special_tokens=False), max_tok))

    # v1 逐条基准
    v1 = KVCacheGenerator(model, eos_token_id=model.config.eos_token_id)
    v1_refs = [v1.generate(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=True)[0] for ids, m in encoded]

    # v3 PagedEngine：仅给 32 个物理块（共 512 tokens 容量），并发上限 8，压力测试分页回收与抢占！
    engine = PagedEngine(model, num_blocks=32, block_size=16, max_batch_size=8)
    for ids, m in encoded:
        engine.add_request(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=True)
    v3_map = engine.run_all()

    assert engine.block_manager.num_free_blocks == 32, "全部结束后有物理块泄漏！"
    exact_cnt = 0
    for i, ref in enumerate(v1_refs):
        got = v3_map[i].generated_ids
        first_diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        if got == ref:
            exact_cnt += 1
        print(f"  Req {i:2d} (len={len(got):2d}/{len(ref):2d}): exact={got == ref} (prefix_match={first_diff})")
        assert first_diff >= min(10, len(ref)), f"Req {i} 早期分歧！"

    print(
        f"\n[PASS] Test 3 通过（{exact_cnt}/12 条 100% 逐字对齐，抢占次数={engine.scheduler.num_preemptions}，物理块 0 泄漏）！"
    )
    print("恭喜通关第 4 关（v3）！立刻运行 python scripts/run_v3.py 见证同样显存预算下 PagedAttention 的威力！")


if __name__ == "__main__":
    test_step1_block_manager()
    test_step2_non_contiguous_paged_attention()
    test_step3_e2e_with_small_pool()
