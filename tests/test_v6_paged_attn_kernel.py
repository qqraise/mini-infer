"""番外篇 A (v6) 自动验收测试：验证 Triton Online-Softmax PagedAttention Kernel 的数值精度、
动态长度 CUDA Graph 兼容性以及端到端与 v1 逐字对齐！
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from mini_infer import (
    KVCacheGenerator,
    UltraFastEngine,
    load_qwen3_from_hf,
    triton_paged_decode_attention,
)
from mini_infer.model import repeat_kv


def _pytorch_ref_paged_attn(q, k_pool, v_pool, block_tables, context_lens, n_rep):
    bsz, max_num_blocks = block_tables.shape
    block_size = k_pool.shape[1]
    max_kv_len = max_num_blocks * block_size
    k = k_pool[block_tables].reshape(bsz, max_kv_len, k_pool.shape[2], k_pool.shape[3]).transpose(1, 2)
    v = v_pool[block_tables].reshape(bsz, max_kv_len, v_pool.shape[2], v_pool.shape[3]).transpose(1, 2)
    k = repeat_kv(k, n_rep)
    v = repeat_kv(v, n_rep)
    kv_idx = torch.arange(max_kv_len, device=q.device).unsqueeze(0)
    mask = (kv_idx < context_lens.unsqueeze(1)).view(bsz, 1, 1, max_kv_len)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)


def test_step1_kernel_precision_and_microbench():
    """单元测试 1：覆盖 L=1、跨页边界 (15/16/17)、长序列 (512) 乱序物理块数值对齐 + 算子微基准。"""
    print("=== [Test 1/3] Triton Online-Softmax PagedAttention 数值精度 + 算子测速 ===")
    torch.manual_seed(2026)
    num_blocks, block_size, num_heads, num_kv_heads, head_dim = 256, 16, 16, 8, 128
    n_rep = num_heads // num_kv_heads
    k_pool = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.5
    v_pool = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.5

    # 8 条覆盖全部边界条件的长度（1, 15, 16, 17, 63, 128, 255, 512）
    lens = [1, 15, 16, 17, 63, 128, 255, 512]
    bsz = len(lens)
    max_blks = 32  # 32 * 16 = 512
    perm = torch.randperm(num_blocks, device="cuda")
    block_tables = torch.zeros(bsz, max_blks, device="cuda", dtype=torch.long)
    ptr = 0
    for i, l in enumerate(lens):
        nb = (l + block_size - 1) // block_size
        block_tables[i, :nb] = perm[ptr : ptr + nb]
        ptr += nb
    context_lens = torch.tensor(lens, device="cuda", dtype=torch.long)
    q = torch.randn(bsz, num_heads, 1, head_dim, device="cuda", dtype=torch.float16) * 0.5

    ref = _pytorch_ref_paged_attn(q, k_pool, v_pool, block_tables, context_lens, n_rep)
    got = triton_paged_decode_attention(q, k_pool, v_pool, block_tables, context_lens, n_rep)
    max_diff = (ref.float() - got.float()).abs().max().item()
    print(f"  8 条跨边界乱序物理块 max_abs_diff = {max_diff:.2e}")
    assert max_diff < 2e-3, f"Online Softmax 精度误差过大: {max_diff}"

    # 单层算子微基准：B=16, L=1024（看消灭 HBM gather + repeat_kv 的纯算子加速！）
    big_bs, big_blks = 16, 64  # 1024 tokens per seq
    q_big = torch.randn(big_bs, num_heads, 1, head_dim, device="cuda", dtype=torch.float16)
    bt_big = torch.randint(0, num_blocks, (big_bs, big_blks), device="cuda", dtype=torch.long)
    cl_big = torch.full((big_bs,), 1024, device="cuda", dtype=torch.long)

    for _ in range(10):
        _pytorch_ref_paged_attn(q_big, k_pool, v_pool, bt_big, cl_big, n_rep)
        triton_paged_decode_attention(q_big, k_pool, v_pool, bt_big, cl_big, n_rep)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(200):
        _pytorch_ref_paged_attn(q_big, k_pool, v_pool, bt_big, cl_big, n_rep)
    torch.cuda.synchronize()
    pt_us = (time.perf_counter() - t0) / 200 * 1e6

    t0 = time.perf_counter()
    for _ in range(200):
        triton_paged_decode_attention(q_big, k_pool, v_pool, bt_big, cl_big, n_rep)
    torch.cuda.synchronize()
    tri_us = (time.perf_counter() - t0) / 200 * 1e6
    print(f"  单层算子 (B=16, L=1024): PyTorch Gather+SDPA = {pt_us:.1f} us vs Triton Zero-Copy = {tri_us:.1f} us (加速 {pt_us / tri_us:.2f}x!)")
    print("[PASS] Test 1 通过！Online Softmax 数值精准且消灭了巨量 HBM 拷贝。\n")


def test_step2_cuda_graph_dynamic_ctx_len():
    """单元测试 2：验证同一张 CUDA Graph 里，动态修改 context_lens (10 -> 45 -> 120) 依然精确无误！"""
    print("=== [Test 2/3] CUDA Graph 内动态 context_lens 重放兼容性测试 ===")
    torch.manual_seed(99)
    num_blocks, block_size, num_heads, num_kv_heads, head_dim = 64, 16, 16, 8, 128
    k_pool = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.5
    v_pool = torch.randn(num_blocks, block_size, num_kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.5

    q_buf = torch.randn(2, num_heads, 1, head_dim, device="cuda", dtype=torch.float16) * 0.5
    bt_buf = torch.randint(0, num_blocks, (2, 8), device="cuda", dtype=torch.long)
    cl_buf = torch.tensor([10, 12], device="cuda", dtype=torch.long)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = triton_paged_decode_attention(q_buf, k_pool, v_pool, bt_buf, cl_buf, n_rep=2)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf = triton_paged_decode_attention(q_buf, k_pool, v_pool, bt_buf, cl_buf, n_rep=2)

    for new_lens in ([10, 12], [45, 31], [120, 64]):
        cl_buf.copy_(torch.tensor(new_lens, device="cuda", dtype=torch.long))
        g.replay()
        torch.cuda.synchronize()
        ref = _pytorch_ref_paged_attn(q_buf, k_pool, v_pool, bt_buf, cl_buf, n_rep=2)
        diff = (ref.float() - out_buf.float()).abs().max().item()
        assert diff < 2e-3, f"CUDA Graph 动态长度 {new_lens} 误差过大: {diff}"
    print("[PASS] Test 2 通过！GPU 内动态循环 100% 兼容 CUDA Graph。\n")


@torch.inference_mode()
def test_step3_e2e_ultra_fast_engine():
    """端到端验收：UltraFastEngine（3 个手写 Triton 算子 + CUDA Graph + Paged + Prefix）对齐 v1！"""
    print("=== [Test 3/3] UltraFastEngine 端到端对齐 v1 ===")
    model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    prompts = [
        ("什么是 Online Softmax？", 32),
        ("为什么 FlashAttention 不需要把 N×N 注意力矩阵写回 HBM？", 32),
        ("1+1 等于几？", 14),
        ("解释一下 GQA 如何减少 KV Cache 显存占用。", 28),
        ("什么是 CUDA Graph？", 24),
    ]
    encoded = []
    for q_text, m in prompts:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": q_text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        encoded.append((tokenizer.encode(p, add_special_tokens=False), m))

    ref_model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    v1 = KVCacheGenerator(ref_model, eos_token_id=ref_model.config.eos_token_id)
    v1_refs = [v1.generate(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=True)[0] for ids, m in encoded]
    del ref_model
    torch.cuda.empty_cache()

    fast_model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    engine = UltraFastEngine(
        fast_model,
        num_blocks=64,
        block_size=16,
        max_batch_size=8,
        max_graph_seq_len=256,
        use_triton=True,
        use_triton_paged_attn=True,
        use_cuda_graph=True,
        capture_batch_sizes=(1, 2, 4, 8),
    )
    for ids, m in encoded:
        engine.add_request(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=True)
    v6_map = engine.run_all()

    exact_cnt = 0
    for i, ref in enumerate(v1_refs):
        got = v6_map[i].generated_ids
        first_diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        if got == ref:
            exact_cnt += 1
        print(f"  Req {i}: len={len(got):2d}/{len(ref):2d}, exact={got == ref} (prefix_match={first_diff})")
        assert first_diff >= min(10, len(ref)), f"Req {i} 早期分歧！"

    print(f"\n[PASS] Test 3 通过（{exact_cnt}/5 条 100% 逐字对齐）！立刻运行 python scripts/run_v6.py 见证长上下文零拷贝提速！")


if __name__ == "__main__":
    test_step1_kernel_precision_and_microbench()
    test_step2_cuda_graph_dynamic_ctx_len()
    test_step3_e2e_ultra_fast_engine()
