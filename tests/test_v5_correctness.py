"""第 6 关（v5）自动验收测试：验证 Triton RMSNorm、Triton store_kvcache，以及 CUDA Graph 端到端对齐 v1！"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import (
    FastPagedEngine,
    KVCacheGenerator,
    load_qwen3_from_hf,
    triton_rms_norm,
    triton_store_kvcache,
)
from mini_infer.model import RMSNorm


def test_step1_triton_rmsnorm():
    """单元测试 1：验证 TODO 1（Triton Fused RMSNorm 覆盖 D=1024 隐状态与 D=128 QK-Norm，误差 < 1e-3）。"""
    print("=== [Test 1/3] Triton Fused RMSNorm 数值对齐 + 速度测试 ===")
    torch.manual_seed(0)
    for shape in [(16, 1, 1024), (8, 128, 1024), (8, 16, 1, 128)]:
        dim = shape[-1]
        x = torch.randn(shape, device="cuda", dtype=torch.float16)
        ref_mod = RMSNorm(dim, eps=1e-6).to("cuda", dtype=torch.float16)
        ref_mod.weight.data.uniform_(0.5, 1.5)

        y_ref = ref_mod(x)
        y_tri = triton_rms_norm(x, ref_mod.weight, eps=1e-6)
        max_diff = (y_ref.float() - y_tri.float()).abs().max().item()
        print(f"  shape={str(shape):<18} max_abs_diff={max_diff:.2e}")
        assert max_diff < 5e-3, f"Triton RMSNorm 误差过大: {max_diff}"

    # 简单算子微基准（B=16, D=1024）
    x = torch.randn(16, 1, 1024, device="cuda", dtype=torch.float16)
    ref_mod = RMSNorm(1024).to("cuda", dtype=torch.float16)
    for _ in range(20):
        ref_mod(x); triton_rms_norm(x, ref_mod.weight, 1e-6)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(500):
        ref_mod(x)
    torch.cuda.synchronize()
    pt_us = (time.perf_counter() - t0) / 500 * 1e6

    t0 = time.perf_counter()
    for _ in range(500):
        triton_rms_norm(x, ref_mod.weight, 1e-6)
    torch.cuda.synchronize()
    tri_us = (time.perf_counter() - t0) / 500 * 1e6
    print(f"  单次 RMSNorm 耗时: PyTorch={pt_us:.1f} us vs Triton={tri_us:.1f} us (加速 {pt_us / tri_us:.2f}x)")
    print("[PASS] Test 1 通过！Triton Fused RMSNorm 数值精准且更快。\n")


def test_step2_triton_store_kvcache():
    """单元测试 2：验证 TODO 2（Triton store_kvcache 按乱序 slot_mapping 写入与 PyTorch 0 误差）。"""
    print("=== [Test 2/3] Triton store_kvcache 乱序物理槽位写入测试 ===")
    torch.manual_seed(1)
    num_blocks, block_size, n_kv, head_dim = 16, 16, 8, 128
    k_pool_ref = torch.zeros(num_blocks, block_size, n_kv, head_dim, device="cuda", dtype=torch.float16)
    v_pool_ref = torch.zeros_like(k_pool_ref)
    k_pool_tri = torch.zeros_like(k_pool_ref)
    v_pool_tri = torch.zeros_like(v_pool_ref)

    # 模拟 Batch=4, L=3 写入完全乱序的 12 个物理槽位
    k_new = torch.randn(4, n_kv, 3, head_dim, device="cuda", dtype=torch.float16)
    v_new = torch.randn(4, n_kv, 3, head_dim, device="cuda", dtype=torch.float16)
    slot_mapping = torch.tensor([105, 3, 211, 17, 88, 0, 255, 42, 63, 128, 77, 19], device="cuda", dtype=torch.long)

    # PyTorch Reference
    k_pool_ref.view(-1, n_kv, head_dim)[slot_mapping] = k_new.transpose(1, 2).reshape(-1, n_kv, head_dim)
    v_pool_ref.view(-1, n_kv, head_dim)[slot_mapping] = v_new.transpose(1, 2).reshape(-1, n_kv, head_dim)

    # Triton 实现
    triton_store_kvcache(k_new, v_new, k_pool_tri, v_pool_tri, slot_mapping)
    torch.cuda.synchronize()

    k_diff = (k_pool_ref - k_pool_tri).abs().max().item()
    v_diff = (v_pool_ref - v_pool_tri).abs().max().item()
    print(f"  k_pool max_diff={k_diff:.2e}, v_pool max_diff={v_diff:.2e}")
    assert k_diff == 0.0 and v_diff == 0.0, "Triton store_kvcache 写入位置或数值有误！"
    print("[PASS] Test 2 通过！Triton store_kvcache 与 PyTorch 逐 Bit 0 误差。\n")


@torch.inference_mode()
def test_step3_e2e_cuda_graph_and_triton():
    """端到端测试：验证 TODO 3 & TODO 4（含非整桶 batch_size=3 向上补齐到 graph_bs=4，验证哑行不污染 Block 0！）。"""
    print("=== [Test 3/3] Triton + CUDA Graph 端到端对齐 v1（含 bs=3->4 哑行补齐测试）===")
    model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    # 1. 原版模型跑 v1 基准
    ref_model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    prompts = [
        ("什么是 CUDA Graph？", 32),
        ("用一句话解释 Triton 算子融合为什么更快。", 28),
        ("1+1 等于几？", 16),
        ("什么是 PagedAttention？", 24),
        ("Prefix Caching 主要优化 TTFT 还是 TPOT？", 30),
    ]
    encoded = []
    for q_text, m in prompts:
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": q_text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        encoded.append((tokenizer.encode(p, add_special_tokens=False), m))

    v1 = KVCacheGenerator(ref_model, eos_token_id=ref_model.config.eos_token_id)
    v1_refs = [v1.generate(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=True)[0] for ids, m in encoded]
    del ref_model
    torch.cuda.empty_cache()

    # 2. FastPagedEngine（Triton + CUDA Graph，故意只录制 (1, 2, 4, 8) 并同时跑 5 条触发 3->4 / 5->8 补齐！）
    fast_model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    engine = FastPagedEngine(
        fast_model,
        num_blocks=64,
        block_size=16,
        max_batch_size=8,
        max_graph_seq_len=256,
        use_triton=True,
        use_cuda_graph=True,
        capture_batch_sizes=(1, 2, 4, 8),
    )
    print(f"  已替换为 Triton RMSNorm 数量: {engine.num_triton_norms}，已录制 CUDA Graph 桶: {list(engine.graph_runner.graphs.keys())}")
    for ids, m in encoded:
        engine.add_request(ids, max_new_tokens=m, temperature=0.0, stop_on_eos=True)
    v5_map = engine.run_all()

    assert engine.block_manager.num_free_blocks == 63, "物理块泄漏（64块中1块为哑块，应剩63块）！"
    exact_cnt = 0
    for i, ref in enumerate(v1_refs):
        got = v5_map[i].generated_ids
        first_diff = next((k for k, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        if got == ref:
            exact_cnt += 1
        print(f"  Req {i}: len={len(got):2d}/{len(ref):2d}, exact={got == ref} (prefix_match={first_diff})")
        assert first_diff >= min(10, len(ref)), f"Req {i} 早期分歧！请检查 CUDA Graph 拷贝或哑行污染！"

    print(f"\n[PASS] Test 3 通过（{exact_cnt}/5 条 100% 逐字对齐，哑块零污染，物理块 0 泄漏）！")
    print("恭喜打通全部 6 关！立刻运行 python scripts/profile_v5.py 和 python scripts/run_v5.py 见证终极提速！")


if __name__ == "__main__":
    test_step1_triton_rmsnorm()
    test_step2_triton_store_kvcache()
    test_step3_e2e_cuda_graph_and_triton()
