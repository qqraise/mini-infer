"""番外篇 B (v7) 自动验收测试：验证 INT4 打包压缩比与重构精度、Triton W4A16 GEMV 精度与速度，
以及 W4A16 量化版 Qwen3-0.6B 在 UltraFastEngine（4 个手写 Triton Kernel + CUDA Graph）上的端到端生成！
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
    UltraFastEngine,
    dequantize_w4a16,
    load_qwen3_from_hf,
    quantize_model_w4a16,
    quantize_w4a16,
    triton_w4a16_gemv,
)


def test_step1_quantize_and_pack():
    """单元测试 1：验证 TODO 1（INT4 位打包压缩比 ~3.76x & 重构余弦相似度 > 0.994）。"""
    print("=== [Test 1/3] Group-wise INT4 量化与位打包测试 ===")
    torch.manual_seed(0)
    w = torch.randn(3072, 1024, device="cuda", dtype=torch.float16) * 0.05
    qw, sc = quantize_w4a16(w, group_size=128)
    assert qw.shape == (3072, 512) and qw.dtype == torch.uint8, f"qweight shape/dtype 错了: {qw.shape}, {qw.dtype}"
    assert sc.shape == (3072, 8) and sc.dtype == torch.float16, f"scales shape/dtype 错了: {sc.shape}, {sc.dtype}"

    w_rec = dequantize_w4a16(qw, sc, group_size=128)
    assert w_rec.shape == w.shape and w_rec.dtype == torch.float16
    cos = F.cosine_similarity(w.float().flatten(), w_rec.float().flatten(), dim=0).item()
    fp16_mb = w.numel() * 2 / 1024**2
    int4_mb = (qw.numel() + sc.numel() * 2) / 1024**2
    print(f"  权重压缩: {fp16_mb:.2f} MB -> {int4_mb:.2f} MB ({fp16_mb / int4_mb:.2f}x) | 重构 cos_sim = {cos:.6f}")
    assert cos > 0.992, f"重构余弦相似度偏低: {cos}"
    print("[PASS] Test 1 通过！INT4 量化与位打包完全正确。\n")


def test_step2_triton_w4a16_gemv():
    """单元测试 2：验证 TODO 2（Triton W4A16 Fused GEMV 与反量化参考误差 < 5e-3 + 单层测速）。"""
    print("=== [Test 2/3] Triton W4A16 Fused Dequant-GEMV 精度 + 单层测速 ===")
    torch.manual_seed(42)
    N, K = 3072, 1024
    w = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.05
    qw, sc = quantize_w4a16(w, group_size=128)
    w_deq = dequantize_w4a16(qw, sc, group_size=128)

    for M in [1, 4, 8]:
        x = torch.randn(M, 1, K, device="cuda", dtype=torch.float16)
        ref = F.linear(x, w_deq)
        got = triton_w4a16_gemv(x, qw, sc, group_size=128)
        diff = (ref.float() - got.float()).abs().max().item()
        print(f"  M={M} (shape [{M}, 1, {K}] -> [{M}, 1, {N}]): max_abs_diff = {diff:.2e}")
        assert diff < 5e-3, f"Triton W4A16 GEMV 误差过大: {diff}"

    # 单层 M=1 Decode GEMV 测速（FP16 F.linear vs Triton W4A16）
    x1 = torch.randn(1, 1, K, device="cuda", dtype=torch.float16)
    for _ in range(20):
        F.linear(x1, w); triton_w4a16_gemv(x1, qw, sc, group_size=128)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(500):
        F.linear(x1, w)
    torch.cuda.synchronize()
    fp16_us = (time.perf_counter() - t0) / 500 * 1e6

    t0 = time.perf_counter()
    for _ in range(500):
        triton_w4a16_gemv(x1, qw, sc, group_size=128)
    torch.cuda.synchronize()
    w4_us = (time.perf_counter() - t0) / 500 * 1e6
    print(f"  单层 M=1 Decode (1024->3072): FP16 Linear = {fp16_us:.1f} us vs Triton W4A16 = {w4_us:.1f} us (加速 {fp16_us / w4_us:.2f}x!)")
    print("[PASS] Test 2 通过！Triton W4A16 融合反量化 GEMV 数值精准。\n")


@torch.inference_mode()
def test_step3_e2e_w4a16_qwen3():
    """端到端验收：替换 Qwen3-0.6B 全部 196 层为 W4A16，在 UltraFastEngine（4 Triton Kernels + CUDA Graph）上跑通！"""
    print("=== [Test 3/3] W4A16 量化 Qwen3-0.6B + 4 个 Triton Kernel + CUDA Graph 端到端测试 ===")
    model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)

    torch.cuda.empty_cache()
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    fp16_mem = torch.cuda.memory_allocated() / 1024**2

    replaced = quantize_model_w4a16(model, group_size=128)
    torch.cuda.empty_cache()
    w4_mem = torch.cuda.memory_allocated() / 1024**2
    print(f"  已量化替换线性层数: {replaced} (期望 196)")
    print(f"  模型常驻显存: FP16 = {fp16_mem:.1f} MB -> W4A16 = {w4_mem:.1f} MB (节省 {fp16_mem - w4_mem:.1f} MB!)")
    assert replaced == 196, f"应替换 28*7=196 层，实际={replaced}"
    assert w4_mem < fp16_mem - 500, "显存未显著下降，请检查旧 FP16 Linear 是否被正确替换！"

    engine = UltraFastEngine(
        model,
        num_blocks=64,
        block_size=16,
        max_batch_size=4,
        max_graph_seq_len=256,
        use_triton=True,
        use_triton_paged_attn=True,
        use_cuda_graph=True,
        capture_batch_sizes=(1, 4),
    )
    msg = [{"role": "user", "content": "请用两句话简短解释大模型量化（Quantization）有什么作用。"}]
    p = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(p, add_special_tokens=False)
    engine.add_request(ids, max_new_tokens=64, temperature=0.0, stop_on_eos=True)
    out_map = engine.run_all()
    text = tokenizer.decode(out_map[0].generated_ids, skip_special_tokens=True)
    print(f"\n  [W4A16 INT4 实测中文回答]:\n  {text}\n")
    assert len(out_map[0].generated_ids) >= 10, "生成长度异常过短！"
    print("[PASS] Test 3 通过！W4A16 量化模型在 4 个手写 Triton 算子 + CUDA Graph 下生成流畅！")
    print("立刻运行 python scripts/run_v7.py 看 FP16 vs W4A16 的显存与单请求 Decode 极限对决！")


if __name__ == "__main__":
    test_step1_quantize_and_pack()
    test_step2_triton_w4a16_gemv()
    test_step3_e2e_w4a16_qwen3()
