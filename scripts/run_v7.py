"""番外篇 B (v7) 终极对决：FP16 vs W4A16 (INT4) 在 UltraFastEngine（全套 Triton + CUDA Graph）上的显存与 Decode 延迟对比！"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import UltraFastEngine, load_qwen3_from_hf, quantize_model_w4a16


@torch.inference_mode()
def bench_engine(label: str, model_dir: str, prompt_ids: list, use_w4a16: bool, gen_len: int = 128):
    torch.cuda.empty_cache()
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    if use_w4a16:
        quantize_model_w4a16(model, group_size=128)
        torch.cuda.empty_cache()
    model_mb = torch.cuda.memory_allocated() / 1024**2

    eng = UltraFastEngine(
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

    # Warmup
    eng.add_request(prompt_ids, max_new_tokens=4, temperature=0.0, stop_on_eos=False)
    eng.run_all()

    # 连续跑 3 次取稳定值
    tpots = []
    for _ in range(3):
        torch.cuda.synchronize()
        eng.add_request(prompt_ids, max_new_tokens=gen_len, temperature=0.0, stop_on_eos=False)
        eng.step()  # Prefill
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while eng.scheduler.has_unfinished():
            eng.step()
        torch.cuda.synchronize()
        tpots.append((time.perf_counter() - t0) * 1000.0 / (gen_len - 1))

    best_tpot = min(tpots)
    tok_s = 1000.0 / best_tpot
    print(f"  {label:<32} Model VRAM={model_mb:6.1f} MB | Decode TPOT={best_tpot:5.2f} ms | {tok_s:6.1f} tok/s")

    del eng, model
    torch.cuda.empty_cache()
    return model_mb, best_tpot, tok_s


def main():
    model_dir = snapshot_download(os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B"), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    prompt_ids = tokenizer.encode("请简短介绍大模型 W4A16 量化的原理。", add_special_tokens=False)

    print("================ 番外篇 B：FP16 vs W4A16 (INT4) Decode 极限对决（V100-32GB）================")
    m16, t16, s16 = bench_engine("v6: FP16 (3 Triton + CUDA Graph)", model_dir, prompt_ids, use_w4a16=False)
    m4, t4, s4 = bench_engine("v7: W4A16 INT4 (4 Triton + CG)", model_dir, prompt_ids, use_w4a16=True)
    print("-" * 88)
    print(f"  模型常驻显存缩减: {m16:.1f} MB -> {m4:.1f} MB (节省 {m16 - m4:.1f} MB, 压缩 {m16 / m4:.2f}x)")
    print(f"  单请求 Decode TPOT: {t16:.2f} ms -> {t4:.2f} ms ({s16:.1f} -> {s4:.1f} tok/s, {t16 / t4:.2f}x)")


if __name__ == "__main__":
    main()
