"""第 1 关（v0）：在 V100 上运行 Naive 自回归推理并输出性能基线。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import NaiveGenerator, load_qwen3_from_hf


def main():
    model_id = os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B")
    model_dir = snapshot_download(model_id, local_files_only=True)
    print(f"[v0] Loading model from: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    generator = NaiveGenerator(model, eos_token_id=model.config.eos_token_id)

    messages = [{"role": "user", "content": "请用 3 句话简短解释什么是大模型推理中的 KV Cache。"}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    input_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    # Warmup 消除首次 CUDA kernel 初始化抖动
    _ = generator.generate(input_ids, max_new_tokens=4, temperature=0.0, stop_on_eos=False)

    # 正式测速（固定生成 128 个 token 观察 O(N^2) 趋势）
    gen_ids, m = generator.generate(
        input_ids, max_new_tokens=128, temperature=0.0, stop_on_eos=True
    )
    output_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    print("\n================ v0 生成结果 ================")
    print(output_text)
    print("=============================================")
    print(f"Prompt tokens   : {m.prompt_tokens}")
    print(f"Generated tokens: {m.generated_tokens}")
    print(f"TTFT            : {m.ttft_ms:.2f} ms")
    print(f"Avg TPOT        : {m.tpot_ms:.2f} ms/token")
    print(f"Throughput      : {m.throughput_tok_s:.2f} tokens/s")
    print(f"Total time      : {m.total_ms:.2f} ms")
    print(f"Peak GPU Memory : {m.peak_mem_mb:.1f} MB")

    # 额外跑一个 256-token 固定长度探针，清楚看到每步耗时随序列长度上涨
    _, m_long = generator.generate(
        input_ids, max_new_tokens=256, temperature=0.0, stop_on_eos=False
    )
    s = m_long.step_times_ms
    print("\n=== 观察 v0 无 KV Cache 的 O(N^2) 延迟增长 ===")
    for idx in [0, 31, 63, 127, 191, 255]:
        print(f"  Step {idx + 1:3d} (总长度={m_long.prompt_tokens + idx:3d}): {s[idx]:6.2f} ms")


if __name__ == "__main__":
    main()
