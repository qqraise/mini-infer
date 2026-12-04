"""黄金验收测试：验证手写 Qwen3ForCausalLM 与 HuggingFace 官方实现逐 Token 100% 一致。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_infer import NaiveGenerator, load_qwen3_from_hf


@torch.inference_mode()
def main():
    model_id = os.environ.get("MINI_INFER_MODEL", "Qwen/Qwen3-0.6B")
    model_dir = snapshot_download(model_id, local_files_only=True)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    messages = [{"role": "user", "content": "用一句话解释什么是 RoPE 旋转位置编码。"}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    input_ids = tokenizer.encode(prompt, add_special_tokens=False)
    inp_tensor = torch.tensor([input_ids], dtype=torch.long, device="cuda")

    # 1. 手写模型
    my_model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)
    my_logits = my_model(inp_tensor)

    # 2. HuggingFace 官方模型（同 FP16 + SDPA）
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, attn_implementation="sdpa"
    ).to("cuda").eval()
    hf_logits = hf_model(inp_tensor).logits

    diff = (my_logits.float() - hf_logits.float()).abs()
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    cos_sim = torch.nn.functional.cosine_similarity(
        my_logits[:, -1, :].float(), hf_logits[:, -1, :].float(), dim=-1
    ).item()
    print(f"[Logits Check] max_abs_diff={max_diff:.5f}, mean_abs_diff={mean_diff:.6f}, last_cos_sim={cos_sim:.7f}")
    assert cos_sim > 0.9999, f"Cosine similarity too low: {cos_sim}"

    # 3. 32 步贪心解码逐 Token 对齐
    gen = NaiveGenerator(my_model, eos_token_id=my_model.config.eos_token_id)
    my_tokens, _ = gen.generate(input_ids, max_new_tokens=32, temperature=0.0, stop_on_eos=False)

    hf_out = hf_model.generate(
        inp_tensor, max_new_tokens=32, do_sample=False, use_cache=True
    )
    hf_tokens = hf_out[0, len(input_ids) :].tolist()

    print(f"[Greedy 32 tokens] exact_match={my_tokens == hf_tokens}")
    if my_tokens != hf_tokens:
        for i, (a, b) in enumerate(zip(my_tokens, hf_tokens)):
            if a != b:
                print(f"  First mismatch at step {i}: mine={a} ({tokenizer.decode([a])!r}) vs hf={b} ({tokenizer.decode([b])!r})")
                break
        raise AssertionError("Greedy tokens do not match HF reference!")

    # 保存黄金基线供 v1~v5 回归验证
    golden_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_v0.json")
    with open(golden_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": model_id,
                "prompt": prompt,
                "input_ids": input_ids,
                "expected_tokens_32": my_tokens,
                "decoded_32": tokenizer.decode(my_tokens),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[PASS] Hand-written Qwen3ForCausalLM matches HF 100%! Golden saved to {golden_path}")


if __name__ == "__main__":
    main()
