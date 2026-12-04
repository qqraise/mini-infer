# -*- coding: utf-8 -*-
"""第 2 关（v1）自动验收测试：分 3 步检查 TODO 1 ~ TODO 4 是否全部正确。"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import (
    KVCacheGenerator,
    ModelConfig,
    NaiveGenerator,
    StaticKVCache,
    load_qwen3_from_hf,
)


def test_step1_static_kv_cache_unit():
    """单元测试：验证 TODO 1（StaticKVCache.update 的写入与零拷贝切片）。"""
    print("=== [Test 1/3] StaticKVCache.update() 单元测试 ===")
    dummy_cfg = ModelConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
    )
    cache = StaticKVCache(dummy_cfg, max_batch_size=2, max_seq_len=16, device="cpu", dtype=torch.float32)

    # 模拟 Prefill: 写入 5 个 token
    k1 = torch.randn(1, 2, 5, 16)
    v1 = torch.randn(1, 2, 5, 16)
    k_out, v_out = cache.update(layer_idx=0, k_new=k1, v_new=v1, start_pos=0)
    assert k_out.shape == (1, 2, 5, 16), f"Prefill shape 错了: {k_out.shape}"
    assert torch.allclose(k_out, k1) and torch.allclose(v_out, v1), "Prefill 写入内容不匹配！"

    # 模拟 Decode: 在 start_pos=5 写入 1 个新 token
    k2 = torch.randn(1, 2, 1, 16)
    v2 = torch.randn(1, 2, 1, 16)
    k_out2, v_out2 = cache.update(layer_idx=0, k_new=k2, v_new=v2, start_pos=5)
    assert k_out2.shape == (1, 2, 6, 16), f"Decode shape 错了: {k_out2.shape}"
    assert torch.allclose(k_out2[:, :, :5, :], k1), "Decode 覆盖或破坏了之前的 Prefill 缓存！"
    assert torch.allclose(k_out2[:, :, 5:6, :], k2), "Decode 新写入的槽位内容不匹配！"
    assert torch.allclose(v_out2[:, :, 5:6, :], v2), "Decode V 缓存新槽位内容不匹配！"
    print("[PASS] Test 1 通过！StaticKVCache.update() 行为完全正确。\n")


@torch.inference_mode()
def test_step2_and_step3_e2e():
    """端到端对齐测试：验证 TODO 2/3/4 的贪心输出与 v0 黄金基线 100% 一致。"""
    golden_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_v0.json")
    with open(golden_path, "r", encoding="utf-8") as f:
        golden = json.load(f)

    model_dir = snapshot_download(golden["model_id"], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    v1_gen = KVCacheGenerator(model, eos_token_id=model.config.eos_token_id)

    print("=== [Test 2/3] 短 Prompt 对齐 golden_v0.json（32 tokens 贪心逐字一致）===")
    v1_tokens, m = v1_gen.generate(
        golden["input_ids"], max_new_tokens=32, temperature=0.0, stop_on_eos=False
    )
    expected = golden["expected_tokens_32"]
    if v1_tokens != expected:
        for i, (a, b) in enumerate(zip(v1_tokens, expected)):
            if a != b:
                print(
                    f"[FAIL] 第 {i} 步首次出现分歧: "
                    f"v1={a} ({tokenizer.decode([a])!r}) vs golden_v0={b} ({tokenizer.decode([b])!r})"
                )
                break
        raise AssertionError("v1 输出与 golden_v0 不一致！请重点排查 position_ids、start_pos 或 is_causal。")
    print(f"[PASS] Test 2 通过！32 tokens 与 v0/HF 100% 一致（TTFT={m.ttft_ms:.2f}ms, TPOT={m.tpot_ms:.2f}ms）。\n")

    print("=== [Test 3/3] 较长 Prompt (~160 tokens) 对齐 NaiveGenerator ===")
    long_prompt = "大模型推理优化的核心技术包括 KV Cache、Continuous Batching、PagedAttention 和量化。" * 8
    messages = [{"role": "user", "content": long_prompt + "\n请基于上文总结 3 个关键词。"}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    long_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    v0_gen = NaiveGenerator(model, eos_token_id=model.config.eos_token_id)
    v0_tokens, _ = v0_gen.generate(long_ids, max_new_tokens=32, temperature=0.0, stop_on_eos=False)
    v1_long_tokens, _ = v1_gen.generate(long_ids, max_new_tokens=32, temperature=0.0, stop_on_eos=False)
    assert v1_long_tokens == v0_tokens, "长 Prompt 下 v1 与 v0 输出不一致！"
    print("[PASS] Test 3 通过！恭喜，你已经完整通关第 2 关（v1）！可以运行 python scripts/run_v1.py 看加速比了！")


if __name__ == "__main__":
    test_step1_static_kv_cache_unit()
    test_step2_and_step3_e2e()
