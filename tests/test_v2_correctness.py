"""第 3 关（v2）自动验收测试：分 3 步检查 TODO 1 ~ TODO 4 是否全部正确。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from huggingface_hub import snapshot_download
import torch
from transformers import AutoTokenizer

from mini_infer import (
    BatchedKVCache,
    ContinuousBatchEngine,
    KVCacheGenerator,
    ModelConfig,
    Scheduler,
    SeqStatus,
    Sequence,
    load_qwen3_from_hf,
)


def test_step1_batched_kv_cache_unit():
    """单元测试 1：验证 TODO 1（BatchedKVCache.update_decode 变长写入与 attn_mask）。"""
    print("=== [Test 1/3] BatchedKVCache.update_decode() 单元测试 ===")
    cfg = ModelConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    )
    cache = BatchedKVCache(cfg, max_batch_size=4, max_seq_len=32, device="cpu", dtype=torch.float32)

    # 给 slot 2 预填充 3 个 token，给 slot 0 预填充 6 个 token
    k_s2 = torch.randn(1, 2, 3, 16)
    v_s2 = torch.randn(1, 2, 3, 16)
    cache.update_prefill(0, k_s2, v_s2, slot_ids=torch.tensor([2]))

    k_s0 = torch.randn(1, 2, 6, 16)
    v_s0 = torch.randn(1, 2, 6, 16)
    cache.update_prefill(0, k_s0, v_s0, slot_ids=torch.tensor([0]))

    # 并行 Decode：batch[0] 是 slot 2 (pos=3)，batch[1] 是 slot 0 (pos=6)
    k_dec = torch.randn(2, 2, 1, 16)
    v_dec = torch.randn(2, 2, 1, 16)
    slot_ids = torch.tensor([2, 0], dtype=torch.long)
    positions = torch.tensor([3, 6], dtype=torch.long)

    k_full, v_full, attn_mask = cache.update_decode(0, k_dec, v_dec, slot_ids, positions)
    assert k_full.shape == (2, 2, 7, 16), f"k_full shape 错了: {k_full.shape}"
    assert v_full.shape == (2, 2, 7, 16), f"v_full shape 错了: {v_full.shape}"
    assert attn_mask.shape == (2, 1, 1, 7) and attn_mask.dtype == torch.bool, f"attn_mask 错了: {attn_mask.shape}, {attn_mask.dtype}"

    # 检查 slot 2 的前 3 个旧值和第 4 个新值，以及 mask=[T,T,T,T,F,F,F]
    assert torch.allclose(k_full[0, :, :3, :], k_s2[0])
    assert torch.allclose(k_full[0, :, 3:4, :], k_dec[0])
    assert attn_mask[0, 0, 0].tolist() == [True, True, True, True, False, False, False]

    # 检查 slot 0 的前 6 个旧值和第 7 个新值，以及 mask 全 True
    assert torch.allclose(k_full[1, :, :6, :], k_s0[0])
    assert torch.allclose(k_full[1, :, 6:7, :], k_dec[1])
    assert attn_mask[1, 0, 0].tolist() == [True] * 7
    print("[PASS] Test 1 通过！变长多槽位 KV 写入与布尔 Mask 完全正确。\n")


def test_step2_scheduler_unit():
    """单元测试 2：验证 TODO 2 & TODO 3（Continuous Batching 槽位分配、动态插队与即时回收）。"""
    print("=== [Test 2/3] Scheduler.schedule() & postprocess() 单元测试 ===")
    sched = Scheduler(max_batch_size=2, eos_token_id=99)
    s0 = Sequence(seq_id=0, prompt_ids=[1, 2, 3], max_new_tokens=2)
    s1 = Sequence(seq_id=1, prompt_ids=[4, 5], max_new_tokens=3)
    s2 = Sequence(seq_id=2, prompt_ids=[6, 7, 8, 9], max_new_tokens=2)
    for s in (s0, s1, s2):
        sched.add_sequence(s)

    # Step 1: Prefill s0（占 1 个槽位）
    mode, seqs = sched.schedule()
    assert mode == "prefill" and [s.seq_id for s in seqs] == [0]
    sched.postprocess(mode, seqs, [10])
    assert s0.cur_pos == 3 and s0.status == SeqStatus.RUNNING

    # Step 2: 还有空槽位，Prefill s1（占第 2 个槽位，槽位满）
    mode, seqs = sched.schedule()
    assert mode == "prefill" and [s.seq_id for s in seqs] == [1]
    sched.postprocess(mode, seqs, [20])
    assert len(sched.free_slots) == 0

    # Step 3: 槽位已满，进入 Batched Decode [s0, s1]；s0 达到 max_new_tokens=2 立刻释放槽位！
    mode, seqs = sched.schedule()
    assert mode == "decode" and [s.seq_id for s in seqs] == [0, 1]
    sched.postprocess(mode, seqs, [11, 21])
    assert s0.status == SeqStatus.FINISHED and s0.slot_id is None
    assert len(sched.free_slots) == 1 and [s.seq_id for s in sched.running] == [1]

    # Step 4: s0 释放槽位后，下一拍 s2 立刻插队做 Prefill，绝不等 s1 结束！
    mode, seqs = sched.schedule()
    assert mode == "prefill" and [s.seq_id for s in seqs] == [2], "s0 结束后 s2 应立刻插队 Prefill！"
    sched.postprocess(mode, seqs, [30])
    assert len(sched.running) == 2

    # Step 5: s1 命中 EOS(99) 结束，s2 达到 max_new_tokens=2 结束
    mode, seqs = sched.schedule()
    assert mode == "decode" and [s.seq_id for s in seqs] == [1, 2]
    sched.postprocess(mode, seqs, [99, 31])
    assert not sched.has_unfinished() and len(sched.free_slots) == 2
    print("[PASS] Test 2 通过！动态插队与 KV 槽位即时回收逻辑完全正确。\n")


@torch.inference_mode()
def test_step3_e2e_matches_v1():
    """端到端对齐测试：8 条长短不一的并发请求（max_batch_size=4 强制触发排队+插队），
    验证 ContinuousBatchEngine 的每一条输出都与单条运行的 v1 完全一致！"""
    print("=== [Test 3/3] 8 条变长并发请求端到端对齐 v1 ===")
    model_dir = snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = load_qwen3_from_hf(model_dir, device="cuda", dtype=torch.float16)

    prompts = [
        ("什么是 KV Cache？", 16),
        ("请用简洁的语言解释一下 PagedAttention 的核心思想是什么。", 32),
        ("1+1 等于几？", 10),
        ("请列举三个常见的 Transformer 位置编码方法，并简短说明。", 28),
        ("Python 的 GIL 是什么？", 20),
        ("用一句话说明 Prefill 和 Decode 的区别。", 24),
        ("GPU 的 HBM 和 SRAM 哪个带宽更大？", 14),
        ("什么是 Continuous Batching？为什么它能提升吞吐？", 30),
    ]
    encoded = []
    for text, max_tok in prompts:
        msg = [{"role": "user", "content": text}]
        p = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded.append((tokenizer.encode(p, add_special_tokens=False), max_tok))

    # 1. 用 v1 逐条运行得到参考答案
    v1 = KVCacheGenerator(model, eos_token_id=model.config.eos_token_id)
    v1_results = []
    for ids, max_tok in encoded:
        toks, _ = v1.generate(ids, max_new_tokens=max_tok, temperature=0.0, stop_on_eos=True)
        v1_results.append(toks)

    # 2. 用 v2 ContinuousBatchEngine (max_batch_size=4) 并发运行全部 8 条
    engine = ContinuousBatchEngine(model, max_batch_size=4, max_seq_len=512)
    for ids, max_tok in encoded:
        engine.add_request(ids, max_new_tokens=max_tok, temperature=0.0, stop_on_eos=True)
    v2_map = engine.run_all()

    exact_cnt = 0
    for i, ref_toks in enumerate(v1_results):
        got_toks = v2_map[i].generated_ids
        first_diff = next((k for k, (a, b) in enumerate(zip(got_toks, ref_toks)) if a != b), min(len(got_toks), len(ref_toks)))
        is_exact = got_toks == ref_toks
        if is_exact:
            exact_cnt += 1
        print(f"  Req {i} (prompt={len(encoded[i][0]):2d}, gen={len(got_toks):2d}/{len(ref_toks):2d}): exact={is_exact} (prefix_match={first_diff})")
        # 允许极罕见 FP16 batch GEMM 尾步漂移，但前 10 token 必须 100% 一致且绝大多数完全一致
        assert first_diff >= min(10, len(ref_toks)), f"Req {i} 早期就出现偏差，请检查 slot_ids / positions / attn_mask！"

    assert exact_cnt >= 6, f"完全一致条数偏低 ({exact_cnt}/8)，请排查变长 Mask 或位置编码！"
    print(f"\n[PASS] Test 3 通过（{exact_cnt}/8 条 100% 逐字对齐）！恭喜通关第 3 关（v2），快跑 python scripts/run_v2.py 看多并发吞吐暴涨！")


if __name__ == "__main__":
    test_step1_batched_kv_cache_unit()
    test_step2_scheduler_unit()
    test_step3_e2e_matches_v1()
