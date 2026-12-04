"""v4: Prefix Caching（自动前缀缓存复用 — 对标 vLLM APC / SGLang RadixAttention，动手练手版）。

为什么需要 v4？
- 线上大量请求共享超长公共前缀（System Prompt、Agent 工具定义、多轮对话历史、RAG 公共文档）。
- 没有 Prefix Caching 时，每来一条新请求都要把长达 2K 的公共前缀重算一遍 Prefill！
- 既然 v3 已经把 KV Cache 切成了固定大小的物理页（block_size=16），只需给每个“写满的物理页”
  算一个【前缀滚雪球哈希】：
      h_0 = hash((-1, tuple(tokens[0:16])))
      h_1 = hash((h_0, tuple(tokens[16:32])))
      ...
  新请求到来时，只要前缀哈希命中，就直接把对应的物理页挂进自己的 block_table（ref_count += 1），
  彻底跳过前缀计算，只对“未命中的后缀”做 Suffix Prefill！

本关共有 4 个核心 TODO（全都在本文件中，约 60 行代码）：
- TODO 1: compute_block_hash() & PrefixBlockManager.allocate_for_prefill()
          — 滚雪球块哈希、前缀命中复活/共享、未命中时 LRU 驱逐并注册新满块哈希
- TODO 2: PrefixBlockManager.free()
          — 惰性回收：ref_count 归零时放回 free_blocks 尾部，但【保留哈希映射】供后续请求复用！
- TODO 3: PrefixPagedKVCache.paged_prefill_attention()
          — 呼应 v1 留下的思考题！实现“右下对齐”的后缀因果掩码（k_pos <= q_pos）
- TODO 4: PrefixCacheEngine._build_prefill_context() & step()
          — 只把未命中的后缀送进模型做 Suffix Prefill

完成后运行验收：
    python tests/test_v4_correctness.py
再跑 2K 共享 System Prompt 的 TTFT 暴跌实验：
    python scripts/run_v4.py
"""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import repeat_kv
from .v0_naive import NaiveGenerator
from .v2_continuous_batching import SeqStatus
from .v3_paged_attention import (
    BlockManager,
    PagedContext,
    PagedEngine,
    PagedKVCache,
    PagedScheduler,
    PagedSequence,
)


@dataclass
class PrefixSequence(PagedSequence):
    """在 PagedSequence 基础上记录本次 Prefill 命中了多少前缀缓存 token。"""

    num_cached_tokens: int = 0


def compute_block_hash(prev_hash: int, block_tokens: List[int]) -> int:
    """计算滚雪球块哈希（包含全部历史前缀信息）。

    注意：为什么必须把 prev_hash 一起算进去？
    因为 Causal Attention 下，第 i 块的 KV 值依赖前面 0..i-1 块的全部内容！
    """
    # ==================================================================
    # TODO 1a (v4): 一行实现滚雪球哈希
    # 提示：return hash((prev_hash, tuple(block_tokens)))
    # ==================================================================
    return hash((prev_hash, tuple(block_tokens)))


class PrefixBlockManager(BlockManager):
    """支持哈希查找、多请求引用计数共享与 LRU 惰性淘汰的分页块管理器。"""

    def __init__(self, num_blocks: int, block_size: int = 16):
        super().__init__(num_blocks=num_blocks, block_size=block_size)
        # hash_to_block: block_hash -> physical_block_id（包含正在用 + 已被释放但尚未覆写的缓存块！）
        self.hash_to_block: Dict[int, int] = {}
        # block_hashes[bid]: 该物理块当前记录的哈希值（-1 表示无有效哈希）
        self.block_hashes: List[int] = [-1] * num_blocks

        # 统计指标
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0

    def can_allocate(self, num_tokens: int, prompt_ids: Optional[List[int]] = None) -> bool:
        """检查剩余空闲块（加上可直接共享的活跃前缀块）是否够分配。"""
        if prompt_ids is None:
            return super().can_allocate(num_tokens)
        # 精确估算需要新占用的空闲块数（已 ref_count > 0 的命中块不消耗 free_blocks！）
        needed = self.num_blocks_for_tokens(len(prompt_ids))
        max_cacheable = (len(prompt_ids) - 1) // self.block_size
        free_needed = 0
        prev_h = -1
        prefix_hit = True
        for i in range(needed):
            blk_toks = prompt_ids[i * self.block_size : (i + 1) * self.block_size]
            if prefix_hit and i < max_cacheable and len(blk_toks) == self.block_size:
                h = compute_block_hash(prev_h, blk_toks)
                bid = self.hash_to_block.get(h)
                if bid is not None:
                    prev_h = h
                    if self.ref_counts[bid] == 0:
                        free_needed += 1  # 需要从 free_blocks 复活
                    continue
                prefix_hit = False
            free_needed += 1
        return self.num_free_blocks >= free_needed

    def allocate_for_prefill(self, seq: PrefixSequence) -> None:
        """为 Prefill 分配物理页：前缀命中直接复用，未命中按 LRU 分配并注册满块哈希。"""
        # ==================================================================
        # TODO 1b (v4): 实现带 Prefix Caching 的 allocate_for_prefill()
        #
        # 核心细节（非常经典，面试必问！）：
        #   - 为什么最多只能命中 max_cacheable = (len(seq.prompt_ids) - 1) // self.block_size 块？
        #     因为即使整条 prompt 长度恰好是 block_size 的整数倍且全命中，
        #     我们也必须至少留出最后 1 个未命中 token 送进模型，才能算出首字 logits！
        #
        # 逐步实现：
        #   prompt_len = len(seq.prompt_ids)
        #   num_blocks_needed = self.num_blocks_for_tokens(prompt_len)
        #   max_cacheable = (prompt_len - 1) // self.block_size
        #   seq.num_cached_tokens = 0
        #   prev_h = -1
        #   prefix_matching = True
        #
        #   for i in range(num_blocks_needed):
        #       blk_toks = seq.prompt_ids[i * self.block_size : (i + 1) * self.block_size]
        #       is_full = (len(blk_toks) == self.block_size)
        #       h = compute_block_hash(prev_h, blk_toks) if is_full else -1
        #
        #       # 情况 A：前缀仍在连续命中，且本块在允许缓存范围内，且哈希表命中！
        #       if prefix_matching and i < max_cacheable and is_full and h in self.hash_to_block:
        #           bid = self.hash_to_block[h]
        #           if self.ref_counts[bid] == 0:
        #               # 物理块处于“已释放但仍缓存”状态 -> 从 free_blocks 中复活！
        #               self.free_blocks.remove(bid)
        #           self.ref_counts[bid] += 1
        #           seq.block_table.append(bid)
        #           seq.num_cached_tokens += self.block_size
        #           prev_h = h
        #       else:
        #           # 情况 B：首次未命中（之后所有块都不可再前缀命中！）
        #           prefix_matching = False
        #           assert self.num_free_blocks >= 1, "物理块不足！"
        #           bid = self.free_blocks.popleft()  # LRU：从队头淘汰最久未用的空闲块
        #
        #           # 若该物理块之前残留着旧哈希映射，必须先从 hash_to_block 清除！
        #           old_h = self.block_hashes[bid]
        #           if old_h != -1:
        #               if self.hash_to_block.get(old_h) == bid:
        #                   del self.hash_to_block[old_h]
        #               self.block_hashes[bid] = -1
        #
        #           self.ref_counts[bid] = 1
        #           seq.block_table.append(bid)
        #
        #           # 若这个新分配的块是“满块”且之前还没被别的块注册过，立刻注册哈希供后续请求复用！
        #           if is_full and h != -1:
        #               if h not in self.hash_to_block:
        #                   self.hash_to_block[h] = bid
        #                   self.block_hashes[bid] = h
        #               prev_h = h
        #
        #   最后更新统计：
        #   self.total_prompt_tokens += prompt_len
        #   self.total_cached_tokens += seq.num_cached_tokens
        # ==================================================================
        prompt_len = len(seq.prompt_ids)
        num_blocks_needed = self.num_blocks_for_tokens(prompt_len)
        max_cacheable = (prompt_len - 1) // self.block_size
        seq.num_cached_tokens = 0
        prev_h = -1
        prefix_matching = True

        for i in range(num_blocks_needed):
            blk_toks = seq.prompt_ids[i * self.block_size : (i + 1) * self.block_size]
            is_full = (len(blk_toks) == self.block_size)
            h = compute_block_hash(prev_h, blk_toks) if is_full else -1

            # 情况 A：前缀仍在连续命中，且本块在允许缓存范围内，且哈希表命中
            if prefix_matching and i < max_cacheable and is_full and h in self.hash_to_block:
                bid = self.hash_to_block[h]
                if self.ref_counts[bid] == 0:
                    # 物理块处于“已释放但仍缓存”状态 -> 从 free_blocks 中复活
                    self.free_blocks.remove(bid)
                self.ref_counts[bid] += 1
                seq.block_table.append(bid)
                seq.num_cached_tokens += self.block_size
                prev_h = h
            else:
                # 情况 B：首次未命中（之后所有块都不可再前缀命中）
                prefix_matching = False
                assert self.num_free_blocks >= 1, "物理块不足！"
                bid = self.free_blocks.popleft()  # LRU：从队头淘汰最久未用的空闲块

                # 若该物理块之前残留着旧哈希映射，必须先从 hash_to_block 清除
                old_h = self.block_hashes[bid]
                if old_h != -1:
                    if self.hash_to_block.get(old_h) == bid:
                        del self.hash_to_block[old_h]
                    self.block_hashes[bid] = -1

                self.ref_counts[bid] = 1
                seq.block_table.append(bid)

                # 若这个新分配的块是“满块”且之前还没被别的块注册过，立刻注册哈希供后续请求复用
                if is_full and h != -1:
                    if h not in self.hash_to_block:
                        self.hash_to_block[h] = bid
                        self.block_hashes[bid] = h
                    prev_h = h

        self.total_prompt_tokens += prompt_len
        self.total_cached_tokens += seq.num_cached_tokens

    def append_slot(self, seq: PrefixSequence) -> None:
        """Decode 跨页扩容：从 LRU 队头取块并清理旧哈希（已为你写好，注意和 TODO 1b 一致）。"""
        if seq.cur_pos % self.block_size == 0:
            assert self.num_free_blocks >= 1, "物理块耗尽！"
            bid = self.free_blocks.popleft()
            old_h = self.block_hashes[bid]
            if old_h != -1:
                if self.hash_to_block.get(old_h) == bid:
                    del self.hash_to_block[old_h]
                self.block_hashes[bid] = -1
            self.ref_counts[bid] = 1
            seq.block_table.append(bid)

    def free(self, seq: PrefixSequence) -> None:
        """惰性回收：ref_count 归零时把块放回 LRU 队尾，但【绝不删除 hash_to_block】！"""
        # ==================================================================
        # TODO 2 (v4): 实现支持惰性缓存保留的 PrefixBlockManager.free()
        #
        # 思考：为什么不能在这里 del self.hash_to_block[h]？
        #   因为请求 0 结束后，1 秒后请求 1 带着同一个 System Prompt 来了，
        #   物理显存里的数据还在！只要没被 LRU 覆写，请求 1 就能直接复活命中！
        #
        # 实现：
        #   遍历 bid in seq.block_table:
        #     self.ref_counts[bid] -= 1
        #     if self.ref_counts[bid] == 0:
        #         self.free_blocks.append(bid)  # 放到队尾（最近刚用过，最晚被 LRU 淘汰）
        #   seq.block_table.clear()
        # ==================================================================
        for bid in seq.block_table:
            self.ref_counts[bid] -= 1
            if self.ref_counts[bid] == 0:
                self.free_blocks.append(bid)
        seq.block_table.clear()


class PrefixPagedKVCache(PagedKVCache):
    """在 v3 PagedKVCache 基础上增加后缀 Prefill 注意力计算（支持命中前缀缓存后只算后缀）。"""

    def paged_prefill_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        block_tables: torch.Tensor,
        num_cached_tokens: int,
        n_rep: int,
    ) -> torch.Tensor:
        """单条序列命中前缀缓存后的 Suffix Prefill 注意力。

        Args:
            layer_idx:         层号
            q:                 [1, num_heads, L_suffix, head_dim]（仅包含未命中的后缀 Q！）
            block_tables:      [1, num_blocks]（包含命中前缀块 + 新写入后缀块的完整页表）
            num_cached_tokens: 命中的前缀长度（例如 1024）
            n_rep:             GQA 重复倍数

        Returns:
            attn_out:          [1, num_heads, L_suffix, head_dim]
        """
        # ==================================================================
        # TODO 3 (v4): 实现“右下对齐”因果掩码的 Suffix Prefill Attention！
        #
        # 回忆我们在第 2 关（v1）留下的经典思考题：
        #   此时 L_q = q.shape[2]（例如 20 个新后缀 token，绝对位置是 num_cached .. num_cached + L_q - 1），
        #   而从分页池 gather 出来的 K/V 覆盖 [0 .. max_kv_len - 1]（例如 1056 个槽位）。
        #   如果传 is_causal=True，SDPA 会把三角掩码对齐到左上角，彻底算错！
        #
        # 正确做法（6 行代码，同时也是 Chunked Prefill 的核心数学公式！）：
        #   1) bsz, max_num_blocks = block_tables.shape  # bsz == 1
        #      l_q = q.shape[2]
        #      max_kv_len = max_num_blocks * self.block_size
        #   2) 用页表 gather 完整 K/V（前缀缓存块 + 刚 write_kv 写入的后缀块）：
        #      k_blocks = self.k_pool[layer_idx][block_tables]
        #      v_blocks = self.v_pool[layer_idx][block_tables]
        #      k = k_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        #      v = v_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        #   3) GQA 广播：k = repeat_kv(k, n_rep), v = repeat_kv(v, n_rep)
        #   4) 构造“右下对齐”因果掩码 [1, 1, L_q, max_kv_len]：
        #      q_pos = torch.arange(num_cached_tokens, num_cached_tokens + l_q, device=q.device).unsqueeze(1)
        #      k_pos = torch.arange(max_kv_len, device=q.device).unsqueeze(0)
        #      attn_mask = (k_pos <= q_pos).view(1, 1, l_q, max_kv_len)
        #      （验证：第 r 个后缀 query 的绝对位置是 num_cached + r，它能看到所有 <= num_cached + r 的 key，
        #        且自然遮掉了超过总长度的页尾空槽！）
        #   5) 返回 F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        # ==================================================================
        bsz, max_num_blocks = block_tables.shape  # bsz == 1
        l_q = q.shape[2]
        max_kv_len = max_num_blocks * self.block_size

        k_blocks = self.k_pool[layer_idx][block_tables]
        v_blocks = self.v_pool[layer_idx][block_tables]
        k = k_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)

        q_pos = torch.arange(num_cached_tokens, num_cached_tokens + l_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(max_kv_len, device=q.device).unsqueeze(0)
        attn_mask = (k_pos <= q_pos).view(1, 1, l_q, max_kv_len)

        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)


class PrefixScheduler(PagedScheduler):
    """使用 PrefixBlockManager.can_allocate(len, prompt_ids) 的调度器（已写好）。"""

    def schedule(self) -> Tuple[str, List[PrefixSequence]]:
        if (
            self.waiting
            and len(self.running) < self.max_batch_size
            and self.bm.can_allocate(len(self.waiting[0].prompt_ids), self.waiting[0].prompt_ids)
        ):
            seq = self.waiting.popleft()
            self.bm.allocate_for_prefill(seq)
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            return ("prefill", [seq])
        return super().schedule()


class PrefixCacheEngine(PagedEngine):
    """带自动前缀缓存复用（APC）的分页推理引擎。"""

    def __init__(
        self,
        model: torch.nn.Module,
        num_blocks: int = 256,
        block_size: int = 16,
        max_batch_size: int = 32,
    ):
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.block_size = block_size

        self.kv_cache = PrefixPagedKVCache(
            config=model.config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=str(self.device),
            dtype=self.dtype,
        )
        self.block_manager = PrefixBlockManager(num_blocks=num_blocks, block_size=block_size)
        self.scheduler = PrefixScheduler(
            block_manager=self.block_manager,
            max_batch_size=max_batch_size,
            eos_token_id=model.config.eos_token_id,
        )
        self._next_seq_id = 0

    def add_request(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        stop_on_eos: bool = True,
    ) -> PrefixSequence:
        seq = PrefixSequence(
            seq_id=self._next_seq_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_on_eos=stop_on_eos,
        )
        self._next_seq_id += 1
        self.scheduler.add_sequence(seq)
        return seq

    def _build_prefill_context(self, seq: PrefixSequence) -> PagedContext:
        """只为未命中缓存的后缀位置 [seq.num_cached_tokens, len(prompt_ids)) 构造物理槽位映射！"""
        # ==================================================================
        # TODO 4a (v4): 实现支持跳过前缀缓存的 _build_prefill_context()
        #
        # 步骤：
        #   1) 只遍历未命中区间：for pos in range(seq.num_cached_tokens, len(seq.prompt_ids)):
        #        slot = seq.block_table[pos // self.block_size] * self.block_size + (pos % self.block_size)
        #      转为 slot_mapping Tensor (dtype=torch.long, device=self.device)
        #   2) 如果 seq.num_cached_tokens > 0，还需要传入整条序列的页表供 paged_prefill_attention 读取前缀：
        #        block_tables = torch.tensor([seq.block_table], dtype=torch.long, device=self.device)
        #      否则 block_tables = None
        #   3) 返回 PagedContext(
        #          is_prefill=True,
        #          slot_mapping=slot_mapping,
        #          block_tables=block_tables,
        #          num_cached_tokens=seq.num_cached_tokens,
        #      )
        # ==================================================================
        slots = [
            seq.block_table[pos // self.block_size] * self.block_size + (pos % self.block_size)
            for pos in range(seq.num_cached_tokens, len(seq.prompt_ids))
        ]
        slot_mapping = torch.tensor(slots, dtype=torch.long, device=self.device)
        block_tables = None
        if seq.num_cached_tokens > 0:
            block_tables = torch.tensor([seq.block_table], dtype=torch.long, device=self.device)
        return PagedContext(
            is_prefill=True,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            num_cached_tokens=seq.num_cached_tokens,
        )
        

    @torch.inference_mode()
    def step(self) -> Tuple[str, int]:
        """推进一拍：Prefill 只算未命中后缀，Decode 直接复用 v3 逻辑！"""
        # ==================================================================
        # TODO 4b (v4): 实现 PrefixCacheEngine.step()
        #
        # 提示：
        #   1) mode, seqs = self.scheduler.schedule()
        #      if mode == "idle": return ("idle", 0)
        #   2) if mode == "prefill":
        #      - seq = seqs[0]
        #      - paged_ctx = self._build_prefill_context(seq)
        #      - 关键点：只喂入未命中的后缀 token，且 position_ids 必须从 seq.num_cached_tokens 起步！
        #        uncached_ids = seq.prompt_ids[seq.num_cached_tokens:]
        #        input_ids    = torch.tensor([uncached_ids], dtype=torch.long, device=self.device)
        #        position_ids = torch.arange(
        #            seq.num_cached_tokens, len(seq.prompt_ids), dtype=torch.long, device=self.device
        #        ).unsqueeze(0)
        #      - logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)
        #      - 采样得到 next_token_ids（长度 1 的 list[int]）
        #   3) elif mode == "decode":
        #      - 完全和 v3 一样：self._build_decode_context(seqs) + self.model(...) + 采样！
        #   4) self.scheduler.postprocess(mode, seqs, next_token_ids)
        #   5) return (mode, len(seqs))
        # ==================================================================
        mode, seqs = self.scheduler.schedule()
        if mode == "idle": 
            return ("idle", 0)
        elif mode == "prefill":
            seq = seqs[0]
            paged_ctx = self._build_prefill_context(seq)
            seq = seqs[0]
            paged_ctx = self._build_prefill_context(seq)

            # 只喂入未命中的后缀 token，且 position_ids 从 seq.num_cached_tokens 起步
            uncached_ids = seq.prompt_ids[seq.num_cached_tokens:]
            input_ids = torch.tensor([uncached_ids], dtype=torch.long, device=self.device)
            position_ids = torch.arange(
                seq.num_cached_tokens, len(seq.prompt_ids), dtype=torch.long, device=self.device
            ).unsqueeze(0)
            logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)

            if seq.temperature <= 0.0:
                next_token_ids = [int(logits[0, -1, :].argmax(dim=-1).item())]
            else:
                next_token_ids = [
                    int(NaiveGenerator.sample_next_token(logits[0:1, -1, :], temperature=seq.temperature).item())
                ]
        elif mode == "decode":
            paged_ctx = self._build_decode_context(seqs)
            input_ids = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.long, device=self.device)
            position_ids = torch.tensor([[s.cur_pos] for s in seqs], dtype=torch.long, device=self.device)
            logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)

            if all(s.temperature <= 0.0 for s in seqs):
                next_token_ids = logits[:, -1, :].argmax(dim=-1).tolist()
            else:
                next_token_ids = [
                    int(NaiveGenerator.sample_next_token(logits[i:i+1, -1, :], temperature=s.temperature).item())
                    for i, s in enumerate(seqs)
                ]
        else:
            raise ValueError(f"未知的调度模式: {mode}")

        self.scheduler.postprocess(mode, seqs, next_token_ids)
        return (mode, len(seqs))

