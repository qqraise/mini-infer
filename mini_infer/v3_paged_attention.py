"""v3: PagedAttention（分页 KV Cache 显存池 + 虚拟内存页表映射，动手练手版）。

为什么需要 v3？
- v2 的 BatchedKVCache 必须为每条并发请求预先锁死整段 max_seq_len（例如 1024/2048）连续显存；
  如果请求只用了 40 个 token，95% 以上显存都被内部碎片白白浪费！
- v3 借鉴操作系统虚拟内存分页：把 GPU KV 显存切成大量固定大小（如 block_size=16）的物理页，
  请求写满 16 个 token 才按需领 1 个新页，逻辑上连续、物理上可以完全离散，结束立刻回收！

本关共有 4 个核心 TODO（全都在本文件中，约 55 行代码）：
- TODO 1: BlockManager（allocate_for_prefill / append_slot / free）— 分页分配、跨页扩容与回收
- TODO 2: PagedKVCache.write_kv()                                  — 类似 vLLM reshape_and_cache 写入
- TODO 3: PagedKVCache.paged_decode_attention()                    — 按页表 block_tables 跨非连续物理块算注意力
- TODO 4: PagedEngine._build_slot_mapping() & step()               — 逻辑位置 → 物理槽位映射与引擎推进

完成后运行验收：
    python tests/test_v3_correctness.py
再跑“同显存预算大比拼”（看同样 128 MB KV 显存，v2 只能并发 1 条 vs v3 并发 16 条的吞吐暴涨！）：
    python scripts/run_v3.py
"""

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Deque, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .model import repeat_kv
from .v0_naive import NaiveGenerator
from .v2_continuous_batching import SeqStatus


@dataclass
class PagedSequence:
    """带虚拟页表（block_table）的推理请求。"""

    seq_id: int
    prompt_ids: List[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    stop_on_eos: bool = True

    status: SeqStatus = SeqStatus.WAITING
    block_table: List[int] = field(default_factory=list)  # 逻辑页号 -> 物理页号
    generated_ids: List[int] = field(default_factory=list)
    cur_pos: int = 0  # 下一步 Decode 要写入的逻辑 token 位置（Prefill 完后等于 len(prompt_ids)）

    arrival_time: float = 0.0
    first_token_time: float = 0.0
    finish_time: float = 0.0

    @property
    def last_token_id(self) -> int:
        return self.generated_ids[-1]

    @property
    def num_generated(self) -> int:
        return len(self.generated_ids)


@dataclass
class PagedContext:
    """单步前向传给模型的分页元数据（零 CPU-GPU 同步点！）。"""

    is_prefill: bool
    slot_mapping: torch.Tensor                  # [N_tokens] (torch.long)，每个新 token 的物理展平槽位号
    block_tables: Optional[torch.Tensor] = None # [B, max_num_blocks] (torch.long)，Decode 阶段页表矩阵
    context_lens: Optional[torch.Tensor] = None # [B] (torch.long)，每条序列当前总有效长度（含本步新 token）
    num_cached_tokens: int = 0                  # v4 Prefix Caching 命中的前缀 token 数


class BlockManager:
    """GPU 物理 KV 块的虚拟内存管理器（为 v4 Prefix Caching 预留了 ref_counts）。"""

    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: Deque[int] = deque(range(num_blocks))
        self.ref_counts: List[int] = [0] * num_blocks

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def num_blocks_for_tokens(self, num_tokens: int) -> int:
        return math.ceil(num_tokens / self.block_size)

    def can_allocate(self, num_tokens: int) -> bool:
        return self.num_free_blocks >= self.num_blocks_for_tokens(num_tokens)

    def can_append(self, seq: PagedSequence) -> bool:
        """检查给 seq 写入位置 seq.cur_pos 时是否还有足够物理块。"""
        # 只有恰好跨进新页边界（cur_pos % block_size == 0）时才需要申请 1 个新块！
        need_new_block = (seq.cur_pos % self.block_size == 0)
        return (not need_new_block) or (self.num_free_blocks >= 1)

    def allocate_for_prefill(self, seq: PagedSequence) -> None:
        """为即将 Prefill 的序列按需分配 ceil(prompt_len / block_size) 个物理页。"""
        # ==================================================================
        # TODO 1a (v3): 实现 BlockManager.allocate_for_prefill()
        #
        # 步骤：
        #   1) needed = self.num_blocks_for_tokens(len(seq.prompt_ids))
        #   2) assert self.num_free_blocks >= needed, "物理块不足！"
        #   3) 循环 needed 次：
        #        bid = self.free_blocks.popleft()
        #        self.ref_counts[bid] = 1
        #        seq.block_table.append(bid)
        # ==================================================================
        needed = self.num_blocks_for_tokens(len(seq.prompt_ids))
        assert self.num_free_blocks >= needed, "物理块不足！"
        for _ in range(needed):
            bid = self.free_blocks.popleft()
            self.ref_counts[bid] = 1
            seq.block_table.append(bid)

    def append_slot(self, seq: PagedSequence) -> None:
        """Decode 写入 seq.cur_pos 前，若刚好写满上一页，则动态分配 1 个新物理页。"""
        # ==================================================================
        # TODO 1b (v3): 实现 BlockManager.append_slot()
        #
        # 提示：
        #   - 只有当 seq.cur_pos % self.block_size == 0 时，才需要申请新页：
        #     assert self.num_free_blocks >= 1, "物理块耗尽！"
        #     bid = self.free_blocks.popleft()
        #     self.ref_counts[bid] = 1
        #     seq.block_table.append(bid)
        #   - 否则当前页还有空槽，什么都不用做！
        # ==================================================================
        if seq.cur_pos % self.block_size == 0:
            assert self.num_free_blocks >= 1, "物理块耗尽！"
            bid = self.free_blocks.popleft()
            self.ref_counts[bid] = 1
            seq.block_table.append(bid)
        

    def free(self, seq: PagedSequence) -> None:
        """请求结束或被抢占时，归还该序列持有的全部物理页。"""
        # ==================================================================
        # TODO 1c (v3): 实现 BlockManager.free()
        #
        # 步骤：
        #   遍历 bid in seq.block_table：
        #     self.ref_counts[bid] -= 1
        #     if self.ref_counts[bid] == 0:
        #         self.free_blocks.append(bid)
        #   最后清空 seq.block_table.clear()
        # ==================================================================
        for bid in seq.block_table:
            self.ref_counts[bid] -= 1
            if self.ref_counts[bid] == 0:
                self.free_blocks.append(bid)
        seq.block_table.clear()


class PagedKVCache:
    """分页物理 KV 显存池（布局对齐 vLLM / nano-vllm）。

    物理池形状：
        k_pool: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
        v_pool: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]

    精妙之处：
        将单层展平为 [num_blocks * block_size, num_kv_heads, head_dim] 后，
        任意逻辑位置 pos 对应的物理展平槽位号就是：
            slot = block_table[pos // block_size] * block_size + (pos % block_size)
        Prefill 和 Decode 写入彻底统一为同一个 write_kv(slot_mapping) 操作！
    """

    is_paged = True

    def __init__(
        self,
        config: ModelConfig,
        num_blocks: int,
        block_size: int = 16,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.num_layers = config.num_hidden_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        pool_shape = (
            self.num_layers,
            num_blocks,
            block_size,
            self.num_kv_heads,
            self.head_dim,
        )
        self.k_pool = torch.zeros(pool_shape, device=device, dtype=dtype)
        self.v_pool = torch.zeros(pool_shape, device=device, dtype=dtype)

    def memory_mb(self) -> float:
        total_bytes = (
            self.k_pool.numel() * self.k_pool.element_size()
            + self.v_pool.numel() * self.v_pool.element_size()
        )
        return total_bytes / (1024 ** 2)

    @staticmethod
    def num_blocks_for_memory_mb(
        config: ModelConfig, memory_mb: float, block_size: int = 16, dtype: torch.dtype = torch.float16
    ) -> int:
        """根据给定显存预算（MB），计算能切出多少个物理页（真实 vLLM 启动探测显存的核心公式）。"""
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        bytes_per_block = 2 * config.num_hidden_layers * block_size * config.num_key_value_heads * config.head_dim * elem_bytes
        return int((memory_mb * 1024 ** 2) // bytes_per_block)

    def write_kv(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """把新算出的 K/V 按物理槽位映射 slot_mapping 写入分页池（Prefill / Decode 通用）。

        Args:
            layer_idx:    层索引
            k_new, v_new: [B, num_kv_heads, L, head_dim]
            slot_mapping: [B * L] (torch.long)，每个 token 在展平物理池中的绝对槽位号
        """
        # ==================================================================
        # TODO 2 (v3): 实现 PagedKVCache.write_kv()（对标 vLLM reshape_and_cache）
        #
        # 提示（仅 4 行代码）：
        #   1) 将 k_new 从 [B, num_kv_heads, L, head_dim] 转为 [B * L, num_kv_heads, head_dim]：
        #      k_flat = k_new.transpose(1, 2).reshape(-1, self.num_kv_heads, self.head_dim)
        #      v_flat = v_new.transpose(1, 2).reshape(-1, self.num_kv_heads, self.head_dim)
        #   2) 将单层物理池展平为视图 [num_blocks * block_size, num_kv_heads, head_dim]：
        #      flat_k = self.k_pool[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        #      flat_v = self.v_pool[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        #   3) 按 slot_mapping 一次性写入：
        #      flat_k[slot_mapping] = k_flat
        #      flat_v[slot_mapping] = v_flat
        # ==================================================================
        k_flat = k_new.transpose(1, 2).reshape(-1, self.num_kv_heads, self.head_dim)
        v_flat = v_new.transpose(1, 2).reshape(-1, self.num_kv_heads, self.head_dim)

        flat_k = self.k_pool[layer_idx].view(-1, self.num_kv_heads, self.head_dim)
        flat_v = self.v_pool[layer_idx].view(-1, self.num_kv_heads, self.head_dim)

        flat_k[slot_mapping] = k_flat
        flat_v[slot_mapping] = v_flat

    def paged_decode_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        n_rep: int,
    ) -> torch.Tensor:
        """按页表 block_tables 从离散物理块中读取历史 KV 并计算 Batched Decode 注意力。

        Args:
            layer_idx:    层索引
            q:            [B, num_heads, 1, head_dim]
            block_tables: [B, max_num_blocks] (torch.long)，不足处用 0 填充
            context_lens: [B] (torch.long)，每条序列当前包含新 token 在内的有效总长度
            n_rep:        GQA 重复倍数 (num_heads // num_kv_heads)

        Returns:
            attn_out:     [B, num_heads, 1, head_dim]
        """
        # ==================================================================
        # TODO 3 (v3): 实现 PagedKVCache.paged_decode_attention()
        #
        # 提示（纯 PyTorch 向量化版本，v5 会用 Triton Kernel 替换掉这里的显存 gather）：
        #   1) 取出 bsz, max_num_blocks = block_tables.shape
        #      max_kv_len = max_num_blocks * self.block_size
        #   2) 用页表一次性 gather 非连续物理块：
        #      # self.k_pool[layer_idx] 形状: [num_blocks, block_size, num_kv_heads, head_dim]
        #      # 索引 [block_tables] 后形状:   [B, max_num_blocks, block_size, num_kv_heads, head_dim]
        #      k_blocks = self.k_pool[layer_idx][block_tables]
        #      v_blocks = self.v_pool[layer_idx][block_tables]
        #   3) 拼回序列维并转置成 SDPA 需要的 [B, num_kv_heads, max_kv_len, head_dim]：
        #      k = k_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        #      v = v_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        #   4) GQA 广播：k = repeat_kv(k, n_rep), v = repeat_kv(v, n_rep)
        #   5) 构造布尔掩码 attn_mask（注意这里是严格小于 `<`，因为 context_lens 是长度而非下标！）：
        #      kv_idx = torch.arange(max_kv_len, device=q.device).unsqueeze(0)  # [1, max_kv_len]
        #      attn_mask = (kv_idx < context_lens.unsqueeze(1)).view(bsz, 1, 1, max_kv_len)
        #   6) 返回 F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        # ==================================================================
        bsz, max_num_blocks = block_tables.shape
        max_kv_len = max_num_blocks * self.block_size
        k_blocks = self.k_pool[layer_idx][block_tables]
        v_blocks = self.v_pool[layer_idx][block_tables]

        k = k_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v_blocks.reshape(bsz, max_kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)

        kv_idx = torch.arange(max_kv_len, device=q.device).unsqueeze(0)  # [1, max_kv_len]
        attn_mask = (kv_idx < context_lens.unsqueeze(1)).view(bsz, 1, 1, max_kv_len)

        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)


class PagedScheduler:
    """内存感知的分页调度器（含真实的 vLLM OOM 抢占 Preemption 机制，已为你写好供研读）。"""

    def __init__(
        self,
        block_manager: BlockManager,
        max_batch_size: int,
        eos_token_id: int,
    ):
        self.bm = block_manager
        self.max_batch_size = max_batch_size
        self.eos_token_id = eos_token_id
        self.waiting: Deque[PagedSequence] = deque()
        self.running: List[PagedSequence] = []
        self.finished: List[PagedSequence] = []
        self.num_preemptions: int = 0

    def add_sequence(self, seq: PagedSequence) -> None:
        seq.arrival_time = time.perf_counter()
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: PagedSequence) -> None:
        """显存页耗尽时，抢占最近加入的序列：释放其全部物理页并退回 waiting 队列重算。"""
        self.running.remove(seq)
        self.bm.free(seq)
        # 已生成的 token 拼回 prompt_ids，下次重新 Prefill 时无缝续写！
        if seq.generated_ids:
            seq.prompt_ids = seq.prompt_ids + seq.generated_ids
            seq.max_new_tokens -= len(seq.generated_ids)
            seq.generated_ids = []
        seq.cur_pos = 0
        seq.status = SeqStatus.WAITING
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def schedule(self) -> Tuple[str, List[PagedSequence]]:
        # 1. Prefill-First：只要有等待请求、未达并发上限、且剩余物理块够装下它的 Prompt
        if (
            self.waiting
            and len(self.running) < self.max_batch_size
            and self.bm.can_allocate(len(self.waiting[0].prompt_ids))
        ):
            seq = self.waiting.popleft()
            self.bm.allocate_for_prefill(seq)
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            return ("prefill", [seq])

        # 2. Decode：为每条需要跨页的 running 序列分配新块；若块不够则抢占队尾序列腾出物理页！
        if self.running:
            scheduled: List[PagedSequence] = []
            # 使用下标推进，防止抢占修改 self.running 导致遍历异常
            i = 0
            while i < len(self.running):
                seq = self.running[i]
                while not self.bm.can_append(seq):
                    if len(self.running) > 1:
                        victim = self.running[-1]
                        self._preempt(victim)
                    else:
                        raise RuntimeError("单条序列所需 KV 物理块超过整个显存池上限！")
                self.bm.append_slot(seq)
                scheduled.append(seq)
                i += 1
            return ("decode", scheduled)

        return ("idle", [])

    def postprocess(self, mode: str, seqs: List[PagedSequence], next_token_ids: List[int]) -> None:
        now = time.perf_counter()
        for seq, token_id in zip(seqs, next_token_ids):
            seq.generated_ids.append(token_id)
            if mode == "prefill":
                if seq.first_token_time == 0.0:
                    seq.first_token_time = now
                seq.cur_pos = len(seq.prompt_ids)
            elif mode == "decode":
                seq.cur_pos += 1

            hit_eos = seq.stop_on_eos and (token_id == self.eos_token_id)
            hit_max = seq.num_generated >= seq.max_new_tokens
            if hit_eos or hit_max:
                seq.status = SeqStatus.FINISHED
                seq.finish_time = now
                self.running.remove(seq)
                self.bm.free(seq)  # 立刻归还全部物理页！
                self.finished.append(seq)


class PagedEngine:
    """整合 Model + PagedKVCache + BlockManager + PagedScheduler 的分页推理引擎。"""

    def __init__(
        self,
        model: torch.nn.Module,
        num_blocks: int = 128,
        block_size: int = 16,
        max_batch_size: int = 32,
    ):
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.block_size = block_size

        self.kv_cache = PagedKVCache(
            config=model.config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=str(self.device),
            dtype=self.dtype,
        )
        self.block_manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
        self.scheduler = PagedScheduler(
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
    ) -> PagedSequence:
        seq = PagedSequence(
            seq_id=self._next_seq_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_on_eos=stop_on_eos,
        )
        self._next_seq_id += 1
        self.scheduler.add_sequence(seq)
        return seq

    def _build_prefill_context(self, seq: PagedSequence) -> PagedContext:
        """为单条 Prefill 序列构造每个 prompt token 对应的物理槽位 slot_mapping。"""
        # ==================================================================
        # TODO 4a (v3): 实现 Prefill 的逻辑位置 -> 物理槽位映射
        #
        # 对于 pos in range(len(seq.prompt_ids)):
        #   block_id = seq.block_table[pos // self.block_size]
        #   offset   = pos % self.block_size
        #   slot     = block_id * self.block_size + offset
        # 把所有 slot 收集成 1D tensor: slot_mapping (dtype=torch.long, device=self.device)
        # 返回 PagedContext(is_prefill=True, slot_mapping=slot_mapping)
        # ==================================================================
        slots = [
            seq.block_table[pos // self.block_size] * self.block_size + (pos % self.block_size)
            for pos in range(len(seq.prompt_ids))
        ]
        slot_mapping = torch.tensor(slots, dtype=torch.long, device=self.device)
        return PagedContext(is_prefill=True, slot_mapping=slot_mapping)

    def _build_decode_context(self, seqs: List[PagedSequence]) -> PagedContext:
        """为一批正在 Decode 的变长序列构造 slot_mapping、block_tables 和 context_lens。"""
        # ==================================================================
        # TODO 4b (v3): 实现 Batched Decode 的分页元数据组装
        #
        # 你需要构造 3 个 Tensor（全都在 self.device 上，dtype=torch.long）：
        #   1) slot_mapping: shape [B]
        #      每条 seq 写入位置为 seq.cur_pos，对应的物理槽位是：
        #      seq.block_table[seq.cur_pos // self.block_size] * self.block_size + (seq.cur_pos % self.block_size)
        #   2) block_tables: shape [B, max_num_blocks]
        #      其中 max_num_blocks = max(len(s.block_table) for s in seqs)
        #      每条序列的 block_table 右侧补 0 对齐到 max_num_blocks
        #   3) context_lens: shape [B]
        #      每条序列包含本次新写入 token 在内的有效总长度 = seq.cur_pos + 1
        # 返回 PagedContext(
        #     is_prefill=False,
        #     slot_mapping=slot_mapping,
        #     block_tables=block_tables,
        #     context_lens=context_lens,
        # )
        # ==================================================================
        slots = []
        context_lens_list = []
        max_num_blocks = max(len(s.block_table) for s in seqs)
        padded_block_tables = []
        for s in seqs:
            # 1) 计算当前待写入 token 对应的物理槽位
            block_idx = s.cur_pos // self.block_size
            offset = s.cur_pos % self.block_size
            slots.append(s.block_table[block_idx] * self.block_size + offset)

            # 2) 右侧补 0 对齐 block_table
            pad_len = max_num_blocks - len(s.block_table)
            padded_block_tables.append(s.block_table + [0] * pad_len)

            # 3) 包含本次新写入 token 在内的有效总长度
            context_lens_list.append(s.cur_pos + 1)

        slot_mapping = torch.tensor(slots, dtype=torch.long, device=self.device)
        block_tables = torch.tensor(padded_block_tables, dtype=torch.long, device=self.device)
        context_lens = torch.tensor(context_lens_list, dtype=torch.long, device=self.device)

        return PagedContext(
            is_prefill=False,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lens=context_lens,
        )

    @torch.inference_mode()
    def step(self) -> Tuple[str, int]:
        """推进分页推理引擎一拍（Prefill 或 Batched Paged Decode）。"""
        # ==================================================================
        # TODO 4c (v3): 实现 PagedEngine.step()
        #
        # 提示（和 v2 的 step 非常像，只是把 slot_ids 换成 paged_ctx！）：
        #   1) mode, seqs = self.scheduler.schedule()
        #      若 mode == "idle": 返回 ("idle", 0)
        #   2) 若 mode == "prefill":
        #      - seq = seqs[0]
        #      - paged_ctx = self._build_prefill_context(seq)
        #      - input_ids = torch.tensor([seq.prompt_ids], dtype=torch.long, device=self.device)
        #      - position_ids = torch.arange(len(seq.prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
        #      - logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)
        #      - 采样得到 next_token_ids（长度为 1 的 list[int]）
        #   3) 若 mode == "decode":
        #      - paged_ctx = self._build_decode_context(seqs)
        #      - input_ids    = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.long, device=self.device)
        #      - position_ids = torch.tensor([[s.cur_pos]       for s in seqs], dtype=torch.long, device=self.device)
        #      - logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)
        #      - 小优化（对比 v2 Review 提到的点！）：
        #        如果全部序列 temperature <= 0.0，可以用一行 logits[:, -1, :].argmax(dim=-1).tolist()
        #        只做 1 次 GPU->CPU 同步！否则逐条调用 NaiveGenerator.sample_next_token。
        #   4) self.scheduler.postprocess(mode, seqs, next_token_ids)
        #   5) 返回 (mode, len(seqs))
        # ==================================================================
        mode, seqs = self.scheduler.schedule()
        if mode == "idle":
            return ("idle", 0)

        if mode == "prefill":
            seq = seqs[0]
            paged_ctx = self._build_prefill_context(seq)
            input_ids = torch.tensor([seq.prompt_ids], dtype=torch.long, device=self.device)
            position_ids = torch.arange(len(seq.prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
            logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)

            if seq.temperature <= 0.0:
                next_token_ids = [int(logits[0, -1, :].argmax(dim=-1).item())]
            else:
                next_token_ids = [int(NaiveGenerator.sample_next_token(logits[:, -1, :], temperature=seq.temperature).item())]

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

    def run_all(self) -> Dict[int, PagedSequence]:
        # 记录最初的 prompt 长度，方便抢占重算后仍然完整还原最终生成结果
        orig_prompt_lens = {s.seq_id: len(s.prompt_ids) for s in self.scheduler.waiting}
        while self.scheduler.has_unfinished():
            self.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        res = {}
        for s in self.scheduler.finished:
            # 若中途被抢占过，prompt_ids 拼接过前段 generated_ids，这里统一还原成完整 generated_ids
            full_ids = s.prompt_ids + s.generated_ids
            orig_len = orig_prompt_lens.get(s.seq_id, len(s.prompt_ids))
            s.prompt_ids = full_ids[:orig_len]
            s.generated_ids = full_ids[orig_len:]
            res[s.seq_id] = s
        return res
