"""v2: Continuous Batching（动态批处理调度器 + 变长多并发 KV Cache，动手练手版）。

本关核心目标：
- 把多个长短不一的并发请求打包在同一次 GPU forward 里并行 Decode，彻底吃满 V100 算力；
- 任何一条请求吐出 EOS 或达到 max_new_tokens 后，立刻释放它的 KV Slot，
  下一拍就把排队中的新请求插进来做 Prefill，绝不等整批里最慢的那条！

本关共有 4 个核心 TODO（全都在本文件中，约 50 行代码）：
- TODO 1: BatchedKVCache.update_decode()     — 按 slot_ids & 各自 positions 写入并构造变长 attn_mask
- TODO 2: Scheduler.schedule()               — Prefill 优先的迭代级动态调度策略
- TODO 3: Scheduler.postprocess()            — 更新每条序列状态，完成时立刻回收 slot_id
- TODO 4: ContinuousBatchEngine.step()       — 执行一拍 Prefill 或 Batched Decode

完成后运行验收：
    python tests/test_v2_correctness.py
再跑 16 并发混合长度压测对比（顺序 v1 vs 静态 Batching vs Continuous Batching）：
    python scripts/run_v2.py
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Deque, Dict, List, Optional, Tuple

import torch

from .config import ModelConfig
from .v0_naive import NaiveGenerator


class SeqStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    """一条推理请求的完整生命周期状态。"""

    seq_id: int
    prompt_ids: List[int]
    max_new_tokens: int = 128
    temperature: float = 0.0
    stop_on_eos: bool = True

    status: SeqStatus = SeqStatus.WAITING
    slot_id: Optional[int] = None
    generated_ids: List[int] = field(default_factory=list)
    cur_pos: int = 0  # 下一步 Decode 要写入/计算的绝对位置（Prefill 完后等于 len(prompt_ids)）

    # 性能打点时间戳（秒）
    arrival_time: float = 0.0
    first_token_time: float = 0.0
    finish_time: float = 0.0

    @property
    def last_token_id(self) -> int:
        return self.generated_ids[-1]

    @property
    def num_generated(self) -> int:
        return len(self.generated_ids)


class BatchedKVCache:
    """支持多并发 Slot 复用与变长 Decode 的静态槽位 KV Cache。

    张量布局：
        k_cache: [num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim]
        v_cache: [num_layers, max_batch_size, num_kv_heads, max_seq_len, head_dim]

    每条正在运行的 Sequence 独占一个 slot_id ∈ [0, max_batch_size)。
    请求完成后 slot_id 立刻归还给 Scheduler，下一个请求复用该槽位。
    """

    is_batched = True

    def __init__(
        self,
        config: ModelConfig,
        max_batch_size: int = 8,
        max_seq_len: int = 1024,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.num_layers = config.num_hidden_layers
        self.max_batch_size = max_batch_size
        self.num_kv_heads = config.num_key_value_heads
        self.max_seq_len = max_seq_len
        self.head_dim = config.head_dim

        shape = (
            self.num_layers,
            max_batch_size,
            self.num_kv_heads,
            max_seq_len,
            self.head_dim,
        )
        self.k_cache = torch.zeros(shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(shape, device=device, dtype=dtype)

    def update_prefill(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """单条请求的 Prefill 写入（已为你写好，供参考）。

        Args:
            k_new, v_new: [1, num_kv_heads, L_prompt, head_dim]
            slot_ids:     [1]（目标槽位号）
        """
        assert k_new.shape[0] == 1 and slot_ids.shape[0] == 1
        seq_len = k_new.shape[2]
        assert seq_len <= self.max_seq_len, f"Prompt len {seq_len} > max_seq_len {self.max_seq_len}"
        slot = int(slot_ids[0].item())
        self.k_cache[layer_idx, slot, :, :seq_len, :] = k_new[0]
        self.v_cache[layer_idx, slot, :, :seq_len, :] = v_new[0]
        return k_new, v_new

    def update_decode(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """多条变长序列的并行 Decode 写入与读取。

        Args:
            layer_idx: 层号
            k_new:     [B, num_kv_heads, 1, head_dim]
            v_new:     [B, num_kv_heads, 1, head_dim]
            slot_ids:  [B] (torch.long)，每条序列对应的 KV 槽位号
            positions: [B] (torch.long)，每条序列本次新 token 的绝对位置（互不相同！）

        Returns:
            k_full:    [B, num_kv_heads, max_kv_len, head_dim]
            v_full:    [B, num_kv_heads, max_kv_len, head_dim]
            attn_mask: [B, 1, 1, max_kv_len] (torch.bool)，True 表示可见，False 表示遮挡
        """
        # ==================================================================
        # TODO 1 (v2): 实现变长多并发的 BatchedKVCache.update_decode()
        #
        # 核心痛点：同一 Batch 里，Seq 0 可能长度 20，Seq 1 可能长度 150！
        #   1) 取出 max_kv_len = int(positions.max().item()) + 1，检查 <= self.max_seq_len
        #   2) 向量化写入每条序列各自槽位的各自位置（一行搞定，注意 PyTorch 高级索引顺序）：
        #      提示：self.k_cache[layer_idx, slot_ids, :, positions, :] 的形状是 [B, num_kv_heads, head_dim]
        #      刚好和 k_new.squeeze(2) 一致！（v_cache 同理）
        #   3) 取出这 B 条序列对应的历史缓存切片 [B, num_kv_heads, max_kv_len, head_dim]：
        #      k_full = self.k_cache[layer_idx, slot_ids, :, :max_kv_len, :]
        #      v_full = self.v_cache[layer_idx, slot_ids, :, :max_kv_len, :]
        #   4) 构造变长布尔注意力掩码 attn_mask，形状 [B, 1, 1, max_kv_len]：
        #      对于第 i 条序列，只有列索引 <= positions[i] 的位置是有效 KV（True），
        #      超过 positions[i] 的历史残留/空槽位必须为 False！
        #      提示：
        #        kv_idx = torch.arange(max_kv_len, device=positions.device).unsqueeze(0)  # [1, max_kv_len]
        #        attn_mask = (kv_idx <= positions.unsqueeze(1)).view(-1, 1, 1, max_kv_len)
        #   5) 返回 (k_full, v_full, attn_mask)
        # ==================================================================
        max_kv_len = int(positions.max().item()) + 1
        assert max_kv_len <= self.max_seq_len,  f"Prompt len {max_kv_len} > max_seq_len {self.max_seq_len}"
        # 2. 向量化写入：利用 PyTorch 高级索引一次性写入 B 条序列
        # slot_ids: [B], positions: [B] -> 广播后定位到 [B, num_kv_heads, head_dim]
        # k_new.squeeze(2) 将 [B, H, 1, D] 变为 [B, H, D]
        self.k_cache[layer_idx, slot_ids, :, positions, :] = k_new.squeeze(2)
        self.v_cache[layer_idx, slot_ids, :, positions, :] = v_new.squeeze(2)
        
        # 3. 取出当前 Batch 对应的历史缓存切片
        # 形状: [B, num_kv_heads, max_kv_len, head_dim]
        k_full = self.k_cache[layer_idx, slot_ids, :, :max_kv_len, :]
        v_full = self.v_cache[layer_idx, slot_ids, :, :max_kv_len, :]

        # 4. 构造变长布尔注意力掩码 (Variable-length Attention Mask)
        # kv_idx: [1, max_kv_len] -> [[0, 1, 2, ..., max_kv_len-1]]
        kv_idx = torch.arange(max_kv_len, device=positions.device).unsqueeze(0)
        
        # positions.unsqueeze(1): [B, 1]
        # 广播比较: [1, max_kv_len] <= [B, 1] -> [B, max_kv_len]
        # 最终 view 为 [B, 1, 1, max_kv_len] 以适配 Attention 计算
        attn_mask = (kv_idx <= positions.unsqueeze(1)).view(-1, 1, 1, max_kv_len)

        return k_full, v_full, attn_mask


class Scheduler:
    """Continuous Batching 迭代级调度器（Prefill-First 策略）。"""

    def __init__(self, max_batch_size: int, eos_token_id: int):
        self.max_batch_size = max_batch_size
        self.eos_token_id = eos_token_id
        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self.finished: List[Sequence] = []
        # 空闲 KV Cache 槽位栈 [0, 1, ..., max_batch_size - 1]
        self.free_slots: List[int] = list(reversed(range(max_batch_size)))

    def add_sequence(self, seq: Sequence) -> None:
        seq.arrival_time = time.perf_counter()
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Tuple[str, List[Sequence]]:
        """决定下一拍 GPU 要干什么：("prefill", [seq]) / ("decode", [...]) / ("idle", [])。"""
        # ==================================================================
        # TODO 2 (v2): 实现 Prefill-First 的 Continuous Batching 调度逻辑
        #
        # 规则：
        #   1) 只要 self.waiting 非空 且 self.free_slots 非空（有空闲 KV 槽位）：
        #      - seq = self.waiting.popleft()
        #      - seq.slot_id = self.free_slots.pop()
        #      - seq.status = SeqStatus.RUNNING
        #      - self.running.append(seq)
        #      - 返回 ("prefill", [seq])
        #   2) 否则，如果 self.running 非空：
        #      - 把当前所有 running 序列打包在一起做一次并行 Decode：
        #      - 返回 ("decode", list(self.running))
        #   3) 否则返回 ("idle", [])
        # ==================================================================
        # 规则 1: 优先处理 Prefill（只要有等待的请求且有空闲显存槽位）
        if self.waiting and self.free_slots:
            # 从等待队列头部取出一个请求 (FIFO)
            seq = self.waiting.popleft()
            # 为其分配一个物理 KV Cache 槽位
            seq.slot_id = self.free_slots.pop()
            # 更新状态并加入运行队列
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            # 返回 Prefill 指令，每次 Prefill 通常只处理一个或少量新请求
            # 这里按照要求返回单个请求的列表
            return ("prefill", [seq])
        # 规则 2: 如果没有新请求需要 Prefill，则执行 Decode
        elif self.running:
            # 将所有正在运行的序列打包，进行一次并行的 Decode 迭代
            return ("decode", list(self.running))
        else:
            return ("idle", [])

    def postprocess(self, mode: str, seqs: List[Sequence], next_token_ids: List[int]) -> None:
        """根据本拍新生成的 token 更新每条序列状态，完成时立刻回收 slot_id。"""
        """
        更新序列状态并即时回收 KV Cache 槽位
        :param mode: 当前执行的模式 ("prefill" 或 "decode")
        :param seqs: 当前批次参与计算的序列列表
        :param next_token_ids: 模型本次前向计算并采样出的新 Token ID 列表
        """
        # ==================================================================
        # TODO 3 (v2): 实现状态更新与 KV Slot 即时回收
        #
        # 记录当前时间 now = time.perf_counter()，遍历 zip(seqs, next_token_ids)：
        #   1) seq.generated_ids.append(token_id)
        #   2) 更新位置与首字时间：
        #      - 若 mode == "prefill":
        #          seq.first_token_time = now
        #          seq.cur_pos = len(seq.prompt_ids)   # 下一步 Decode 写入 prompt_len 位置
        #      - 若 mode == "decode":
        #          seq.cur_pos += 1
        #   3) 判断是否结束：
        #      hit_eos = seq.stop_on_eos and (token_id == self.eos_token_id)
        #      hit_max = seq.num_generated >= seq.max_new_tokens
        #      如果 hit_eos or hit_max：
        #        - seq.status = SeqStatus.FINISHED
        #        - seq.finish_time = now
        #        - self.running.remove(seq)
        #        - self.free_slots.append(seq.slot_id)  # 立刻归还槽位！
        #        - seq.slot_id = None
        #        - self.finished.append(seq)
        # ==================================================================
        # 记录当前高精度时间，用于计算 TTFT (Time To First Token) 和整体延迟
        now = time.perf_counter()
        # 遍历当前批次的序列及其对应生成的新 Token
        for seq, token_id in zip(seqs, next_token_ids):
            # 1. 将新生成的 Token 追加到序列的历史记录中
            seq.generated_ids.append(token_id)
            
            # 2. 根据执行模式更新位置指针与首字时间
            if mode == "prefill":
                # Prefill 阶段结束，记录首字生成时间
                seq.first_token_time = now
                # 下一步 Decode 应该写入的位置是 prompt 的长度
                seq.cur_pos = len(seq.prompt_ids)
            elif mode == "decode": # Decode 阶段，位置指针向后移动一位
                seq.cur_pos += 1
            # 3. 判断序列是否满足终止条件
            # 条件 A: 触发了 EOS (End Of Sequence) 终止符
            hit_eos = seq.stop_on_eos and (token_id == self.eos_token_id)
            # 条件 B: 达到了用户设定的最大生成长度
            hit_max = seq.num_generated >= seq.max_new_tokens
            
            # 如果满足任一终止条件，执行状态流转与资源回收
            if hit_eos or hit_max:
                seq.status = SeqStatus.FINISHED
                seq.finish_time = now
                # 核心操作：从运行队列中移除，并立刻归还 KV Cache 物理槽位！
                self.running.remove(seq)
                self.free_slots.append(seq.slot_id)
                
                # 安全起见，将序列的槽位 ID 置空，防止悬空指针（Dangling Pointer）误写
                seq.slot_id = None
                
                # 将完成的序列移入最终结果队列，等待外层逻辑提取并返回给客户端
                self.finished.append(seq)


class ContinuousBatchEngine:
    """整合 Model + BatchedKVCache + Scheduler 的连续批处理推理引擎。"""

    def __init__(
        self,
        model: torch.nn.Module,
        max_batch_size: int = 8,
        max_seq_len: int = 1024,
    ):
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.eos_token_id = model.config.eos_token_id

        self.kv_cache = BatchedKVCache(
            config=model.config,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            device=str(self.device),
            dtype=self.dtype,
        )
        self.scheduler = Scheduler(
            max_batch_size=max_batch_size,
            eos_token_id=self.eos_token_id,
        )
        self._next_seq_id = 0

    def add_request(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        stop_on_eos: bool = True,
    ) -> Sequence:
        seq = Sequence(
            seq_id=self._next_seq_id,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            stop_on_eos=stop_on_eos,
        )
        self._next_seq_id += 1
        self.scheduler.add_sequence(seq)
        return seq

    @torch.inference_mode()
    def step(self) -> Tuple[str, int]:
        """推进引擎一个迭代步（Prefill 1 条新请求 或 Batched Decode 全部运行中请求）。

        Returns:
            (mode, num_tokens_generated_in_this_step)
        """
        # ==================================================================
        # TODO 4 (v2): 实现引擎单步执行 ContinuousBatchEngine.step()
        #
        # 1) 调用 mode, seqs = self.scheduler.schedule()
        #    如果 mode == "idle": 返回 ("idle", 0)
        #
        # 2) 如果 mode == "prefill":
        #    - seq = seqs[0]
        #    - input_ids    = torch.tensor([seq.prompt_ids], dtype=torch.long, device=self.device)
        #    - position_ids = torch.arange(len(seq.prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
        #    - slot_ids     = torch.tensor([seq.slot_id], dtype=torch.long, device=self.device)
        #    - logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, slot_ids=slot_ids)
        #    - next_tok = NaiveGenerator.sample_next_token(logits[:, -1, :], temperature=seq.temperature)
        #    - next_token_ids = [int(next_tok.item())]
        #
        # 3) 如果 mode == "decode":
        #    - 把 len(seqs) 条序列打包成 3 个张量（shape 都是 [B, 1] 或 [B]）：
        #      input_ids    = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.long, device=self.device)
        #      position_ids = torch.tensor([[s.cur_pos]       for s in seqs], dtype=torch.long, device=self.device)
        #      slot_ids     = torch.tensor([s.slot_id         for s in seqs], dtype=torch.long, device=self.device)
        #    - 一次前向同时算完所有 B 条序列：
        #      logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, slot_ids=slot_ids)
        #    - 对 logits[:, -1, :] 采样（若全为贪心可直接一次性 argmax，也可按每条 seq.temperature 采样）：
        #      提示：
        #        next_token_ids = [
        #            int(NaiveGenerator.sample_next_token(logits[i:i+1, -1, :], temperature=s.temperature).item())
        #            for i, s in enumerate(seqs)
        #        ]
        #
        # 4) 调用 self.scheduler.postprocess(mode, seqs, next_token_ids)
        # 5) 返回 (mode, len(seqs))
        # ==================================================================
        
        # 1. 调度阶段：决定当前 Step 是 Prefill、Decode 还是 Idle
        mode, seqs = self.scheduler.schedule()
        
        if mode == "idle":
            return ("idle", 0)
        
        next_token_ids: List[int] = []
        
        # 2. Prefill 阶段：处理新到达的 Prompt
        if mode == "prefill":
            seq = seqs[0]  # Prefill 通常每次处理一个或少量请求
            
            # 构造输入张量，注意增加 Batch 维度 [1, prompt_len]
            input_ids = torch.tensor([seq.prompt_ids], dtype=torch.long, device=self.device)
            position_ids = torch.arange(len(seq.prompt_ids), dtype=torch.long, device=self.device).unsqueeze(0)
            slot_ids = torch.tensor([seq.slot_id], dtype=torch.long, device=self.device)
            
            # 前向计算：计算 Prompt 的 KV 并写入 Cache，输出最后一个位置的 Logits
            logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, slot_ids=slot_ids)
            
            # 采样：只取最后一个时间步的 Logits [1, vocab_size]
            next_tok = NaiveGenerator.sample_next_token(logits[:, -1, :], temperature=seq.temperature)
            next_token_ids = [int(next_tok.item())]
            
        # 3. Decode 阶段：并行处理所有正在运行的序列
        elif mode == "decode":
            B = len(seqs)
            
            # 构造 Batch 输入张量
            # input_ids: [B, 1]，每条序列输入上一步生成的最后一个 Token
            input_ids = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.long, device=self.device)
            # position_ids: [B, 1]，每条序列当前的位置指针
            position_ids = torch.tensor([[s.cur_pos] for s in seqs], dtype=torch.long, device=self.device)
            # slot_ids: [B]，每条序列对应的物理 KV Cache 槽位
            slot_ids = torch.tensor([s.slot_id for s in seqs], dtype=torch.long, device=self.device)
            
            # 前向计算：一次前向同时算完 B 条序列的下一个 Token 的 Logits
            logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, slot_ids=slot_ids)
            
            # 采样：由于不同序列可能有不同的 temperature，这里采用列表推导式逐个采样
            # logits[i:i+1, -1, :] 提取第 i 条序列最后一个位置的 Logits [1, vocab_size]
            next_token_ids = [
                int(NaiveGenerator.sample_next_token(logits[i:i+1, -1, :], temperature=s.temperature).item())
                for i, s in enumerate(seqs)
            ]
        
        # 4. 状态更新与资源回收：追加 Token、更新位置、判断结束并释放 Slot
        self.scheduler.postprocess(mode, seqs, next_token_ids)
        
        # 5. 返回当前执行的模式和处理的序列数，用于外层监控或日志
        return (mode, len(seqs))

    def run_all(self) -> Dict[int, Sequence]:
        """持续推进直到队列清空，返回 {seq_id: Sequence}。"""
        while self.scheduler.has_unfinished():
            self.step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {s.seq_id: s for s in self.scheduler.finished}
