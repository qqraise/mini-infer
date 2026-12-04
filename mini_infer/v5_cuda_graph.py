"""v5 (Part 2): CUDA Graph 捕获与重放引擎（彻底消灭 ~33ms Python 发射开销！动手练手版）。

为什么 CUDA Graph 能带来立竿见影的 3x~5x 单步延迟跳水？
- 在 Eager 模式下，28 层 Qwen3 每 Decode 1 步都要由 Python 循环发射 400+ 个 CUDA Kernel，
  CPU 发射比 V100 实际计算慢得多（你在 v0~v4 看到的 ~33ms 里，超过 75% 都是 Python 调度气泡！）。
- CUDA Graph 在启动时针对常见 batch_size（如 1, 2, 4, 8, 16）把整整 28 层算子录制成一张静态图；
  推理时只需把新输入 copy_() 进固定显存缓冲区，调用 graph.replay() —— 1 次 C++ 调用把 400 个 Kernel
  零缝隙连续灌进 GPU！

工业级避坑设计（已为你内置在框架中）：
- 当实际 batch_size=3 向上对齐到已录制的 graph_bs=4 时，多出的第 4 行是“padding 哑请求”；
- 为了防止哑请求把数据写坏 Block 0，引擎专门保留最后 1 个物理块 (num_blocks - 1) 作为“哑写入垃圾桶”
  (dummy_slot)，并给哑请求设置 context_len = 1（防止全 False mask 产生 NaN）！

本文件包含 2 个核心 TODO：
- TODO 3: CUDAGraphRunner.capture() & replay() — 静态缓冲分配、侧流 Warmup、图录制与补齐重放
- TODO 4: FastPagedEngine.step()               — 在 Decode 阶段优先走 CUDA Graph 重放，并集成 Triton 算子

完成后运行验收、Profiling 火焰对比与终极速度榜：
    python tests/test_v5_correctness.py
    python scripts/profile_v5.py
    python scripts/run_v5.py
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .v0_naive import NaiveGenerator
from .v3_paged_attention import PagedContext
from .v4_prefix_caching import (
    PrefixBlockManager,
    PrefixCacheEngine,
    PrefixPagedKVCache,
    PrefixScheduler,
    PrefixSequence,
)
from .v5_triton_ops import patch_model_with_triton_rmsnorm, triton_store_kvcache


class TritonPrefixPagedKVCache(PrefixPagedKVCache):
    """使用手写 Triton store_kvcache_kernel 替换 PyTorch scatter 写入的分页显存池。"""

    def __init__(self, *args, use_triton_store: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_triton_store = use_triton_store

    def write_kv(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.use_triton_store and k_new.is_cuda:
            triton_store_kvcache(
                k_new, v_new, self.k_pool[layer_idx], self.v_pool[layer_idx], slot_mapping
            )
        else:
            super().write_kv(layer_idx, k_new, v_new, slot_mapping)


@dataclass
class _CapturedGraph:
    bs: int
    graph: torch.cuda.CUDAGraph
    input_ids: torch.Tensor     # [bs, 1]
    position_ids: torch.Tensor  # [bs, 1]
    slot_mapping: torch.Tensor  # [bs]
    block_tables: torch.Tensor  # [bs, max_num_blocks]
    context_lens: torch.Tensor  # [bs]
    logits: torch.Tensor        # [bs, 1, vocab_size]


class CUDAGraphRunner:
    """为一组离散 batch_size（如 [1, 2, 4, 8, 16]）预录制 Decode 阶段 CUDA Graph。"""

    def __init__(
        self,
        model: torch.nn.Module,
        kv_cache: PrefixPagedKVCache,
        max_num_blocks: int,
        dummy_slot: int,
        capture_batch_sizes: Tuple[int, ...] = (1, 2, 4, 8, 16),
    ):
        self.model = model
        self.kv_cache = kv_cache
        self.max_num_blocks = max_num_blocks
        self.dummy_slot = dummy_slot
        self.capture_batch_sizes = tuple(sorted(capture_batch_sizes))
        self.max_capture_bs = self.capture_batch_sizes[-1]
        self.device = next(model.parameters()).device
        self.graphs: Dict[int, _CapturedGraph] = {}

    @torch.inference_mode()
    def capture(self) -> None:
        """对 capture_batch_sizes 中的每个 batch_size 录制一张静态 Decode CUDA Graph。"""
        # ==================================================================
        # TODO 3a (v5): 实现 CUDAGraphRunner.capture()
        #
        # 核心铁律：
        #   - CUDA Graph 录制期间不能有动态内存池初始化，必须先在侧流（side stream）Warmup 2~3 次！
        #   - 录制时传入的所有张量地址固定，后续 replay() 必须把新数据 .copy_() 进这些静态缓冲！
        #   - 录制时的 dummy_slot 指向预留垃圾块，确保 warmup 和录制绝不污染真实数据块！
        #
        # 对每个 bs in self.capture_batch_sizes：
        #   1) 分配 5 个静态 GPU 输入缓冲区（dtype=torch.long, device=self.device）：
        #      static_input_ids    = torch.zeros((bs, 1), dtype=torch.long, device=self.device)
        #      static_position_ids = torch.zeros((bs, 1), dtype=torch.long, device=self.device)
        #      static_slot_mapping = torch.full((bs,), self.dummy_slot, dtype=torch.long, device=self.device)
        #      static_block_tables = torch.zeros((bs, self.max_num_blocks), dtype=torch.long, device=self.device)
        #      static_context_lens = torch.ones((bs,), dtype=torch.long, device=self.device)
        #      static_ctx = PagedContext(
        #          is_prefill=False,
        #          slot_mapping=static_slot_mapping,
        #          block_tables=static_block_tables,
        #          context_lens=static_context_lens,
        #      )
        #   2) 侧流 Warmup（必须！让 cuBLAS / Triton / PyTorch Allocator 就绪）：
        #      s = torch.cuda.Stream(device=self.device)
        #      s.wait_stream(torch.cuda.current_stream(self.device))
        #      with torch.cuda.stream(s):
        #          for _ in range(3):
        #              _ = self.model(
        #                  static_input_ids,
        #                  position_ids=static_position_ids,
        #                  kv_cache=self.kv_cache,
        #                  paged_ctx=static_ctx,
        #              )
        #      torch.cuda.current_stream(self.device).wait_stream(s)
        #      torch.cuda.synchronize(self.device)
        #   3) 正式录制 CUDA Graph：
        #      graph = torch.cuda.CUDAGraph()
        #      with torch.cuda.graph(graph):
        #          static_logits = self.model(
        #              static_input_ids,
        #              position_ids=static_position_ids,
        #              kv_cache=self.kv_cache,
        #              paged_ctx=static_ctx,
        #          )
        #   4) 存入 self.graphs[bs] = _CapturedGraph(
        #          bs=bs, graph=graph,
        #          input_ids=static_input_ids, position_ids=static_position_ids,
        #          slot_mapping=static_slot_mapping, block_tables=static_block_tables,
        #          context_lens=static_context_lens, logits=static_logits,
        #      )
        # ==================================================================
        for bs in self.capture_batch_sizes:
            # 1) 分配 5 个静态 GPU 输入缓冲区
            static_input_ids = torch.zeros((bs, 1), dtype=torch.long, device=self.device)
            static_position_ids = torch.zeros((bs, 1), dtype=torch.long, device=self.device)
            static_slot_mapping = torch.full((bs,), self.dummy_slot, dtype=torch.long, device=self.device)
            static_block_tables = torch.zeros((bs, self.max_num_blocks), dtype=torch.long, device=self.device)
            static_context_lens = torch.ones((bs,), dtype=torch.long, device=self.device)
            static_ctx = PagedContext(
                is_prefill=False,
                slot_mapping=static_slot_mapping,
                block_tables=static_block_tables,
                context_lens=static_context_lens,
            )

            # 2) 侧流 Warmup（让 cuBLAS / Triton / PyTorch Allocator 就绪）
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = self.model(
                        static_input_ids,
                        position_ids=static_position_ids,
                        kv_cache=self.kv_cache,
                        paged_ctx=static_ctx,
                    )
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)

            # 3) 正式录制 CUDA Graph
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_logits = self.model(
                    static_input_ids,
                    position_ids=static_position_ids,
                    kv_cache=self.kv_cache,
                    paged_ctx=static_ctx,
                )

            # 4) 保存静态缓冲句柄与计算图
            self.graphs[bs] = _CapturedGraph(
                bs=bs,
                graph=graph,
                input_ids=static_input_ids,
                position_ids=static_position_ids,
                slot_mapping=static_slot_mapping,
                block_tables=static_block_tables,
                context_lens=static_context_lens,
                logits=static_logits,
            )

    @torch.inference_mode()
    def replay(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        paged_ctx: PagedContext,
    ) -> torch.Tensor:
        """把当前步的真实张量拷贝进静态缓冲区，重放 CUDA Graph，并切回前 actual_bs 行 logits。"""
        # ==================================================================
        # TODO 3b (v5): 实现 CUDAGraphRunner.replay()
        #
        # 步骤：
        #   1) actual_bs = input_ids.shape[0]
        #      找到 >= actual_bs 的最小已录制 graph_bs：
        #      graph_bs = next(bs for bs in self.capture_batch_sizes if bs >= actual_bs)
        #      entry = self.graphs[graph_bs]
        #   2) 把真实数据 copy_() 进前 actual_bs 行：
        #      entry.input_ids[:actual_bs].copy_(input_ids)
        #      entry.position_ids[:actual_bs].copy_(position_ids)
        #      entry.slot_mapping[:actual_bs].copy_(paged_ctx.slot_mapping)
        #      entry.context_lens[:actual_bs].copy_(paged_ctx.context_lens)
        #      cur_num_blocks = paged_ctx.block_tables.shape[1]
        #      assert cur_num_blocks <= self.max_num_blocks, f"序列页数 {cur_num_blocks} 超过图上限 {self.max_num_blocks}"
        #      entry.block_tables[:actual_bs, :cur_num_blocks].copy_(paged_ctx.block_tables)
        #      if cur_num_blocks < self.max_num_blocks:
        #          entry.block_tables[:actual_bs, cur_num_blocks:].zero_()
        #   3) 如果 actual_bs < graph_bs，给多余的哑行 [actual_bs:] 填安全值（绝不能写坏 Block 0！）：
        #      entry.input_ids[actual_bs:].zero_()
        #      entry.position_ids[actual_bs:].zero_()
        #      entry.slot_mapping[actual_bs:].fill_(self.dummy_slot)
        #      entry.block_tables[actual_bs:].zero_()
        #      entry.context_lens[actual_bs:].fill_(1)
        #   4) 重放整张 28 层计算图！
        #      entry.graph.replay()
        #   5) 返回有效切片：entry.logits[:actual_bs]
        # ==================================================================
        actual_bs = input_ids.shape[0]
        graph_bs = next(bs for bs in self.capture_batch_sizes if bs >= actual_bs)
        entry = self.graphs[graph_bs]

        # 1) 把真实数据 copy_() 进前 actual_bs 行
        entry.input_ids[:actual_bs].copy_(input_ids)
        entry.position_ids[:actual_bs].copy_(position_ids)
        entry.slot_mapping[:actual_bs].copy_(paged_ctx.slot_mapping)
        entry.context_lens[:actual_bs].copy_(paged_ctx.context_lens)

        cur_num_blocks = paged_ctx.block_tables.shape[1]
        assert cur_num_blocks <= self.max_num_blocks, (
            f"序列页数 {cur_num_blocks} 超过图上限 {self.max_num_blocks}"
        )
        entry.block_tables[:actual_bs, :cur_num_blocks].copy_(paged_ctx.block_tables)
        if cur_num_blocks < self.max_num_blocks:
            entry.block_tables[:actual_bs, cur_num_blocks:].zero_()

        # 2) 如果 actual_bs < graph_bs，给多余的哑行 [actual_bs:] 填安全值（绝不能写坏 Block 0）
        if actual_bs < graph_bs:
            entry.input_ids[actual_bs:].zero_()
            entry.position_ids[actual_bs:].zero_()
            entry.slot_mapping[actual_bs:].fill_(self.dummy_slot)
            entry.block_tables[actual_bs:].zero_()
            entry.context_lens[actual_bs:].fill_(1)

        # 3) 重放整张计算图并返回有效切片
        entry.graph.replay()
        return entry.logits[:actual_bs]


class FastPagedEngine(PrefixCacheEngine):
    """集大成终极引擎：PagedAttention + Prefix Caching + Triton 融合算子 + CUDA Graph！"""

    def __init__(
        self,
        model: torch.nn.Module,
        num_blocks: int = 256,
        block_size: int = 16,
        max_batch_size: int = 16,
        max_graph_seq_len: int = 512,
        use_triton: bool = True,
        use_cuda_graph: bool = True,
        capture_batch_sizes: Tuple[int, ...] = (1, 2, 4, 8, 16),
    ):
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.block_size = block_size
        self.use_triton = use_triton
        self.use_cuda_graph = use_cuda_graph

        # 若启用 Triton，将模型中全部 113 个 RMSNorm 替换为手写融合 Kernel
        self.num_triton_norms = patch_model_with_triton_rmsnorm(model) if use_triton else 0

        # 为 CUDA Graph 预留最后 1 个物理块 (num_blocks - 1) 作为哑行垃圾桶，防止污染真实块！
        usable_blocks = num_blocks - 1 if use_cuda_graph else num_blocks
        self.dummy_slot = (num_blocks - 1) * block_size

        self.kv_cache = TritonPrefixPagedKVCache(
            config=model.config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=str(self.device),
            dtype=self.dtype,
            use_triton_store=use_triton,
        )
        self.block_manager = PrefixBlockManager(num_blocks=usable_blocks, block_size=block_size)
        self.scheduler = PrefixScheduler(
            block_manager=self.block_manager,
            max_batch_size=max_batch_size,
            eos_token_id=model.config.eos_token_id,
        )
        self._next_seq_id = 0

        self.graph_runner: Optional[CUDAGraphRunner] = None
        if use_cuda_graph and self.device.type == "cuda":
            max_num_blocks = (max_graph_seq_len + block_size - 1) // block_size
            valid_bs = tuple(bs for bs in capture_batch_sizes if bs <= max_batch_size)
            self.graph_runner = CUDAGraphRunner(
                model=model,
                kv_cache=self.kv_cache,
                max_num_blocks=max_num_blocks,
                dummy_slot=self.dummy_slot,
                capture_batch_sizes=valid_bs,
            )
            self.graph_runner.capture()

    @torch.inference_mode()
    def step(self) -> Tuple[str, int]:
        """推进一拍：Prefill 复用 v4 后缀加速，Decode 命中条件时直接走 CUDA Graph 极速重放！"""
        # ==================================================================
        # TODO 4 (v5): 实现 FastPagedEngine.step()
        #
        # 提示：
        #   1) mode, seqs = self.scheduler.schedule()
        #      if mode == "idle": return ("idle", 0)
        #   2) if mode == "prefill":
        #      - 与 v4 完全一致：跳过 seq.num_cached_tokens 前缀，只算未命中后缀！
        #   3) elif mode == "decode":
        #      - paged_ctx = self._build_decode_context(seqs)
        #      - input_ids    = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.long, device=self.device)
        #      - position_ids = torch.tensor([[s.cur_pos]       for s in seqs], dtype=torch.long, device=self.device)
        #      - 核心切换：
        #        can_use_graph = (
        #            self.graph_runner is not None
        #            and len(seqs) <= self.graph_runner.max_capture_bs
        #            and paged_ctx.block_tables.shape[1] <= self.graph_runner.max_num_blocks
        #        )
        #        if can_use_graph:
        #            logits = self.graph_runner.replay(input_ids, position_ids, paged_ctx)
        #        else:
        #            logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)
        #      - 批量贪心采样：logits[:, -1, :].argmax(dim=-1).tolist()（非贪心逐条采样）
        #   4) self.scheduler.postprocess(mode, seqs, next_token_ids)
        #   5) return (mode, len(seqs))
        # ==================================================================
        mode, seqs = self.scheduler.schedule()
        if mode == "idle":
            return ("idle", 0)

        if mode == "prefill":
            seq = seqs[0]
            paged_ctx = self._build_prefill_context(seq)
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

            can_use_graph = (
                self.graph_runner is not None
                and len(seqs) <= self.graph_runner.max_capture_bs
                and paged_ctx.block_tables.shape[1] <= self.graph_runner.max_num_blocks
            )
            if can_use_graph:
                logits = self.graph_runner.replay(input_ids, position_ids, paged_ctx)
            else:
                logits = self.model(input_ids, position_ids=position_ids, kv_cache=self.kv_cache, paged_ctx=paged_ctx)

            if all(s.temperature <= 0.0 for s in seqs):
                next_token_ids = logits[:, -1, :].argmax(dim=-1).tolist()
            else:
                next_token_ids = [
                    int(NaiveGenerator.sample_next_token(logits[i : i + 1, -1, :], temperature=s.temperature).item())
                    for i, s in enumerate(seqs)
                ]
        else:
            raise ValueError(f"未知的调度模式: {mode}")

        self.scheduler.postprocess(mode, seqs, next_token_ids)
        return (mode, len(seqs))
