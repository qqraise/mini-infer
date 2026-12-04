"""番外篇 A (v6): 手写 Triton Online-Softmax PagedAttention Decode Kernel（动手练手版）。

为什么还要升级 v5 的 paged_decode_attention？
- 在 v3~v5 里，paged_decode_attention 每次 Decode 都要执行：
      k_blocks = self.k_pool[layer_idx][block_tables]   # 巨大的 HBM 显存拷贝！
      k = repeat_kv(k, n_rep)                           # GQA 再多复制 1 倍显存！
  当上下文拉长到 1K~2K、并发 8~16 时，这两步把整段历史 KV 在 HBM 里反复搬运了 3 遍！
- 本关你亲手写一个对标 **FlashAttention + vLLM PagedAttention v1** 的单 Kernel 融合算子：
  1. Grid = (batch_size, num_heads)，每个 Triton Program 负责 1 条序列的 1 个 Q 头；
  2. 直接通过 `kv_head_idx = q_head_idx // n_rep` 实现 **GQA 零拷贝映射**（彻底消灭 `repeat_kv`！）；
  3. 循环查页表 `phys_blk = block_tables[seq_idx, blk_idx]`，把每页 [16, 128] 的 K/V 直接读入片上 SRAM，
     用 **Online Softmax（FlashAttention 核心 5 行公式）** 边读边累加，全程 **0 中间 HBM 拷贝**！
  4. 循环边界 `tl.cdiv(ctx_len, BLOCK_SIZE)` 运行在 GPU 内部，**100% 兼容 CUDA Graph**！

本关共有 3 个核心 TODO（全部在本文件，约 45 行代码）：
- TODO 1: _paged_attention_decode_kernel — 片上 SRAM 跨物理页 Online Softmax（FlashAttention 核心！）
- TODO 2: triton_paged_decode_attention  — Python 启动封装（grid=(B, num_heads)）
- TODO 3: ZeroCopyPagedKVCache.paged_decode_attention — 无缝接入 FastPagedEngine（与 CUDA Graph 联动）

完成后运行验收与长上下文零拷贝对比：
    python tests/test_v6_paged_attn_kernel.py
    python scripts/run_v6.py
"""

import math
from typing import Tuple

import torch
import triton
import triton.language as tl

from .v5_cuda_graph import FastPagedEngine, TritonPrefixPagedKVCache


@triton.jit
def _paged_attention_decode_kernel(
    q_ptr,
    k_pool_ptr,
    v_pool_ptr,
    block_tables_ptr,
    context_lens_ptr,
    out_ptr,
    stride_q_b,
    stride_q_h,
    stride_q_d,
    stride_kp_blk,
    stride_kp_pos,
    stride_kp_h,
    stride_kp_d,
    stride_vp_blk,
    stride_vp_pos,
    stride_vp_h,
    stride_vp_d,
    stride_bt_b,
    stride_bt_blk,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    scale,
    n_rep: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """每个 Program 处理 (seq_idx, q_head_idx) 的 1 个 Decode Query，直接跨物理页算 Online Softmax。"""
    # ==================================================================
    # TODO 1 (v6 番外): 手写 FlashAttention 风格的 PagedAttention Decode Kernel！
    #
    # 1) 定位当前序列、Q 头、以及 GQA 零拷贝对应的 KV 头：
    #    seq_idx = tl.program_id(0)
    #    q_head_idx = tl.program_id(1)
    #    kv_head_idx = q_head_idx // n_rep
    #    ctx_len = tl.load(context_lens_ptr + seq_idx)
    #    num_seq_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
    #
    # 2) 一次性把当前 Query 向量 [HEAD_DIM] 读入片上寄存器并乘以 scale：
    #    d_offs = tl.arange(0, HEAD_DIM)
    #    b_offs = tl.arange(0, BLOCK_SIZE)
    #    q = tl.load(
    #        q_ptr + seq_idx * stride_q_b + q_head_idx * stride_q_h + d_offs * stride_q_d
    #    ).to(tl.float32) * scale
    #
    # 3) 初始化 Online Softmax 的 3 个寄存器状态（全部 float32）：
    #    m_i = -float("inf")                       # 当前见过的最大注意力打分
    #    l_i = 0.0                                 # 当前 softmax 分母归一化累加和
    #    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)  # 当前未归一化的输出向量
    #
    # 4) 循环遍历该序列的每一个逻辑页 blk_idx in range(0, num_seq_blocks)：
    #    a) 查页表拿物理块号：
    #       phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_blk)
    #    b) 算本页内每个槽位的逻辑位置与有效掩码：
    #       tok_pos = blk_idx * BLOCK_SIZE + b_offs         # [BLOCK_SIZE]
    #       tok_mask = tok_pos < ctx_len                    # [BLOCK_SIZE]
    #    c) 直接从物理池加载 K tile [BLOCK_SIZE, HEAD_DIM]：
    #       k_ptrs = (
    #           k_pool_ptr
    #           + phys_blk * stride_kp_blk
    #           + b_offs[:, None] * stride_kp_pos
    #           + kv_head_idx * stride_kp_h
    #           + d_offs[None, :] * stride_kp_d
    #       )
    #       k_tile = tl.load(k_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
    #    d) 计算本页的注意力打分 s [BLOCK_SIZE]，超出 ctx_len 的位置设为 -inf：
    #       s = tl.sum(q[None, :] * k_tile, axis=1)
    #       s = tl.where(tok_mask, s, -float("inf"))
    #    e) Online Softmax 核心 4 行更新：
    #       m_new = tl.maximum(m_i, tl.max(s, axis=0))
    #       alpha = tl.exp(m_i - m_new)
    #       p = tl.exp(s - m_new)
    #       l_i = l_i * alpha + tl.sum(p, axis=0)
    #    f) 直接从物理池加载 V tile [BLOCK_SIZE, HEAD_DIM] 并增量更新 acc：
    #       v_ptrs = (
    #           v_pool_ptr
    #           + phys_blk * stride_vp_blk
    #           + b_offs[:, None] * stride_vp_pos
    #           + kv_head_idx * stride_vp_h
    #           + d_offs[None, :] * stride_vp_d
    #       )
    #       v_tile = tl.load(v_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
    #       acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
    #       m_i = m_new
    #
    # 5) 最终归一化 out = acc / l_i 并写回 out_ptr：
    #    out = acc / l_i
    #    tl.store(
    #        out_ptr + seq_idx * stride_o_b + q_head_idx * stride_o_h + d_offs * stride_o_d,
    #        out,
    #    )
    # ==================================================================
    tl.static_assert(HEAD_DIM > 0)
    # 1) 定位当前序列、Q 头、以及 GQA 零拷贝对应的 KV 头：
    seq_idx = tl.program_id(0)
    q_head_idx = tl.program_id(1)
    kv_head_idx = q_head_idx // n_rep
    ctx_len = tl.load(context_lens_ptr + seq_idx)
    num_seq_blocks = tl.cdiv(ctx_len, BLOCK_SIZE)
    #
    # 2) 一次性把当前 Query 向量 [HEAD_DIM] 读入片上寄存器并乘以 scale：
    d_offs = tl.arange(0, HEAD_DIM)
    b_offs = tl.arange(0, BLOCK_SIZE)
    q = tl.load(
        q_ptr + seq_idx * stride_q_b + q_head_idx * stride_q_h + d_offs * stride_q_d
    ).to(tl.float32) * scale
    #
    # 3) 初始化 Online Softmax 的 3 个寄存器状态（全部 float32）：
    m_i = -float("inf")                       # 当前见过的最大注意力打分
    l_i = 0.0                                 # 当前 softmax 分母归一化累加和
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)  # 当前未归一化的输出向量

    # 4) 循环遍历该序列的每一个逻辑页 blk_idx in range(0, num_seq_blocks)：
    
    for blk_idx in range(0, num_seq_blocks):
        #    a) 查页表拿物理块号：
        phys_blk = tl.load(block_tables_ptr + seq_idx * stride_bt_b + blk_idx * stride_bt_blk)
        #    b) 算本页内每个槽位的逻辑位置与有效掩码：
        tok_pos = blk_idx * BLOCK_SIZE + b_offs         # [BLOCK_SIZE]
        tok_mask = tok_pos < ctx_len                    # [BLOCK_SIZE]
        #    c) 直接从物理池加载 K tile [BLOCK_SIZE, HEAD_DIM]：
        k_ptrs = (
            k_pool_ptr
            + phys_blk * stride_kp_blk
            + b_offs[:, None] * stride_kp_pos
            + kv_head_idx * stride_kp_h
            + d_offs[None, :] * stride_kp_d
        )
        k_tile = tl.load(k_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
        #    d) 计算本页的注意力打分 s [BLOCK_SIZE]，超出 ctx_len 的位置设为 -inf：
        s = tl.sum(q[None, :] * k_tile, axis=1)
        s = tl.where(tok_mask, s, -float("inf"))
        #    e) Online Softmax 核心 4 行更新：
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        #    f) 直接从物理池加载 V tile [BLOCK_SIZE, HEAD_DIM] 并增量更新 acc：
        v_ptrs = (
            v_pool_ptr
            + phys_blk * stride_vp_blk
            + b_offs[:, None] * stride_vp_pos
            + kv_head_idx * stride_vp_h
            + d_offs[None, :] * stride_vp_d
        )
        v_tile = tl.load(v_ptrs, mask=tok_mask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        m_i = m_new
        
    # 5) 最终归一化 out = acc / l_i 并写回 out_ptr：
    out = acc / l_i
    tl.store(
        out_ptr + seq_idx * stride_o_b + q_head_idx * stride_o_h + d_offs * stride_o_d,
        out,
    )


def triton_paged_decode_attention(
    q: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    n_rep: int,
) -> torch.Tensor:
    """调用 _paged_attention_decode_kernel 执行零拷贝 PagedAttention Decode。

    Args:
        q:            [B, num_heads, 1, head_dim]
        k_pool_layer: [num_blocks, block_size, num_kv_heads, head_dim]
        v_pool_layer: [num_blocks, block_size, num_kv_heads, head_dim]
        block_tables: [B, max_num_blocks] (torch.long)
        context_lens: [B] (torch.long)
        n_rep:        num_heads // num_kv_heads

    Returns:
        out:          [B, num_heads, 1, head_dim]
    """
    # ==================================================================
    # TODO 2 (v6 番外): 编写 Triton PagedAttention 的 Python 启动封装
    #
    # 步骤：
    #   1) bsz, num_heads, seq_len, head_dim = q.shape
    #      assert seq_len == 1
    #      block_size = k_pool_layer.shape[1]
    #      q_3d = q.squeeze(2).contiguous()          # [B, num_heads, head_dim]
    #      out_3d = torch.empty_like(q_3d)
    #      scale = 1.0 / math.sqrt(head_dim)
    #   2) grid = (bsz, num_heads)
    #      启动 _paged_attention_decode_kernel[grid](
    #          q_3d, k_pool_layer, v_pool_layer, block_tables, context_lens, out_3d,
    #          q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
    #          k_pool_layer.stride(0), k_pool_layer.stride(1), k_pool_layer.stride(2), k_pool_layer.stride(3),
    #          v_pool_layer.stride(0), v_pool_layer.stride(1), v_pool_layer.stride(2), v_pool_layer.stride(3),
    #          block_tables.stride(0), block_tables.stride(1),
    #          out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
    #          scale=scale, n_rep=n_rep, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
    #      )
    #   3) 返回 out_3d.unsqueeze(2)               # [B, num_heads, 1, head_dim]
    # ==================================================================
    bsz, num_heads, seq_len, head_dim = q.shape
    assert seq_len == 1
    block_size = k_pool_layer.shape[1]
    q_3d = q.squeeze(2).contiguous()          # [B, num_heads, head_dim]
    out_3d = torch.empty_like(q_3d)
    scale = 1.0 / math.sqrt(head_dim)
    
    grid = (bsz, num_heads)
    
    _paged_attention_decode_kernel[grid](
        q_3d, k_pool_layer, v_pool_layer, block_tables, context_lens, out_3d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_pool_layer.stride(0), k_pool_layer.stride(1), k_pool_layer.stride(2), k_pool_layer.stride(3),
        v_pool_layer.stride(0), v_pool_layer.stride(1), v_pool_layer.stride(2), v_pool_layer.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        scale=scale, n_rep=n_rep, BLOCK_SIZE=block_size, HEAD_DIM=head_dim,
    )
    return out_3d.unsqueeze(2)


class ZeroCopyPagedKVCache(TritonPrefixPagedKVCache):
    """在 v5 基础上用零拷贝 Triton PagedAttention Kernel 彻底替换掉 HBM gather + SDPA！"""

    def __init__(self, *args, use_triton_paged_attn: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_triton_paged_attn = use_triton_paged_attn

    def paged_decode_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        n_rep: int,
    ) -> torch.Tensor:
        # ==================================================================
        # TODO 3 (v6 番外): 当 self.use_triton_paged_attn and q.is_cuda 时，
        #   调用 triton_paged_decode_attention(
        #       q, self.k_pool[layer_idx], self.v_pool[layer_idx], block_tables, context_lens, n_rep
        #   )
        #   否则回退到 super().paged_decode_attention(...)
        # ==================================================================
        if self.use_triton_paged_attn and q.is_cuda:
            return triton_paged_decode_attention(
                q, self.k_pool[layer_idx], self.v_pool[layer_idx], block_tables, context_lens, n_rep
            )
        else:
            return super().paged_decode_attention(
                layer_idx, q, block_tables, context_lens, n_rep
            )


class UltraFastEngine(FastPagedEngine):
    """番外终极形态：PagedAttention + Prefix Caching + Triton (RMSNorm + StoreKV + PagedAttn) + CUDA Graph！"""

    def __init__(
        self,
        model: torch.nn.Module,
        num_blocks: int = 256,
        block_size: int = 16,
        max_batch_size: int = 16,
        max_graph_seq_len: int = 512,
        use_triton: bool = True,
        use_triton_paged_attn: bool = True,
        use_cuda_graph: bool = True,
        capture_batch_sizes: Tuple[int, ...] = (1, 2, 4, 8, 16),
    ):
        # 先按父类初始化基础组件，但替换 kv_cache 为 ZeroCopyPagedKVCache 后再录制 CUDA Graph！
        super().__init__(
            model=model,
            num_blocks=num_blocks,
            block_size=block_size,
            max_batch_size=max_batch_size,
            max_graph_seq_len=max_graph_seq_len,
            use_triton=use_triton,
            use_cuda_graph=False,  # 稍后换完 ZeroCopyPagedKVCache 再录制！
            capture_batch_sizes=capture_batch_sizes,
        )
        self.use_cuda_graph = use_cuda_graph
        usable_blocks = num_blocks - 1 if use_cuda_graph else num_blocks
        self.dummy_slot = (num_blocks - 1) * block_size

        self.kv_cache = ZeroCopyPagedKVCache(
            config=model.config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=str(self.device),
            dtype=self.dtype,
            use_triton_store=use_triton,
            use_triton_paged_attn=use_triton_paged_attn,
        )
        self.block_manager.num_blocks = usable_blocks
        self.block_manager.free_blocks.clear()
        self.block_manager.free_blocks.extend(range(usable_blocks))
        self.block_manager.ref_counts = [0] * usable_blocks
        self.block_manager.block_hashes = [-1] * usable_blocks

        if use_cuda_graph and self.device.type == "cuda":
            from .v5_cuda_graph import CUDAGraphRunner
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
