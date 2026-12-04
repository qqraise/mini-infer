"""v5 (Part 1): 手写 Triton 融合算子（Fused RMSNorm + Fused store_kvcache，动手练手版）。

为什么手写 Triton 算子？
- PyTorch 原生 RMSNorm 每次前向要发射 5~6 个独立的小 CUDA Kernel（float -> pow -> mean -> rsqrt -> mul -> cast），
  28 层 Qwen3 每步有 28*2 (LayerNorm) + 28*2 (QK-Norm) + 1 (Final) = 113 次 RMSNorm，
  光是 RMSNorm 就多发射了 500+ 个小 Kernel，反复读写 HBM！
- Triton 融合算子把整行一次性读入片上 SRAM，在寄存器里算完再写回 HBM，只发射 1 个 Kernel！

本文件包含 2 个核心 TODO：
- TODO 1: _rms_norm_kernel + triton_rms_norm         — 单 Kernel 融合 RMSNorm（同时支持 D=1024 和 QK-Norm D=128）
- TODO 2: _store_kvcache_kernel + triton_store_kvcache — 单 Kernel 同时写入 K/V 分页物理池（对标 vLLM reshape_and_cache）
"""

import torch
import triton
import triton.language as tl

from .model import RMSNorm


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x_row,
    stride_y_row,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """每 1 个 Triton Program 处理矩阵的 1 行（长度 N）。

    输入输出按 2D [num_rows, N] 视之：
        y[row, :] = (x[row, :] / sqrt(mean(x[row, :]^2) + eps)) * w[:]
    """
    # ==================================================================
    # TODO 1a (v5): 手写你的第一个 Triton GPU Kernel — Fused RMSNorm！
    #
    # 提示（仅 8 行 Triton 代码，全在片上 SRAM 完成！）：
    #   1) row_idx = tl.program_id(0)
    #   2) cols = tl.arange(0, BLOCK_SIZE)
    #      mask = cols < N
    #   3) 加载当前行 x（转为 float32 保证 FP16 数值稳定！）和权重 w：
    #      x = tl.load(x_ptr + row_idx * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    #      w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    #   4) 计算均方根倒数（注意用 N 做分母，不能用 BLOCK_SIZE！）：
    #      mean_sq = tl.sum(x * x, axis=0) / N
    #      rstd = tl.rsqrt(mean_sq + eps)
    #   5) 归一化并乘以权重，写回 y_ptr：
    #      y = x * rstd * w
    #      tl.store(y_ptr + row_idx * stride_y_row + cols, y, mask=mask)
    # ==================================================================
    tl.static_assert(BLOCK_SIZE >= N)

    row_idx = tl.program_id(0)

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(x_ptr + row_idx * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)

    y = x * rstd * w
    tl.store(y_ptr + row_idx * stride_y_row + cols, y, mask=mask)

    


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """调用 _rms_norm_kernel 计算任意维度张量 [..., N] 的 RMSNorm。"""
    # ==================================================================
    # TODO 1b (v5): 编写 Triton RMSNorm 的 Python 启动封装
    #
    # 步骤：
    #   1) orig_shape = x.shape
    #      N = orig_shape[-1]
    #      x_2d = x.contiguous().view(-1, N)
    #      num_rows = x_2d.shape[0]
    #      y_2d = torch.empty_like(x_2d)
    #   2) BLOCK_SIZE = triton.next_power_of_2(N)
    #   3) 启动 Kernel：
    #      _rms_norm_kernel[(num_rows,)](
    #          x_2d, weight, y_2d,
    #          x_2d.stride(0), y_2d.stride(0),
    #          N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
    #      )
    #   4) 返回 y_2d.view(orig_shape)
    # ==================================================================
    orig_shape = x.shape
    N = orig_shape[-1]

    x_2d = x.contiguous().view(-1, N)
    num_rows = x_2d.shape[0]
    BLOCK_SIZE = triton.next_power_of_2(N)

    y_2d = torch.empty_like(x_2d)
    _rms_norm_kernel[(num_rows,)](
         x_2d, weight, y_2d,
         x_2d.stride(0), y_2d.stride(0),
         N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,

    )
    return y_2d.view(orig_shape)


@triton.jit
def _store_kvcache_kernel(
    k_ptr,
    v_ptr,
    k_pool_ptr,
    v_pool_ptr,
    slot_mapping_ptr,
    stride_k_tok,
    stride_v_tok,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """每 1 个 Triton Program 搬运 1 个 Token 的完整 K 和 V 向量（长度 D = num_kv_heads * head_dim）。

    相比 PyTorch 的 2 次 scatter 索引，这里用 1 个 Kernel 合并搬运 K 和 V，且 100% 兼容 CUDA Graph！
    """
    # ==================================================================
    # TODO 2a (v5): 手写 Triton store_kvcache_kernel（对标 vLLM reshape_and_cache）
    #
    # 提示（仅 8 行代码）：
    #   1) tok_idx = tl.program_id(0)
    #   2) slot = tl.load(slot_mapping_ptr + tok_idx)
    #      # 若 slot < 0（预留给无效/跳过写入的标记），直接 return
    #      if slot < 0:
    #          return
    #   3) offs = tl.arange(0, BLOCK_SIZE)
    #      mask = offs < D
    #   4) 从 k_ptr / v_ptr 加载当前 token 的完整 K/V（长度 D）：
    #      k_val = tl.load(k_ptr + tok_idx * stride_k_tok + offs, mask=mask)
    #      v_val = tl.load(v_ptr + tok_idx * stride_v_tok + offs, mask=mask)
    #   5) 写入展平物理池的 slot 行（物理池每行步长恰好是 D）：
    #      tl.store(k_pool_ptr + slot * D + offs, k_val, mask=mask)
    #      tl.store(v_pool_ptr + slot * D + offs, v_val, mask=mask)
    # ==================================================================
    tl.static_assert(BLOCK_SIZE >= D)

    tok_idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + tok_idx)
    if slot < 0:
        return
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    k_val = tl.load(k_ptr + tok_idx * stride_k_tok + offs, mask=mask)
    v_val = tl.load(v_ptr + tok_idx * stride_v_tok + offs, mask=mask)

    tl.store(k_pool_ptr + slot * D + offs, k_val, mask=mask)
    tl.store(v_pool_ptr + slot * D + offs, v_val, mask=mask)




def triton_store_kvcache(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_pool_layer: torch.Tensor,
    v_pool_layer: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """将 k_new, v_new ([B, num_kv_heads, L, head_dim]) 用单次 Triton Kernel 写入单层物理池。"""
    # ==================================================================
    # TODO 2b (v5): 编写 Triton store_kvcache 的启动封装
    #
    # 步骤：
    #   1) 展平 k_new / v_new 为连续 2D 张量 [N_tokens, D]，其中 D = num_kv_heads * head_dim：
    #      k_flat = k_new.transpose(1, 2).contiguous().view(-1, k_new.shape[1] * k_new.shape[3])
    #      v_flat = v_new.transpose(1, 2).contiguous().view(-1, v_new.shape[1] * v_new.shape[3])
    #      num_tokens, D = k_flat.shape
    #   2) BLOCK_SIZE = triton.next_power_of_2(D)
    #   3) 启动 _store_kvcache_kernel[(num_tokens,)](
    #          k_flat, v_flat,
    #          k_pool_layer, v_pool_layer,
    #          slot_mapping,
    #          k_flat.stride(0), v_flat.stride(0),
    #          D=D, BLOCK_SIZE=BLOCK_SIZE,
    #      )
    # ==================================================================
    k_flat = k_new.transpose(1, 2).contiguous().view(-1, k_new.shape[1] * k_new.shape[3])
    v_flat = v_new.transpose(1, 2).contiguous().view(-1, v_new.shape[1] * v_new.shape[3])

    num_tokens, D = k_flat.shape
    BLOCK_SIZE = triton.next_power_of_2(D)

    _store_kvcache_kernel[(num_tokens,)](
        k_flat, v_flat,
        k_pool_layer, v_pool_layer,
        slot_mapping,
        k_flat.stride(0), v_flat.stride(0),
        D=D, BLOCK_SIZE=BLOCK_SIZE,
    )






def patch_model_with_triton_rmsnorm(model: torch.nn.Module) -> int:
    """将模型中全部 RMSNorm 实例（LayerNorm + QK-Norm + Final Norm）无缝替换为 Triton 融合实现。"""
    replaced = 0
    for module in model.modules():
        if isinstance(module, RMSNorm):
            def _make_forward(m: RMSNorm):
                def _triton_forward(x: torch.Tensor) -> torch.Tensor:
                    return triton_rms_norm(x, m.weight, m.eps)
                return _triton_forward
            module.forward = _make_forward(module)
            replaced += 1
    return replaced
