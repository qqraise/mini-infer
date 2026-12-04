"""番外篇 B (v7): W4A16 权重量化（Group-wise INT4 打包 + 手写 Triton 反量化融合 GEMV Kernel，动手练手版）。

为什么在 v6 之后还要学 W4A16 量化？
- 到 v6 为止，我们已经消灭了 O(N^2) 重算、批处理气泡、显存碎片、前缀重算、99.8% 发射开销、KV Gather 拷贝。
- 此时单请求 Decode（6.87 ms/token）剩下的【最后一道硬件物理墙】是什么？
  就是每吐 1 个字，都要从 HBM 搬运一遍 28 层 × 7 个线性层的 FP16 权重！
- **W4A16（Weight-only INT4, Activation FP16）** 的精髓：
  1. **分组对称 INT4 量化（group_size=128）**：每 128 个权重共享 1 个 FP16 scale，量化到 [-7, +7] 后加偏置 +8
     变成无符号 4-bit [1, 15]，把相邻 2 个权重打包进 1 个 uint8 字节 -> **线性层权重体积直接压缩 ~3.6x！**
  2. **Triton 寄存器内实时解包反量化 GEMV**：只从 HBM 读取 4-bit 打包字节（流量砍掉近 4 倍！），
     在 GPU 寄存器内现场解包 `(q - 8) * scale` 并与 FP16 激活点积累加，**绝不把反量化后的 FP16 大矩阵写回 HBM！**
  3. **混合分派（对齐 AWQ / Marlin / llama.cpp）**：
     - Decode / 小 Batch（`M <= 8`，访存受限）-> 走你的 **Triton W4A16 Fused GEMV Kernel**；
     - Prefill / 大 Batch（`M > 8`，算力受限）-> 临时反量化为 FP16 调 cuBLAS Tensor Core `F.linear`！

本关共有 3 个核心 TODO（全都在本文件中，约 55 行代码）：
- TODO 1: quantize_w4a16() + dequantize_w4a16() — Group-wise INT4 量化、4-bit 位打包与反量化
- TODO 2: _w4a16_gemv_kernel + triton_w4a16_gemv — 寄存器内解包反量化融合 GEMV Kernel（100% 兼容 CUDA Graph！）
- TODO 3: W4A16Linear.forward() + quantize_model_w4a16() — 混合分派 + 替换 Qwen3 全部 196 个线性层

完成后运行验收与 FP16 vs W4A16 终极显存/速度对决：
    python tests/test_v7_w4a16.py
    python scripts/run_v7.py
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def quantize_w4a16(
    weight: torch.Tensor,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """将 FP16 权重 [N, K] 按每 group_size 列做对称 INT4 量化，并每 2 个权重打包进 1 个 uint8。

    Args:
        weight:     [N, K] (torch.float16 / float32)，要求 K 是 group_size 的整数倍
        group_size: 每组共享 scale 的列数（默认 128）

    Returns:
        qweight: [N, K // 2] (torch.uint8)
                 低 4 位 (bits 0..3) 存偶数位置 w[:, 0::2]，高 4 位 (bits 4..7) 存奇数位置 w[:, 1::2]
        scales:  [N, K // group_size] (torch.float16)
    """
    # ==================================================================
    # TODO 1a (v7 番外): 实现 Group-wise INT4 量化与 4-bit 位打包！
    #
    # 步骤（约 10 行 PyTorch）：
    #   1) N, K = weight.shape
    #      assert K % group_size == 0 and group_size % 2 == 0
    #      num_groups = K // group_size
    #   2) 转 FP32 并按组变形：w_grp = weight.float().reshape(N, num_groups, group_size)
    #   3) 计算每组 absmax 与 scale（对称 INT4 范围 [-7, +7]）：
    #      max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    #      scales = (max_abs / 7.0)                          # [N, num_groups, 1]
    #   4) 量化并 +8 映射到无符号 [1, 15]：
    #      q_int = torch.round(w_grp / scales).clamp(-7, 7).to(torch.int32) + 8
    #      q_int = q_int.reshape(N, K)                       # [N, K], 值域 [1..15]
    #   5) 位打包（2 个 4-bit 合成 1 个 uint8 字节）：
    #      q_even = q_int[:, 0::2]                           # 低 4 位
    #      q_odd  = q_int[:, 1::2]                           # 高 4 位
    #      qweight = (q_even | (q_odd << 4)).to(torch.uint8).contiguous()
    #   6) 返回 qweight, scales.squeeze(-1).to(torch.float16).contiguous()
    # ==================================================================
    # 1) 获取维度并进行基础校验
    N, K = weight.shape
    assert K % group_size == 0, f"K ({K}) 必须是 group_size ({group_size}) 的整数倍"
    assert group_size % 2 == 0, "group_size 必须是偶数以便进行 4-bit 打包"
    num_groups = K // group_size

    # 2) 转 FP32 并按组变形，方便后续按组求极值
    w_grp = weight.float().reshape(N, num_groups, group_size)

    # 3) 计算每组 absmax 与 scale（对称 INT4 范围 [-7, +7]）
    # clamp 防止出现全 0 组导致除以 0 的错误
    max_abs = w_grp.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scales = (max_abs / 7.0)                           # [N, num_groups, 1]

    # 4) 量化并 +8 映射到无符号 [1, 15]
    # 注：这里按照题目注释要求，将 [-7, 7] 偏移为 [1, 15]
    q_int = torch.round(w_grp / scales).clamp(-7, 7).to(torch.int32) + 8
    q_int = q_int.reshape(N, K)                        # [N, K], 值域 [1..15]

    # 5) 位打包（2 个 4-bit 合成 1 个 uint8 字节）
    q_even = q_int[:, 0::2]                            # 偶数位置，存入低 4 位
    q_odd  = q_int[:, 1::2]                            # 奇数位置，存入高 4 位
    # 奇数位置左移 4 位后与偶数位置按位或
    qweight = (q_even | (q_odd << 4)).to(torch.uint8).contiguous()

    # 6) 返回打包后的权重和压缩后的 scales
    return qweight, scales.squeeze(-1).to(torch.float16).contiguous()


def dequantize_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """将打包的 (qweight [N, K//2], scales [N, K//group_size]) 反量化还原为 FP16 [N, K]。

    用途：1) 单元测试验证量化精度；2) Prefill 大 Batch (M > 8) 时还原后喂给 Tensor Core GEMM。
    """
    # ==================================================================
    # TODO 1b (v7 番外): 实现 dequantize_w4a16()
    #
    # 步骤：
    #   1) N, half_K = qweight.shape
    #      K = half_K * 2
    #      num_groups = K // group_size
    #   2) 解包低 4 位与高 4 位并减回偏置 8：
    #      qw_i32 = qweight.to(torch.int32)
    #      w_even = (qw_i32 & 0x0F) - 8                      # [N, K // 2]
    #      w_odd  = ((qw_i32 >> 4) & 0x0F) - 8               # [N, K // 2]
    #   3) 交错拼回 [N, K]：
    #      w_int = torch.stack([w_even, w_odd], dim=-1).reshape(N, num_groups, group_size)
    #   4) 乘以对应组的 scale 并转回 FP16 [N, K]：
    #      w_fp16 = (w_int.float() * scales.float().unsqueeze(-1)).reshape(N, K).to(torch.float16)
    #   5) 返回 w_fp16
    # ==================================================================
    # 1) 获取维度并计算原始 K
    N, half_K = qweight.shape
    K = half_K * 2
    num_groups = K // group_size

    # 2) 解包低 4 位与高 4 位并减回偏置 8
    # 转为 int32 避免 uint8 在进行位移和减法时发生溢出或类型截断
    qw_i32 = qweight.to(torch.int32)
    w_even = (qw_i32 & 0x0F) - 8                      # [N, K // 2]，提取低 4 位并还原有符号
    w_odd  = ((qw_i32 >> 4) & 0x0F) - 8               # [N, K // 2]，右移 4 位提取高 4 位并还原

    # 3) 交错拼回 [N, K]
    # 利用 stack 在最后一维交错，然后 reshape 还原为按组变形的形状
    w_int = torch.stack([w_even, w_odd], dim=-1).reshape(N, num_groups, group_size)

    # 4) 乘以对应组的 scale 并转回 FP16 [N, K]
    # scales 原始形状为 [N, num_groups]，unsqueeze(-1) 变为 [N, num_groups, 1] 以触发广播机制
    w_fp16 = (w_int.float() * scales.float().unsqueeze(-1)).reshape(N, K).to(torch.float16)

    # 5) 返回还原后的 FP16 权重
    return w_fp16



@triton.jit
def _w4a16_gemv_kernel(
    x_ptr,
    qweight_ptr,
    scales_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_x_m,
    stride_x_k,
    stride_qw_n,
    stride_qw_k,
    stride_s_n,
    stride_s_g,
    stride_y_m,
    stride_y_n,
    GROUP_SIZE: tl.constexpr,
    PACKED_GROUP: tl.constexpr,  # = GROUP_SIZE // 2 = 64
    BLOCK_N: tl.constexpr,
):
    """W4A16 寄存器内解包反量化融合 GEMV Kernel。

    Grid = (M, cdiv(N, BLOCK_N))：
      每个 Program 负责第 m_idx 行输入 x[m_idx, :] 与 BLOCK_N 行压缩权重的点积，
      每次外层循环恰好处理 1 个量化分组（128 个权重 = 64 字节 = 仅加载 1 次 scale！）。
    """
    # ==================================================================
    # TODO 2a (v7 番外): 手写 Triton W4A16 Fused Dequant-GEMV Kernel！
    #
    # 提示（约 16 行，全在片上寄存器内解包反量化，绝不把 FP16 权重写回 HBM！）：
    #   1) m_idx = tl.program_id(0)
    #      pid_n = tl.program_id(1)
    #      n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    #      n_mask = n_offs < N
    #      pk_offs = tl.arange(0, PACKED_GROUP)              # [0..63]
    #      acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    #      num_groups = K // GROUP_SIZE
    #
    #   2) 逐组循环 for g in range(0, num_groups):
    #      a) 加载本组每行唯一的 scale [BLOCK_N]：
    #         scale = tl.load(
    #             scales_ptr + n_offs * stride_s_n + g * stride_s_g,
    #             mask=n_mask, other=0.0,
    #         ).to(tl.float32)
    #      b) 加载打包权重 [BLOCK_N, 64]（仅 FP16 的 1/4 显存带宽！），转 int32 方便位运算：
    #         qw_ptrs = qweight_ptr + n_offs[:, None] * stride_qw_n + (g * PACKED_GROUP + pk_offs[None, :]) * stride_qw_k
    #         packed = tl.load(qw_ptrs, mask=n_mask[:, None], other=0).to(tl.int32)
    #      c) 加载对应的偶数/奇数激活值 [64]：
    #         x_even = tl.load(x_ptr + m_idx * stride_x_m + (g * GROUP_SIZE + pk_offs * 2) * stride_x_k).to(tl.float32)
    #         x_odd  = tl.load(x_ptr + m_idx * stride_x_m + (g * GROUP_SIZE + pk_offs * 2 + 1) * stride_x_k).to(tl.float32)
    #      d) 在寄存器里就地解包并反量化：
    #         w_even = ((packed & 0x0F) - 8).to(tl.float32) * scale[:, None]
    #         w_odd  = (((packed >> 4) & 0x0F) - 8).to(tl.float32) * scale[:, None]
    #      e) 融合乘加：
    #         acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)
    #
    #   3) 写回输出 y[m_idx, n_offs]：
    #      tl.store(y_ptr + m_idx * stride_y_m + n_offs * stride_y_n, acc, mask=n_mask)
    # ==================================================================
    tl.static_assert(PACKED_GROUP * 2 == GROUP_SIZE)
    # 1) 获取当前 Program 的索引，并初始化偏移量和累加器
    m_idx = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # 当前 Program 负责的 N 维度偏移与掩码
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    
    # 当前量化组内的打包偏移量 [0..63]
    pk_offs = tl.arange(0, PACKED_GROUP)
    
    # FP32 累加器，保证精度
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    num_groups = K // GROUP_SIZE

    # 2) 逐组循环处理 K 维度
    for g in range(0, num_groups):
        # a) 加载本组对应的 scale [BLOCK_N]
        scale = tl.load(
            scales_ptr + n_offs * stride_s_n + g * stride_s_g,
            mask=n_mask, other=0.0,
        ).to(tl.float32)
        
        # b) 加载打包的 4-bit 权重 [BLOCK_N, 64]，并转为 int32 方便位运算
        qw_ptrs = qweight_ptr + n_offs[:, None] * stride_qw_n + (g * PACKED_GROUP + pk_offs[None, :]) * stride_qw_k
        packed = tl.load(qw_ptrs, mask=n_mask[:, None], other=0).to(tl.int32)
        
        # c) 加载对应的偶数/奇数激活值 [64]
        # 注意：x 的 K 维度是未打包的，所以偶数位置是 g*128 + 0,2,4...，奇数位置是 g*128 + 1,3,5...
        x_even = tl.load(x_ptr + m_idx * stride_x_m + (g * GROUP_SIZE + pk_offs * 2) * stride_x_k).to(tl.float32)
        x_odd  = tl.load(x_ptr + m_idx * stride_x_m + (g * GROUP_SIZE + pk_offs * 2 + 1) * stride_x_k).to(tl.float32)
        
        # d) 在寄存器内就地解包并反量化
        # 低 4 位 & 0x0F，高 4 位 >> 4 后 & 0x0F，均减去偏置 8 还原有符号，再乘 scale
        w_even = ((packed & 0x0F) - 8).to(tl.float32) * scale[:, None]
        w_odd  = (((packed >> 4) & 0x0F) - 8).to(tl.float32) * scale[:, None]
        
        # e) 融合乘加：利用广播机制计算内积并累加
        # w_even [BLOCK_N, 64] * x_even [64] -> [BLOCK_N, 64]，沿 axis=1 求和得到 [BLOCK_N]
        acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

    # 3) 写回输出 y[m_idx, n_offs]
    tl.store(y_ptr + m_idx * stride_y_m + n_offs * stride_y_n, acc, mask=n_mask)

def triton_w4a16_gemv(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """调用 _w4a16_gemv_kernel 计算 [..., K] @ W_int4^T -> [..., N]。"""
    # ==================================================================
    # TODO 2b (v7 番外): 编写 Triton W4A16 GEMV 的 Python 启动封装
    #
    # 步骤：
    #   1) orig_shape = x.shape
    #      K = orig_shape[-1]
    #      N = qweight.shape[0]
    #      x_2d = x.contiguous().view(-1, K)
    #      M = x_2d.shape[0]
    #      y_2d = torch.empty((M, N), device=x.device, dtype=x.dtype)
    #   2) BLOCK_N = 32
    #      grid = (M, triton.cdiv(N, BLOCK_N))
    #      启动 _w4a16_gemv_kernel[grid](
    #          x_2d, qweight, scales, y_2d,
    #          M, N, K,
    #          x_2d.stride(0), x_2d.stride(1),
    #          qweight.stride(0), qweight.stride(1),
    #          scales.stride(0), scales.stride(1),
    #          y_2d.stride(0), y_2d.stride(1),
    #          GROUP_SIZE=group_size, PACKED_GROUP=group_size // 2, BLOCK_N=BLOCK_N,
    #      )
    #   3) 返回 y_2d.view(*orig_shape[:-1], N)
    # ==================================================================
    
    orig_shape = x.shape
    K = orig_shape[-1]
    N = qweight.shape[0]
    x_2d = x.contiguous().view(-1, K)
    M = x_2d.shape[0]
    y_2d = torch.empty((M, N), device=x.device, dtype=x.dtype)
    BLOCK_N = 32
    grid = (M, triton.cdiv(N, BLOCK_N))
    _w4a16_gemv_kernel[grid](
        x_2d, qweight, scales, y_2d,
        M, N, K,
        x_2d.stride(0), x_2d.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        y_2d.stride(0), y_2d.stride(1),
        GROUP_SIZE=group_size, PACKED_GROUP=group_size // 2, BLOCK_N=BLOCK_N,
    )
    return y_2d.view(*orig_shape[:-1], N)

class W4A16Linear(nn.Module):
    """W4A16 INT4 量化线性层（Decode 走 Triton 融合反量化 GEMV，Prefill 走 Tensor Core GEMM）。"""

    def __init__(self, qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 128):
        super().__init__()
        self.in_features = qweight.shape[1] * 2
        self.out_features = qweight.shape[0]
        self.group_size = group_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "W4A16Linear":
        assert linear.bias is None, "Qwen3 线性层均无 bias"
        qw, sc = quantize_w4a16(linear.weight.data, group_size=group_size)
        return cls(qw, sc, group_size=group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ==================================================================
        # TODO 3a (v7 番外): 实现 W4A16Linear 的 Decode/Prefill 混合分派！
        #
        # 提示：
        #   num_tokens = x.numel() // x.shape[-1]
        #   if num_tokens <= 8 and x.is_cuda:
        #       # Decode / 小 Batch（显存带宽受限）-> 直接跑零拷贝 Triton INT4 融合 GEMV！
        #       return triton_w4a16_gemv(x, self.qweight, self.scales, self.group_size)
        #   else:
        #       # Prefill / 大 Batch（算力受限）-> 反量化为 FP16 吃满 Tensor Core GEMM！
        #       w_fp16 = dequantize_w4a16(self.qweight, self.scales, self.group_size)
        #       return F.linear(x, w_fp16)
        # ==================================================================
        num_tokens = x.numel() // x.shape[-1]
        if num_tokens <= 8 and x.is_cuda:
            # Decode / 小 Batch（显存带宽受限）-> 直接跑零拷贝 Triton INT4 融合 GEMV！
            return triton_w4a16_gemv(x, self.qweight, self.scales, self.group_size)
        else:
            # Prefill / 大 Batch（算力受限）-> 反量化为 FP16 吃满 Tensor Core GEMM！
            w_fp16 = dequantize_w4a16(self.qweight, self.scales, self.group_size)
            return F.linear(x, w_fp16)


def quantize_model_w4a16(model: nn.Module, group_size: int = 128) -> int:
    """将 Qwen3ForCausalLM 中全部 28 层 Transformer Block 的线性层（共 196 层）替换为 W4A16Linear。

    注意：与工业界 AWQ/GPTQ 一致，保留 embed_tokens 和 lm_head 为 FP16 以保护输出质量！
    """
    # ==================================================================
    # TODO 3b (v7 番外): 遍历 model.model.layers，替换每层的 7 个 nn.Linear：
    #   - layer.self_attn: q_proj, k_proj, v_proj, o_proj
    #   - layer.mlp:       gate_proj, up_proj, down_proj
    #   用 W4A16Linear.from_linear(old_linear, group_size=group_size) 替换，
    #   统计并返回替换的层数（Qwen3-0.6B 共 28 * 7 = 196 层）！
    # ==================================================================
    
    replaced_count = 0
    
    # 遍历 model.model.layers 中的每一个 Decoder Layer
    # Qwen3-0.6B 共有 28 层
    for layer in model.model.layers:
        
        # 1. 替换 Self-Attention 模块中的 4 个线性层
        # 对应 Qwen3Attention 中的 q_proj, k_proj, v_proj, o_proj
        for attn_proj in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            old_linear = getattr(layer.self_attn, attn_proj)
            new_linear = W4A16Linear.from_linear(old_linear, group_size=group_size)
            setattr(layer.self_attn, attn_proj, new_linear)
            replaced_count += 1
            
        # 2. 替换 MLP 模块中的 3 个线性层
        # 对应 Qwen3MLP 中的 gate_proj, up_proj, down_proj (SwiGLU 结构)
        for mlp_proj in ['gate_proj', 'up_proj', 'down_proj']:
            old_linear = getattr(layer.mlp, mlp_proj)
            new_linear = W4A16Linear.from_linear(old_linear, group_size=group_size)
            setattr(layer.mlp, mlp_proj, new_linear)
            replaced_count += 1
            
    return replaced_count
