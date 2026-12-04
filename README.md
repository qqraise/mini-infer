# mini-infer: 从 0 手写大模型推理引擎（v0 → v5 全通关）

> 不依赖 HuggingFace `AutoModel` / `vLLM` 黑盒，用纯 PyTorch + Triton 从 0 打造现代 LLM 推理引擎，完整打通 **手写模型前向 → KV Cache → Continuous Batching → PagedAttention → Prefix Caching → Triton 融合算子 + CUDA Graph + Profiling**。
> 每一关均在 NVIDIA Tesla V100-32GB 上通过逐 Token 正确性对齐与真实性能剖析：**累计将吞吐从 `29.8 tok/s` 推升至 `698.0 tok/s`（`23.4x`），单请求 Decode 延迟从 `37.85 ms` 压低至 `6.87 ms`（`5.51x`）**。

- **目标模型**：`Qwen/Qwen3-0.6B`（FP16，28 层、16Q/8KV GQA、QK-Norm、RoPE、SwiGLU、权重共享，与 MiniMind-3 架构同源）
- **测试硬件**：NVIDIA Tesla V100-SXM2-32GB（CUDA 12.1, PyTorch 2.4.1, Triton 3.0.0）

---

## 全系列实测成绩单（`Qwen/Qwen3-0.6B` FP16 on Tesla V100-32GB）

| 关卡 | 模块 | 状态 | 核心能力 | V100 实测成果 |
| :---: | :--- | :---: | :--- | :--- |
| **v0** | `mini_infer/model.py`<br>`mini_infer/v0_naive.py` | ✅ 已通关 | 纯 PyTorch 手写 `Qwen3ForCausalLM` + `safetensors` 直载 + Naive 生成 | 与 HF 官方 `cos_sim=0.9999979`，32 步贪心 **100% 逐字对齐**；基准 **`29.8 tok/s`** |
| **v1** | `mini_infer/v1_kv_cache.py` | ✅ 已通关 | 静态 KV Cache + 拆分 Prefill / Decode | 2K 上下文 Decode TPOT 稳在 `33.0 ms`（**`2.56x`**，峰值显存反省 418 MB） |
| **v2** | `mini_infer/v2_continuous_batching.py` | ✅ 已通关 | `BatchedKVCache` 变长多槽位 + `Scheduler` 迭代级动态插队与回收 | 16 条长短混合并发：**`129.8 tok/s`**（vs v1 **`4.19x`**，vs Static **`1.82x`**） |
| **v3** | `mini_infer/v3_paged_attention.py` | ✅ 已通关 | `BlockManager` 分页显存池 + `write_kv` + 乱序物理块 Attention + OOM 抢占 | 同 128 MB KV 预算：显存利用率 **`6.0% → 95.7%`**，吞吐 **`25.4 → 228.9 tok/s`（`9.00x`）** |
| **v4** | `mini_infer/v4_prefix_caching.py` | ✅ 已通关 | 滚雪球块哈希 + 惰性 LRU 缓存复用 + 右下对齐后缀 Prefill 因果掩码 | 2K 共享前缀：命中率 **99.3%**，热请求 TTFT **`84.5 → 40.5 ms`（`2.09x`）** |
| **v5** | `mini_infer/v5_triton_ops.py`<br>`mini_infer/v5_cuda_graph.py` | ✅ 已通关 | 手写 Triton RMSNorm (`2.50x`) + Triton `store_kvcache` + CUDA Graph + Profiler | `cudaLaunchKernel` 砍掉 **99.8%**；单请求 TPOT **`37.85 → 6.87 ms`（`5.51x`, `140.8 tok/s`）**；16 并发 **`698.0 tok/s`（相对 v0 `23.4x`！）** |
| **v6 (番外A)** | `mini_infer/v6_triton_paged_attn.py` | ✅ 已通关 | 手写 Triton Online-Softmax PagedAttention Decode（零 HBM Gather + GQA 零拷贝） | 单层算子 (`B=16,L=1K`) 提速 **`3.96x`**；8×1K 长上下文 Decode **`771.6 tok/s`（`2.34x`）**；单请求冲上 **`209.9 tok/s`（`4.76 ms`）** |
| **v7 (番外B)** | `mini_infer/v7_w4a16_quant.py` | ✅ 已通关 | W4A16 Group-wise INT4 位打包 + 手写 Triton 反量化融合 GEMV + 196 层混合分派 | 线性层压缩 **`3.88x`**，整模常驻显存 **`1145 → 525.5 MB`（直省 `619.6 MB`）**；4 Triton Kernel + CUDA Graph **`190.7 tok/s`** |

---

## 目录结构

```text
mini-infer/
├── README.md                              # 项目总览与全系列 V100 成绩单
├── docs/
│   └── LEARNING_LOG.md                    # 完整学习路线、架构笔记、Profiler 分析与 Code Review 复盘
├── mini_infer/
│   ├── config.py                          # 读取 config.json 的精简 ModelConfig
│   ├── model.py                           # 从 0 手写 Qwen3ForCausalLM（兼容 v0~v5）
│   ├── v0_naive.py                        # v0: 无 KV Cache 基准生成器
│   ├── v1_kv_cache.py                     # v1: StaticKVCache + Prefill/Decode 拆分
│   ├── v2_continuous_batching.py          # v2: BatchedKVCache + Continuous Batching 调度器
│   ├── v3_paged_attention.py              # v3: BlockManager + PagedKVCache + OOM 抢占
│   ├── v4_prefix_caching.py               # v4: PrefixBlockManager + 右下对齐 Suffix Prefill
│   ├── v5_triton_ops.py                   # v5: 手写 Triton Fused RMSNorm & store_kvcache Kernel
│   └── v5_cuda_graph.py                   # v5: CUDAGraphRunner (含哑块防污染) + FastPagedEngine
├── scripts/
│   ├── run_v0.py                          # v0 基准测速与发射开销观察
│   ├── run_v1.py                          # v0 vs v1 短/1K/2K 上下文对比压测
│   ├── run_v2.py                          # v1 串行 vs Static Batching vs Continuous Batching
│   ├── run_v3.py                          # 128 MB 同显存预算下 v2 vs v3 终极对决
│   ├── run_v4.py                          # 2K 共享 System Prompt 的 TTFT 暴跌实验
│   ├── profile_v5.py                      # PyTorch Profiler 剖析 Eager vs CUDA Graph
│   └── run_v5.py                          # 终极速度榜（单请求 TPOT + 16 并发吞吐）
└── tests/
    ├── golden_v0.json                     # v0/HF 黄金对齐基线
    ├── test_v0_correctness.py             # 手写 Qwen3 vs HuggingFace 官方对齐测试
    ├── test_v1_correctness.py             # v1 单元测试 + 端到端对齐
    ├── test_v2_correctness.py             # v2 变长 Mask + 动态插队 + 8 并发端到端对齐
    ├── test_v3_correctness.py             # v3 乱序物理页数值对齐 (1e-7) + 12 并发端到端对齐
    ├── test_v4_correctness.py             # v4 哈希共享/惰性复活/LRU + 后缀掩码 + 6 并发对齐
    ├── test_v5_correctness.py             # v5 Triton 算子 + CUDA Graph 哑行补齐 + 端到端对齐
    ├── test_v6_paged_attn_kernel.py       # v6 跨页边界精度 + 动态 CUDA Graph + 端到端对齐
    └── test_v7_w4a16.py                   # v7 INT4 打包精度 + Triton GEMV + 196 层量化端到端测试
```

---

## 快速复现全部关卡

```bash
# 依赖：PyTorch >= 2.1 (CUDA), Triton >= 3.0, transformers, safetensors, huggingface_hub
python tests/test_v0_correctness.py && python scripts/run_v0.py
python tests/test_v1_correctness.py && python scripts/run_v1.py
python tests/test_v2_correctness.py && python scripts/run_v2.py
python tests/test_v3_correctness.py && python scripts/run_v3.py
python tests/test_v4_correctness.py && python scripts/run_v4.py
python tests/test_v5_correctness.py && python scripts/profile_v5.py && python scripts/run_v5.py
python tests/test_v6_paged_attn_kernel.py && python scripts/run_v6.py
python tests/test_v7_w4a16.py && python scripts/run_v7.py
```

完整学习复盘与技术细节见 [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md)。
