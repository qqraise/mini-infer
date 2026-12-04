# LLM 推理引擎从 0 到 1 学习记录与复盘（Learning Log）

> 本文档整理了从调研 MiniMind 模型架构、梳理 AI 推理优化路线，到在 Tesla V100-32GB 上逐关手写 `mini-infer`（v0 → v4）的全部核心知识点、实测数据与 Code Review 复盘。

---

## 一、缘起：从 MiniMind-3 到 AI 推理工程

### 1. MiniMind-3 架构精髓（对齐 Qwen3 / Qwen3-MoE）
MiniMind 的核心学习价值在于“彻底去黑盒”——全链路原生 PyTorch 从零实现：
- **核心架构**：`RMSNorm`（Pre-Norm）+ `GQA`（分组查询注意力）+ `QK-Norm`（稳定注意力分数）+ `RoPE + YaRN`（32K 长文本外推）+ `SwiGLU` / `Sparse MoE`（Router Top-K + `aux_loss`）+ 权重共享的 `LM Head`。
- **完整生命周期**：Tokenizer (BPE + ByteLevel) → Pretrain → SFT（含 `<think>` 思考链与 `<tool_call>`）→ LoRA → DPO / 白盒蒸馏 → RLAIF (PPO / GRPO / CISPO) → Agentic RL。
- **学习定位评估**：作为掌握原理和手写代码的教具性价比极高；但若要深入工业级大规模推理优化，核心战场在于推理引擎的系统调度、显存虚拟化与底层算子。

### 2. AI 推理的核心心智模型（Prefill vs Decode）
| 阶段 | 行为 | 硬件瓶颈 | 关键指标 | 核心优化方向 |
| :--- | :--- | :--- | :--- | :--- |
| **Prefill** | 一次性并行算完整个 Prompt | **Compute-bound**（计算受限） | **TTFT**（首字延迟） | FlashAttention、Prefix Caching、Chunked Prefill、算子融合 |
| **Decode** | 每次只算 1 个新 Token | **Memory-bandwidth-bound**（显存带宽受限） | **TPOT / ITL**、**吞吐** | KV Cache、Continuous Batching、PagedAttention、量化、投机采样、CUDA Graph |

> **本质**：Decode 阶段每吐 1 个字都要把整份权重和历史 KV Cache 从 HBM 搬运一次，搬数据比算数据慢得多。因此推理优化围绕两大主线：**少搬数据**（缓存/复用/压缩）+ **一次多算几个请求喂饱算力**（动态批处理/分页提高并发）。

---

## 二、实战闯关复盘（Target: `Qwen/Qwen3-0.6B`, FP16, Tesla V100-32GB）

> **硬件注意点**：Tesla V100 为 Volta（SM70）架构，原生支持 FP16、CUDA Graph、Triton，但不支持 BF16 Tensor Core 与 FlashAttention-2；全流程统一使用 **FP16 + float32 RMSNorm + PyTorch SDPA**。

---

### ✅ 第 1 关 `v0`：纯手写 Qwen3 前向 + Naive 自回归基准
- **实现内容**：
  - 不调用 `AutoModelForCausalLM`，直接用 `safetensors` 将 `Qwen/Qwen3-0.6B` 的 311 个权重装载进手写的 `Qwen3ForCausalLM`。
  - 实现 `NaiveGenerator`（无 KV Cache，每步重算全序列）。
- **验收结果**：
  - 与 HuggingFace 官方模型对比：`last_cos_sim = 0.9999979`，32 步贪心解码 **100% 逐 Token 一致**（生成黄金基线 `tests/golden_v0.json`）。
  - 单请求基准：TTFT `32.46 ms`，TPOT `33.54 ms/tok`，吞吐 `29.77 tok/s`，峰值显存 `1193.2 MB`。
- **关键实测洞见**：
  - 序列长度从 30 增长到 285 时，单步耗时始终卡在 `~33 ms` 未明显上涨。原因在于 28 层模型每步由 Python 发射 400+ 个小 CUDA Kernel，在短序列下 **CPU 发射开销（Kernel Launch Overhead）+ 1.2GB 权重访存**占主导。

---

### ✅ 第 2 关 `v1`：静态 KV Cache + 拆分 Prefill / Decode
- **实现内容**：
  - `StaticKVCache`：预分配 `[num_layers, B, num_kv_heads, max_seq_len, head_dim]`，原地写入 `[start_pos : end_pos]` 并零拷贝切片返回 `[:end_pos]`。
  - `Qwen3Attention`：在 QK-Norm 与 RoPE 之后写入 KV Cache；区分 Prefill（`is_causal=True`）与 Decode（`is_causal=False`，防止 SDPA 把下三角对齐左上角误遮历史 KV）。
  - `KVCacheGenerator`：拆分为一次性 Prefill + 每次仅输入 `[1, 1]` 与绝对 `position_ids = [[cur_pos]]` 的 Decode 循环。
- **V100 实测对比（Gen = 128 tokens）**：

| 上下文长度 | `v0 Naive` TPOT | `v1 KV Cache` TPOT | 加速比 | 峰值显存变化 |
| :--- | ---: | ---: | :---: | :--- |
| 短上下文 (10) | 33.04 ms | **32.93 ms** | 1.00x | 1225 → 1163 MB |
| 长上下文 (1K) | 42.42 ms | **32.76 ms** | **1.30x** | 1815 → 1576 MB |
| 长上下文 (2K) | 84.57 ms | **33.05 ms** | **2.56x** | 2410 → 1993 MB（省 418 MB） |

- **踩坑与工程收获**：
  1. `v1` 成功把 Decode 单步耗时锁死在 $O(1)$ 常数级（`~33 ms`）；长上下文下因避免了每步重算巨大的 `[1, L, 151936]` 中间激活和 logits，峰值显存反而更低。
  2. **FP16 浮点非结合律现象**：无模板短文本长生成时，第 24 步出现 `v0`（批 GEMM）与 `v1`（Decode GEMV）因累加顺序微小舍入差导致近乎打平的候选 token 翻盘；1K/2K 场景则 128/128 全部一致。

---

### ✅ 第 3 关 `v2`：Continuous Batching 动态批处理调度器
- **实现内容**：
  - `BatchedKVCache`：按 `slot_ids` 和变长 `positions` 向量化写入，并构造 `[B, 1, 1, max_kv_len]` 布尔 `attn_mask` 屏蔽短序列的无效槽位。
  - `Scheduler`：实现 Prefill-First 迭代级调度，序列命中 EOS 或达到 `max_new_tokens` 后**立刻回收 `slot_id`**，下一拍新请求无缝插队。
  - `ContinuousBatchEngine`：打包所有 `running` 序列做单次 `[B, 1]` GPU 并行 Decode。
- **V100 实测对比（16 条长短混合请求，单条 16~192 tokens，总计 1100 tokens）**：

| 调度模式 | 总耗时 | 有效吞吐 | 相对 `v1` 加速 |
| :--- | ---: | ---: | :---: |
| `v1` 串行 (`bs=1`) | 35.52 s | 31.0 tok/s | 1.00x |
| Static Batching (`bs=8`) | 15.39 s | 71.5 tok/s | 2.31x |
| **`v2` Continuous Batching (`bs=8`)** | **8.47 s** | **129.8 tok/s** | **4.19x**（vs Static 再快 **1.82x**） |

- **验收 & Code Review 收获**：
  - 8 条变长并发测试 **8/8 100% 逐字对齐 `v1`**。
  - 发现了隐藏的 **`.item()` 同步开销**（每层调用 `positions.max().item()` 导致 28 次 GPU→CPU 强制同步），在 `v3` 中彻底改为 CPU 侧预计算元数据 + 单次 `.argmax(dim=-1).tolist()` 同步。

---

### ✅ 第 4 关 `v3`：PagedAttention 分页 KV Cache 显存池
- **核心设计（对齐 vLLM）**：
  - 物理显存池布局：`[num_layers, num_blocks, block_size, num_kv_heads, head_dim]`。
  - 展平后 Prefill 与 Decode 统一用一条公式映射到物理槽位：
    `slot = block_table[pos // block_size] * block_size + (pos % block_size)`。
  - `BlockManager`：按需分页分配、跨 `block_size` 边界动态扩容、带 `ref_counts` 的物理页回收；`PagedScheduler` 内置显存不足时的 **OOM 抢占（Preemption）** 机制。
- **验收结果**：
  - Test 1（分页/扩容/回收）：PASS
  - Test 2（物理页故意乱序 `[7, 2, 5]` / `[9, 1]`）：与连续 Attention 最大绝对误差仅 **`1.19e-07`**。
  - Test 3（紧凑池 12 并发端到端对齐 `v1`）：**12/12 100% 逐字对齐，物理块 0 泄漏**。
- **V100 128 MB 同显存预算大比拼（24 条请求，平均总长 61.2 tokens，`max_seq_len=1024`）**：

| 引擎（同 128 MB KV 预算） | KV 显存利用率 | 总耗时 | 有效吞吐 | 加速比 |
| :--- | ---: | ---: | ---: | :---: |
| `v2` Static Slot (`bs=1`) | 6.0% | 36.80 s | 25.4 tok/s | 1.00x |
| **`v3` PagedAttention (`bs<=16`)** | **95.7%** | **4.09 s** | **228.9 tok/s** | **9.00x** |

---

### 🚧 第 5 关 `v4`：Prefix Caching 前缀缓存复用（当前进度）
- 已完成骨架搭建（`mini_infer/v4_prefix_caching.py`）、`model.py` 后缀 Prefill 钩子、3 项验收测试与 2K 共享前缀 TTFT 压测脚本。
- 待完成的 4 个核心 `TODO`：
  1. `compute_block_hash` & `PrefixBlockManager.allocate_for_prefill`（滚雪球哈希、满块复用/复活、整块边界留 1 token 算 logits、LRU 淘汰清理旧哈希）
  2. `PrefixBlockManager.free`（惰性回收：归还到 `free_blocks` 队尾但保留 `hash_to_block`）
  3. `PrefixPagedKVCache.paged_prefill_attention`（**右下对齐因果掩码 `k_pos <= q_pos`**，同时也是 Chunked Prefill 的核心数学公式）
  4. `PrefixCacheEngine._build_prefill_context` & `step`（跳过已缓存前缀，仅对未命中后缀执行 Suffix Prefill）

---

### ⏳ 第 6 关 `v5`（下一步规划）
- **CUDA Graph**：捕获常见 Decode Batch Size 的计算图，直接击穿当前 `~33 ms` 的 Python Kernel Launch Overhead 天花板。
- **Triton 算子**：手写 `fused_rms_norm` 与 `paged_attention_decode` Kernel，消除纯 PyTorch `k_pool[block_tables]` 的中间显存拷贝。
- **Profiling**：用 PyTorch Profiler / Nsight Systems 对比优化前后 GPU Timeline。
