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

### ✅ 第 5 关 `v4`：Prefix Caching 前缀缓存复用
- **核心设计（对标 vLLM APC / SGLang RadixAttention）**：
  - 滚雪球块哈希 `h_i = hash((h_{i-1}, tuple(block_tokens)))`，仅对满块注册；
  - 整块边界保护：最多命中 `(prompt_len - 1) // block_size` 块，保证至少留出 1 个未命中 token 送入模型计算首字 logits；
  - **惰性 LRU 缓存保留**：请求结束 `free()` 时将 `ref_count == 0` 的块放回 `free_blocks` 队尾，**绝不删除 `hash_to_block`**，后续请求可直接从 `free_blocks` 复活复用；
  - **右下对齐后缀因果掩码（`k_pos <= q_pos`）**：彻底解决 `L_q < L_k` 时 SDPA `is_causal=True` 左上对齐算错的问题（同时也是 Chunked Prefill 的核心数学公式）。
- **验收与 V100 2K 共享前缀 TTFT 实测**：
  - 单元测试：Suffix Prefill 与全量 Prefill 最大误差 **`2.38e-07`**；6 条共享长 System Prompt 请求 **6/6 逐字对齐 `v1`**，物理块 0 泄漏。
  - 2K 共享前缀（`2048` 公共前缀 + `~15` 独立问题）：热请求 `#1~#9` 平均 TTFT 从 **`84.50 ms` → `40.50 ms`（`2.09x` 加速）**，命中率 **99.3%**，剩余物理块 `256/256`。

---

### ✅ 第 6 关 `v5`：Triton 融合算子 + CUDA Graph + PyTorch Profiler（压轴终局）
- **核心实现**：
  1. **手写 Triton Fused RMSNorm (`_rms_norm_kernel`)**：将模型 113 次 RMSNorm（LayerNorm + QK-Norm + Final Norm）从每次 5~6 个零碎 PyTorch 小算子融合为单次片上 SRAM 读写。实测单次耗时 **`105.5 us → 42.2 us`（`2.50x`）**。
  2. **手写 Triton `store_kvcache` (`_store_kvcache_kernel`)**：对标 vLLM `reshape_and_cache`，单 Kernel 合并写入 K/V 分页物理池，与 PyTorch 逐 Bit 0 误差（`0.00e+00`）。
  3. **CUDA Graph 捕获与重放 (`CUDAGraphRunner`)**：为 `(1, 2, 4, 8, 16)` 分配静态 GPU 输入缓冲 → 侧流 Warmup 3 次 → `torch.cuda.graph` 录制完整 28 层 Decode 图；预留最后 1 个物理块作为哑行垃圾桶 `dummy_slot`，保证非整桶（如 `bs=3→4`）补齐重放绝不污染真实 Block 0！
- **PyTorch Profiler 铁证（16 步 Decode 合计）**：

| Profiler 指标 | Before (`Eager PyTorch`) | After (`v5: Triton + CUDA Graph`) | 变化 |
| :--- | ---: | ---: | :---: |
| **`cudaLaunchKernel` 次数** | **31,200 次**（1,950 次/步） | **64 次**（+ 16 次 `cudaGraphLaunch`） | **砍掉 99.8%！** |
| **CPU 总耗时** | **824.58 ms**（51.54 ms/step） | **124.07 ms**（7.75 ms/step） | **降低 6.65x** |
| **GPU 实际计算耗时** | 117.60 ms（7.35 ms/step） | **111.12 ms**（6.94 ms/step） | **CPU 与 GPU 彻底齐平** |

- **终极速度天梯榜（V100-32GB, `Qwen3-0.6B` FP16）**：

| 配置 | 单请求 Decode TPOT | 单请求速度 | 16 并发总吞吐 | 相对 `v0` 累计吞吐 |
| :--- | ---: | ---: | ---: | :---: |
| `v0` Naive (`bs=1`) | 33.54 ms | 29.8 tok/s | 29.8 tok/s | 1.0x |
| `v4` Eager Paged + Prefix | 37.85 ms | 26.4 tok/s | 355.7 tok/s | 11.9x |
| `v4` + Triton 融合算子 | 34.50 ms | 29.0 tok/s | 388.9 tok/s | 13.1x |
| **`v5` + Triton + CUDA Graph** | **6.87 ms** | **140.8 tok/s** | **698.0 tok/s** | **23.4x** |

---

### ✅ 番外篇 A `v6`：手写 Triton Online-Softmax PagedAttention Decode Kernel
- **解决的终极痛点**：在 `v5` 中，每次 Decode 仍需 `k_pool[block_tables]`（整块 HBM 拷贝）+ `repeat_kv`（GQA 显存再翻倍），8×1K 场景下 28 层每步多搬运超过 `1.5 GB` 冗余 HBM 流量。
- **核心实现**：
  - `grid = (B, num_heads)`，通过 `kv_head_idx = q_head_idx // n_rep` 直接做 **GQA 零拷贝映射**；
  - 查页表把 `[16, 128]` 物理页直接载入片上 SRAM，用 FlashAttention 风格的 **Online Softmax（`m_i / l_i / acc`）** 就地归约；
  - 循环边界 `tl.cdiv(ctx_len, BLOCK_SIZE)` 运行在 GPU 内部，**100% 兼容 CUDA Graph 动态长度重放**。
- **V100 实测成绩**：
  - 跨边界乱序测试（`L = 1, 15, 16, 17, 63, 128, 255, 512`）：`max_abs_diff = 2.44e-04`，5/5 端到端与 `v1` 100% 逐字对齐；
  - 单层算子微基准（`B=16, L=1024`）：`1056.3 us → 266.7 us`（**单算子加速 `3.96x`**）；
  - 8×1K 长上下文 Batched Decode（均开启 CUDA Graph + Triton RMSNorm/StoreKV）：**`329.8 tok/s → 771.6 tok/s`（端到端再加速 `2.34x`！）**。

---

### ✅ 番外篇 B `v7`：W4A16 Group-wise INT4 权重量化 + 手写 Triton 反量化融合 GEMV Kernel
- **核心设计（对标 AWQ / Marlin / llama.cpp）**：
  - **Group-wise 对称 INT4 打包（`group_size=128`）**：量化到 `[-7, +7]` 加偏置 `+8` 映射为 `[1, 15]`，将相邻 2 个权重打包进 1 个 `uint8`（低 4 位存偶数、高 4 位存奇数），线性层体积压缩 **`3.88x`**（`6.00 MB → 1.55 MB`），重构余弦相似度 `0.993198`。
  - **Triton 寄存器内解包反量化融合 GEMV (`_w4a16_gemv_kernel`)**：每次外循环恰好处理 1 个量化分组（`128` 权重 = `64` 字节 = 仅读 1 次 `scale`），在片上寄存器就地解包乘加，绝不把反量化后的 FP16 权重写回 HBM，且 **100% 兼容 CUDA Graph**。
  - **Decode / Prefill 混合分派 (`W4A16Linear`)**：小 Batch（`M <= 8`，访存受限）走手写 Triton W4A16 GEMV；大 Batch（`M > 8`，算力受限）反量化为 FP16 调 cuBLAS Tensor Core `F.linear`；替换全部 **196 个 Transformer 线性层**（保留 `embed_tokens / lm_head` 为 FP16 保护输出质量）。
- **V100 实测数据与硬件架构复盘**：
  - 模型常驻显存：**`1145.0 MB → 525.5 MB`（直省 `619.6 MB`，整模压缩 `2.18x`）**，其中 `~297 MB` 为保留 FP16 的 `151936 × 1024` 词表层，196 个线性层合计仅占 `~228 MB`；
  - 端到端单请求 Decode（4 个手写 Triton Kernel + CUDA Graph）：FP16 `v6` 达到 **`4.76 ms (209.9 tok/s)`**，W4A16 `v7` 达到 **`5.24 ms (190.7 tok/s)`**，中文回答流畅准确；
  - **关键系统洞见**：在 `0.6B` 小模型（单层仅 `6 MB`，V100 900 GB/s 带宽仅需 `~6.7 us`）上，教学版逐字节 `uint8` 加载 + 寄存器解包 ALU 指令开销略高于 cuBLAS 手调 Volta 汇编；而在 **7B / 32B / 70B** 大模型（单层 `100+ MB` 完全受限 HBM 带宽）结合 128-bit `uint32` 向量化打包加载（如 Marlin）时，W4A16 会同时带来 **~3.5x 显存压缩 + 2.5x~3.5x Decode 加速**。

---

## 三、全系列大满贯总结（`v0 → v7`）
- **4 个手写 Triton GPU Kernel**：`RMSNorm`（`2.50x`）、`store_kvcache`（`0` 误差）、`Online-Softmax PagedAttention`（`3.96x` 单算子 / `2.34x` 8×1K Decode）、`W4A16 Dequant-GEMV`（`3.88x` 权重压缩）。
- **端到端极限成绩（`Qwen3-0.6B` FP16/INT4 on Tesla V100-32GB）**：
  - 单请求速度：**`29.8 tok/s`（`v0`）→ `209.9 tok/s`（`v6`，`7.0x` 延迟压缩！）**
  - 多并发吞吐：**`29.8 tok/s`（`v0`）→ `698.0 tok/s`（`v5` 16 并发，`23.4x`）/ `771.6 tok/s`（`v6` 8×1K 长上下文！）**
  - 模型常驻显存：**`1145 MB`（FP16）→ `525.5 MB`（`v7` W4A16，省 `619.6 MB`！）**
