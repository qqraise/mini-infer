# mini-infer: 从 0 手写大模型推理引擎

> 不依赖 HuggingFace `AutoModel` / `vLLM` 黑盒，用纯 PyTorch 从 0 搭建现代 LLM 推理引擎，逐关打通 **手写模型前向 → KV Cache → Continuous Batching → PagedAttention → Prefix Caching → CUDA Graph & Triton 算子**，每一关均在 NVIDIA Tesla V100-32GB 上做逐 Token 正确性对齐与真实性能剖析。

- **目标模型**：`Qwen/Qwen3-0.6B`（FP16，28 层、16Q/8KV GQA、QK-Norm、RoPE、SwiGLU、权重共享，与 MiniMind-3 架构同源）
- **测试硬件**：NVIDIA Tesla V100-SXM2-32GB（CUDA 12.1, PyTorch 2.4.1, Triton 3.0.0）

---

## 闯关进度总览

| 关卡 | 模块 | 状态 | 核心能力 | V100 实测结果 |
| :---: | :--- | :---: | :--- | :--- |
| **v0** | `mini_infer/model.py`<br>`mini_infer/v0_naive.py` | ✅ 已通关 | 纯 PyTorch 手写 `Qwen3ForCausalLM` + `safetensors` 直载 + Naive 生成 | 与 HF 官方 `last_cos_sim=0.9999979`，32 步贪心 **100% 逐字对齐**；基准吞吐 `~30 tok/s` |
| **v1** | `mini_infer/v1_kv_cache.py` | ✅ 已通关 | 静态 KV Cache + 拆分 Prefill / Decode | 2K 上下文 Decode TPOT 稳定在 `~33ms`（**2.56x 加速**，峰值显存反省 418 MB） |
| **v2** | `mini_infer/v2_continuous_batching.py` | ✅ 已通关 | `BatchedKVCache` 变长多槽位 + `Scheduler` 迭代级动态插队与回收 | 16 条长短混合并发：**`129.8 tok/s`（vs v1 `4.19x`，vs Static Batching `1.82x`）** |
| **v3** | `mini_infer/v3_paged_attention.py` | ✅ 已通关 | `BlockManager` 分页显存池 + `write_kv` + 乱序物理块 Attention + OOM 抢占 | 128 MB 同显存预算：KV 利用率 **`6.0% → 95.7%`**，吞吐 **`25.4 → 228.9 tok/s`（9.00x）** |
| **v4** | `mini_infer/v4_prefix_caching.py` | 🚧 进行中 | 滚雪球块哈希 + 惰性 LRU 缓存复用 + 右下对齐后缀 Prefill 因果掩码 | 骨架与 2K 共享前缀 TTFT 压测已就绪，待填 4 个 `TODO` |
| **v5** | *Planned* | ⏳ 待开启 | CUDA Graph 消除 ~33ms Python 发射开销 + 手写 Triton 融合算子 + Profiling | 目标：打破单步 33ms 发射天花板 |

---

## 目录结构

```text
mini-infer/
├── README.md                              # 项目总览与实测成绩单
├── docs/
│   └── LEARNING_LOG.md                    # 完整学习路线、架构笔记、踩坑复盘与代码审查总结
├── mini_infer/
│   ├── config.py                          # 读取 config.json 的精简 ModelConfig
│   ├── model.py                           # 从 0 手写 Qwen3ForCausalLM（兼容 v0~v4）
│   ├── v0_naive.py                        # v0: 无 KV Cache 基准生成器
│   ├── v1_kv_cache.py                     # v1: StaticKVCache + Prefill/Decode 拆分
│   ├── v2_continuous_batching.py          # v2: BatchedKVCache + Continuous Batching 调度器
│   ├── v3_paged_attention.py              # v3: BlockManager + PagedKVCache + OOM 抢占
│   └── v4_prefix_caching.py               # v4: PrefixBlockManager + Suffix Prefill（TODO 练手版）
├── scripts/
│   ├── run_v0.py                          # v0 基准测速与短序列发射开销观察
│   ├── run_v1.py                          # v0 vs v1 短/1K/2K 上下文对比压测
│   ├── run_v2.py                          # v1 串行 vs Static Batching vs Continuous Batching
│   ├── run_v3.py                          # 128 MB 同显存预算下 v2 vs v3 终极对决
│   └── run_v4.py                          # 2K 共享 System Prompt 的 TTFT 暴跌实验
└── tests/
    ├── golden_v0.json                     # v0/HF 黄金对齐基线
    ├── test_v0_correctness.py             # 手写 Qwen3 vs HuggingFace 官方对齐测试
    ├── test_v1_correctness.py             # v1 单元测试 + 端到端对齐
    ├── test_v2_correctness.py             # v2 变长 Mask + 动态插队 + 8 并发端到端对齐
    ├── test_v3_correctness.py             # v3 乱序物理页数值对齐 (1e-7) + 12 并发端到端对齐
    └── test_v4_correctness.py             # v4 哈希共享/惰性复活/LRU + 后缀掩码 + 6 并发对齐
```

---

## 快速运行

```bash
# 安装依赖（需要 PyTorch >= 2.1, transformers, safetensors, huggingface_hub）
# 模型会自动从 HuggingFace 下载 Qwen/Qwen3-0.6B（或在环境变量设置 MINI_INFER_MODEL）

# v0 验收 & 测速
python tests/test_v0_correctness.py
python scripts/run_v0.py

# v1 验收 & 1K/2K 长上下文对比
python tests/test_v1_correctness.py
python scripts/run_v1.py

# v2 验收 & 16 并发吞吐对比
python tests/test_v2_correctness.py
python scripts/run_v2.py

# v3 验收 & 128 MB 同显存预算对比
python tests/test_v3_correctness.py
python scripts/run_v3.py

# v4（完成 mini_infer/v4_prefix_caching.py 中的 TODO 1~4 后运行）
python tests/test_v4_correctness.py
python scripts/run_v4.py
```

详细学习笔记与每关深度复盘请见 [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md)。
