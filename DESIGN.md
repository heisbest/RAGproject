# 设计说明文档

## 1. 系统概述

本系统实现了一个基于 **llama.cpp C API** 的本地 RAG（Retrieval-Augmented Generation）问答流水线，分为两条主路径：

- **建库路径**：TXT 小说 → 章节感知切分 → 向量嵌入 → 向量数据库持久化
- **问答路径**：用户问题 → 问题嵌入 → Top-K 检索 → 拼接上下文 → ChatML Prompt → 流式生成

所有推理与数据均在本地完成，不依赖云端 API。

## 2. 架构图

```mermaid
flowchart TB
    subgraph CLI["命令行入口 main.cc"]
        ING["--ingest"]
        CHAT["--chat"]
    end

    subgraph App["应用层 MragApp"]
        BG["BackendGuard\nllama_backend_init/free"]
        BKB["buildKnowledgeBase"]
        LOOP["chatLoop"]
    end

    subgraph Doc["文档处理"]
        DP["DocumentProcessor"]
        CH["Chunk"]
    end

    subgraph Model["模型层"]
        LMB["LlamaModelBase"]
        EE["EmbeddingEngine"]
        GE["GenerationEngine"]
    end

    subgraph Store["存储层"]
        VDB["VectorDatabase"]
        DBF["knowledge.db"]
    end

    CFG["AppConfig / config.json"]

    ING --> BKB
    CHAT --> LOOP
    CFG --> App

    BKB --> DP --> CH
    BKB --> EE
    BKB --> VDB --> DBF

    LOOP --> VDB
    LOOP --> EE
    LOOP --> GE

    EE --> LMB
    GE --> LMB
    BG --> LMB
```

### 建库数据流

```
TXT 文件
  → DocumentProcessor::processNovel()   // 切分 + 章节 metadata
  → EmbeddingEngine::generateEmbedding() // 逐块向量化
  → VectorDatabase::addChunk()           // 内存索引
  → VectorDatabase::saveToDisk()         // 二进制持久化
```

### 问答数据流

```
用户输入
  → EmbeddingEngine::generateEmbedding()  // 问题向量
  → VectorDatabase::search(top_k)         // 余弦相似度 Top-K
  → GenerationEngine::generateStream()    // RAG Prompt + 流式生成
  → stdout 流式输出
```

## 3. 模块职责

### 3.1 AppConfig（config.h / config.cc）

| 职责 | 说明 |
|------|------|
| 配置承载 | 定义模型路径、GPU 层数、切分/检索/采样/上下文等字段及默认值 |
| JSON 加载 | `AppConfig::load(path)` 使用 nlohmann/json 解析；文件不存在则静默返回默认配置 |

### 3.2 Chunk（chunk.h / chunk.cc）

| 字段 | 类型 | 说明 |
|------|------|------|
| id | uint64_t | 全局递增 ID |
| text | string | 片段正文 |
| metadata | string | 所属章节名 |
| embedding | vector\<float\> | 嵌入向量（建库时填充） |

提供二进制 `serialize` / `deserialize`，字段顺序：`id → text → metadata → embedding`，长度字段统一为 `uint64_t`。

### 3.3 DocumentProcessor（document.h / document.cc）

- 逐行读取 UTF-8 TXT，去除 `\r`
- 正则识别章节标题（`第…章/节/回/卷` 等）
- 按 `chunk_size` 字节切分，在 UTF-8 字符边界切割
- 块间 `overlap_size` 重叠，切点优先对齐句末标点（。！？等）
- 文件末尾残余文本作为最后一个 Chunk 输出

辅助函数：`nextUtf8Boundary`、`prevUtf8Boundary`、`findSentenceBoundary`。

### 3.4 VectorDatabase（vectorDatabase.h / vectorDatabase.cc）

| 接口 | 说明 |
|------|------|
| addChunk | 插入单个 Chunk |
| search | 余弦相似度 Top-K，最小堆 O(n log k) |
| saveToDisk | 魔数 `0x4D524147` + 版本号 + 块序列化 |
| loadFromDisk | 校验文件头，失败返回 false 并输出错误信息 |

### 3.5 LlamaModelBase（llamamodel.h / llamamodel.cc）

- RAII 管理 `llama_model*` 与 `llama_context*`
- 禁用拷贝，支持移动
- 析构顺序：先 `llama_free(ctx_)`，再 `llama_free_model(model_)`
- 提供 `tokenize()`：两次调用 `llama_tokenize` 获取精确 token 列表

### 3.6 EmbeddingEngine（embeddingengine.h / embeddingengine.cc）

`generateEmbedding(text)` 流程：

1. `sanitizeUtf8` 清理无效 UTF-8
2. `tokenize` 并截断至上下文上限
3. `llama_memory_clear` 清空 KV Cache
4. 构造 batch，仅最后一 token 开启 logits
5. `llama_decode` 推理
6. 优先 `llama_get_embeddings_seq`，失败回退 `llama_get_embeddings`
7. 返回维度为 `llama_model_n_embd` 的 float 向量

### 3.7 GenerationEngine（generationengine.h / generationengine.cc）

`generateStream(query, chunks)` 流程：

1. 清空 KV Cache
2. 将检索片段格式化为 `[章节] 正文` 上下文
3. 组装 ChatML Prompt（system + user + assistant 起始）
4. Prefill：全量 token 入 batch，仅末 token 开 logits
5. 采样链：top_k → top_p → temperature → dist
6. 自回归循环：采样 → EOG 检测 → 流式输出 → 单 token decode
7. 释放 sampler 与 batch

### 3.8 MragApp（mragapp.h / mragapp.cc）

| 设计要点 | 实现 |
|----------|------|
| BackendGuard | 成员列表最前声明，构造/析构包裹 `llama_backend_init` 与 `llama_backend_free` |
| AppConfig 存储 | 按值存储 `config_`，避免悬空引用 |
| buildKnowledgeBase | 切分 → 嵌入 → 入库 → 持久化 |
| chatLoop | 加载库 → 循环读问题 → 检索 → 生成 |

### 3.9 main.cc

- `llama_log_set` 注册空回调，屏蔽底层日志
- 解析 `--ingest` / `--chat`
- 加载 `config.json` 并构造 `MragApp`

## 4. 关键设计决策

### 4.1 RAII 与资源顺序

`MragApp` 中 `BackendGuard` 声明在首位，保证：

1. 构造时先初始化 llama 后端，再加载模型
2. 析构时先释放模型与引擎，最后释放后端

这与 llama.cpp 对全局后端状态的要求一致。

### 4.2 向量数据库文件格式

```
[魔数 0x4D524147][版本 uint32][块数量 uint64][Chunk × N]
```

每个 Chunk 按统一二进制格式序列化，便于跨平台读取（长度字段用 `uint64_t`）。

### 4.3 检索策略

采用暴力线性扫描 + 最小堆维护 Top-K，实现简单、适合作业规模的小说片段数量；未引入 HNSW 等近似索引，换取实现复杂度与可调试性。

### 4.4 Prompt 约束

System 提示词要求模型**仅依据**检索上下文回答，并在无相关信息时固定回复「根据当前片段无法得出答案」，以降低幻觉。

## 5. 类关系（简图）

```
AppConfig
    ↑
DocumentProcessor ──→ Chunk ──→ VectorDatabase
    ↑                      ↑
MragApp ──→ EmbeddingEngine ──→ LlamaModelBase (嵌入模型)
       └──→ GenerationEngine ──→ LlamaModelBase (生成模型)
```

`EmbeddingEngine` 与 `GenerationEngine` 分别持有对两个 `LlamaModelBase` 实例的引用，共享 RAII 生命周期由 `MragApp` 统一管理。

## 6. 错误处理

| 场景 | 行为 |
|------|------|
| 模型文件加载失败 | `LlamaModelBase` 抛出 `std::runtime_error`，携带路径 |
| TXT 无法打开 | `DocumentProcessor` 抛出异常 |
| 数据库魔数/版本不匹配 | `loadFromDisk` 返回 false，stderr 输出原因 |
| Prompt 超出上下文 | `GenerationEngine` 输出警告并跳过本次推理 |
| llama_decode 失败 | 输出错误信息并安全退出当前生成循环 |

## 7. 已知局限性

1. **配置热更新**：运行中修改 `config.json` 不会生效，需重启程序。
2. **JSON 解析范围**：`config.cc` 当前仅覆盖 `models` 字段，其余依赖头文件默认值。
3. **双模型内存占用**：同时加载嵌入与生成模型，低配机器可能 OOM。
4. **无对话历史**：`chatLoop` 每轮独立检索与生成，不保留多轮上下文。
5. **检索质量依赖嵌入模型**：语义相近但字面差异大的问题，检索效果受 bge-small 能力限制。
6. **未做向量归一化持久化校验**：假设嵌入引擎输出与检索端维度一致；维度不匹配时 `search` 抛出异常。

## 8. 可扩展方向（加分项参考）

- 使用 Valgrind 验证无内存泄漏
- 支持运行时切换模型路径（配置文件热加载）
- `--ingest` 支持多个 TXT 一次建库
- 引入 ANN 索引加速大规模检索
- 完善 `config.cc` 对全部 JSON 字段的解析

## 9. 参考

- [llama.cpp C API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h)
- [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
