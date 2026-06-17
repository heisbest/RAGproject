# MRAG — 基于 llama.cpp 的本地 RAG 问答系统

在本地完成文档切分、向量嵌入、相似度检索与大模型生成，无需将私有数据上传至云端。

## 依赖安装

推荐环境：**Ubuntu 22.04 / 24.04，x86-64**

```bash
sudo apt update
sudo apt install -y build-essential cmake git
```

本项目通过 CMake 集成 [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [nlohmann/json](https://github.com/nlohmann/json)（header-only，已随 llama.cpp 提供）。

## 模型下载

在项目根目录创建 `models/` 并放入以下 GGUF 模型：

| 用途 | 推荐模型 | 放置路径 |
|------|----------|----------|
| 文本嵌入 | [bge-small-zh-v1.5-f16.gguf](https://huggingface.co/ggml-org/bge-small-zh-v1.5-GGUF) | `./models/bge-small-zh-v1.5-f16.gguf` |
| 文本生成 | [qwen2.5-1.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | `./models/qwen2.5-1.5b-instruct-q4_k_m.gguf` |

也可从 [ModelScope](https://www.modelscope.cn/) 搜索同名 GGUF 模型。路径可在 `config.json` 中修改。

## 编译

```bash
mkdir -p build && cd build
cmake ..
cmake --build . -j$(nproc)
```

编译成功后，可执行文件位于 `build/mrag`。

## 运行示例

### 1. 离线建库（只需执行一次）

```bash
./mrag --ingest /path/to/novel.txt ./knowledge.db
```

程序会：读取 TXT → 按章节切分 → 生成嵌入 → 写入二进制向量库。

### 2. 在线问答

```bash
./mrag --chat /knowledge.db
```

进入交互循环后输入问题，空行退出。程序会检索 Top-K 片段并流式输出回答。

## 配置文件

根目录 `config.json` 可调整模型路径、GPU 层数、切分大小、检索 Top-K、采样参数等。若文件不存在或字段缺失，将使用代码中的默认值。

## 目录结构

```
projectRAG/
├── CMakeLists.txt
├── README.md
├── DESIGN.md
├── config.json
├── models/          # 自行下载模型
└── src/
    ├── main.cc
    ├── config.h / config.cc
    ├── chunk.h / chunk.cc
    ├── document.h / document.cc
    ├── vectorDatabase.h / vectorDatabase.cc
    ├── llamamodel.h / llamamodel.cc
    ├── embeddingengine.h / embeddingengine.cc
    ├── generationengine.h / generationengine.cc
    └── mragapp.h / mragapp.cc
```

## 已知问题与局限性

1. **双模型内存占用**：同时加载嵌入与生成模型，低配机器可能出现 OOM，可考虑换更小模型或降低 `n_gpu_layers`。
2. **无多轮对话历史**：每轮问答独立检索与生成，不保留上下文。
3. **配置热更新**：运行中修改 `config.json` 不会生效，需重启程序。
4. **检索为线性扫描**：使用最小堆维护 Top-K（O(n log k)），适合作业规模；大规模数据需 ANN 索引。
5. **平台要求**：官方要求在 Linux x86-64 下编译运行；Windows 下建议使用 WSL2。

更详细的设计说明见 [DESIGN.md](./DESIGN.md)。

## 参考

- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
