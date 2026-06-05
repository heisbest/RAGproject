#include "mragapp.h"

#include "llama.h"
#include <iostream>
#include <stdexcept>

MragApp::BackendGuard::BackendGuard()
{
    llama_backend_init();
    ggml_backend_load_all();
}

MragApp::BackendGuard::~BackendGuard()
{
    llama_backend_free();
}

MragApp::MragApp(const AppConfig& config)
    : config_(config),
      emb_model_(config.emb_model_path, config.emb_n_ctx, 4),
      gen_model_(config.gen_model_path, config.gen_n_ctx, 4),
      emb_engine_(emb_model_),
      gen_engine_(gen_model_)
{
}

// 切分文档、逐块嵌入并持久化向量数据库
void MragApp::buildKnowledgeBase(const std::string& txt, const std::string& db)
{
    DocumentProcessor processor(config_);
    auto chunks = processor.processNovel(txt);
    if (chunks.empty()) {
        throw std::runtime_error("文档切分结果为空: " + txt);
    }

    VectorDatabase vdb;
    for (size_t i = 0; i < chunks.size(); ++i) {
        std::cout << "嵌入进度: " << (i + 1) << "/" << chunks.size() << std::endl;
        chunks[i].embedding = emb_engine_.generateEmbedding(chunks[i].text);
        vdb.addChunk(chunks[i]);
    }

    vdb.saveToDisk(db);
    std::cout << "知识库已保存至: " << db << "（共 " << chunks.size() << " 个片段）" << std::endl;
}

// 加载数据库并进入多轮问答循环
void MragApp::chatLoop(const std::string& db)
{
    VectorDatabase vdb;
    if (!vdb.loadFromDisk(db)) {
        throw std::runtime_error("无法加载数据库: " + db);
    }

    std::cout << "RAG 问答已启动，输入 quit 或 exit 退出" << std::endl;
    while (true) {
        std::cout << "> " << std::flush;
        std::string query;
        if (!std::getline(std::cin, query)) {
            break;
        }
        if (query.empty()) {
            continue;
        }
        if (query == "quit" || query == "exit") {
            break;
        }

        auto query_emb = emb_engine_.generateEmbedding(query);
        auto results = vdb.search(query_emb, static_cast<size_t>(config_.top_k));
        if (results.empty()) {
            std::cout << "（未检索到相关片段）" << std::endl;
        }
        gen_engine_.generateStream(query, results);
        std::cout << std::endl;
    }
}
