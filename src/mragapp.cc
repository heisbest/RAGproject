#include "mragapp.h"
#include <iomanip>
#include <iostream>
#include <set>

// 构造
MragApp::MragApp(AppConfig cfg, std::string cfg_path)
    : cfg_(std::move(cfg)), cfg_path_(std::move(cfg_path)), emb_(cfg_), gen_(cfg_) {}

// 打印出处
void MragApp::showHits(const std::vector<RankHit> &hits) {
    if (hits.empty()) { std::cout << "（没检索到相关片段）\n"; return; }
    std::cout << "--- 检索出处 ---\n";
    std::set<std::string> seen;
    for (size_t i = 0; i < hits.size(); ++i) {
        std::cout << "[" << (i+1) << "] " << hits[i].chunk.metadata
                  << "  相似度:" << std::fixed << std::setprecision(3) << hits[i].score << "\n";
        seen.insert(hits[i].chunk.metadata);
    }
    std::cout << "涉及章节: ";
    bool first = true;
    for (auto &c : seen) {
        if (!first) std::cout << "、";
        std::cout << c; first = false;
    }
    std::cout << "\n--- 回答 ---\n";
}

// 建库
void MragApp::buildKnowledgeBase(const std::string &txt, const std::string &db) {
    DocumentProcessor dp(cfg_);
    std::vector<Chunk> list = dp.processNovel(txt);
    std::cout << "切了 " << list.size() << " 块，开始embed\n";
    VectorDatabase vdb;
    for (size_t i = 0; i < list.size(); ++i) {
        list[i].embedding = emb_.embed(list[i].text);
        vdb.insert(list[i]);
        if ((i+1) % 10 == 0 || i+1 == list.size())
            std::cout << "进度 " << (i+1) << "/" << list.size() << "\n";
    }
    if (!vdb.saveToDisk(db)) throw std::runtime_error("存盘失败:" + db);
    std::cout << "库写到 " << db << "\n";
}

// 问答循环
void MragApp::chatLoop(const std::string &db) {
    VectorDatabase vdb;
    if (!vdb.loadFromDisk(db)) throw std::runtime_error("读库失败:" + db);
    std::cout << "库里有 " << vdb.size() << " 块。改config.json可热更参数。空行退出\n";
    std::string q;
    while (true) {
        std::cout << "\n问> ";
        if (!std::getline(std::cin, q) || q.empty()) break;
        AppConfig::reloadHot(cfg_path_, cfg_);
        gen_.applyHot(cfg_);
        auto qv = emb_.embed(q);
        auto hits = vdb.search(qv, cfg_.top_k, cfg_.min_score);
        showHits(hits);
        if (hits.empty()) {
            std::cout << "根据当前片段无法得出答案（检索分数过低，可调低 retrieval.min_score 或增大 top_k）\n";
            continue;
        }
        gen_.gen(q, hits);
    }
}
