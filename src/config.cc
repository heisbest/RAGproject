#include "config.h"
#include <fstream>
#include <nlohmann/json.hpp>

// 解析json字段
static void fillFromJson(const nlohmann::json &j, AppConfig &cfg) {
    if (j.contains("models")) {
        auto &m = j["models"];
        if (m.contains("embedding")) cfg.emb_path = m["embedding"].get<std::string>();
        if (m.contains("generation")) cfg.gen_path = m["generation"].get<std::string>();
        if (m.contains("n_gpu_layers")) cfg.n_gpu = m["n_gpu_layers"].get<int>();
    }
    if (j.contains("document")) {
        auto &d = j["document"];
        if (d.contains("chunk_size")) cfg.chunk_sz = d["chunk_size"].get<int>();
        if (d.contains("overlap_size")) cfg.overlap = d["overlap_size"].get<int>();
    }
    if (j.contains("retrieval")) {
        auto &r = j["retrieval"];
        if (r.contains("top_k")) cfg.top_k = r["top_k"].get<int>();
        if (r.contains("min_score")) cfg.min_score = r["min_score"].get<float>();
    }
    if (j.contains("generation")) {
        auto &g = j["generation"];
        if (g.contains("n_ctx")) cfg.gen_ctx = g["n_ctx"].get<int>();
        if (g.contains("n_batch")) cfg.gen_batch = g["n_batch"].get<int>();
        if (g.contains("n_ubatch")) cfg.gen_ubatch = g["n_ubatch"].get<int>();
        if (g.contains("max_output_tokens")) cfg.max_tokens = g["max_output_tokens"].get<int>();
        if (g.contains("temperature")) cfg.temp = g["temperature"].get<float>();
        if (g.contains("top_k")) cfg.samp_topk = g["top_k"].get<int>();
        if (g.contains("top_p")) cfg.samp_topp = g["top_p"].get<float>();
    }
    if (j.contains("embedding")) {
        auto &e = j["embedding"];
        if (e.contains("n_ctx")) cfg.emb_ctx = e["n_ctx"].get<int>();
        if (e.contains("n_batch")) cfg.emb_batch = e["n_batch"].get<int>();
        if (e.contains("n_ubatch")) cfg.emb_ubatch = e["n_ubatch"].get<int>();
    }
}

// 读完整配置
AppConfig AppConfig::load(const std::string &path) {
    AppConfig cfg;
    std::ifstream in(path);
    if (!in.is_open()) return cfg;
    try {
        fillFromJson(nlohmann::json::parse(in), cfg);
    } catch (...) {}
    return cfg;
}

// 热更采样检索
void AppConfig::reloadHot(const std::string &path, AppConfig &cfg) {
    std::ifstream in(path);
    if (!in.is_open()) return;
    try {
        nlohmann::json j = nlohmann::json::parse(in);
        if (j.contains("retrieval")) {
            auto &r = j["retrieval"];
            if (r.contains("top_k")) cfg.top_k = r["top_k"].get<int>();
            if (r.contains("min_score")) cfg.min_score = r["min_score"].get<float>();
        }
        if (j.contains("generation")) {
            auto &g = j["generation"];
            if (g.contains("max_output_tokens")) cfg.max_tokens = g["max_output_tokens"].get<int>();
            if (g.contains("temperature")) cfg.temp = g["temperature"].get<float>();
            if (g.contains("top_k")) cfg.samp_topk = g["top_k"].get<int>();
            if (g.contains("top_p")) cfg.samp_topp = g["top_p"].get<float>();
        }
    } catch (...) {}
}
