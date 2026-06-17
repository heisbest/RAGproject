#pragma once

#include <string>

struct AppConfig {
    std::string emb_path = "./models/bge-small-zh-v1.5-f16.gguf";
    std::string gen_path = "./models/qwen2.5-1.5b-instruct-q4_k_m.gguf";
    int n_gpu = 99;

    int chunk_sz = 500;
    int overlap = 50;

    int top_k = 5;
    float min_score = 0.25f;

    int gen_ctx = 4096;
    int gen_batch = 4096;
    int gen_ubatch = 512;
    int max_tokens = 1024;
    float temp = 0.35f;
    int samp_topk = 30;
    float samp_topp = 0.85f;

    int emb_ctx = 512;
    int emb_batch = 512;
    int emb_ubatch = 512;

    static AppConfig load(const std::string &path);
    static void reloadHot(const std::string &path, AppConfig &cfg);
};
