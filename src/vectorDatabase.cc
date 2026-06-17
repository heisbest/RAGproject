#include "vectorDatabase.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
// 插入单条
void VectorDatabase::insert(const Chunk &c) {
    data_.push_back(c);
}

// 批量插入
void VectorDatabase::insert(const std::vector<Chunk> &list) {
    data_.insert(data_.end(), list.begin(), list.end());
}

// 算余弦
float VectorDatabase::cosSim(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty()) throw std::runtime_error("向量维度不对");
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na <= 0 || nb <= 0) return 0.f;
    return (float)(dot / (std::sqrt(na) * std::sqrt(nb)));
}

// topk检索
std::vector<RankHit> VectorDatabase::search(const std::vector<float> &q, int k, float min_score) const {
    std::vector<RankHit> out;
    if (k <= 0 || data_.empty()) return out;
    struct Node { float s; size_t idx; };
    auto cmp = [](const Node &a, const Node &b) { return a.s > b.s; };
    std::priority_queue<Node, std::vector<Node>, decltype(cmp)> heap(cmp);
    for (size_t i = 0; i < data_.size(); ++i) {
        float s = cosSim(q, data_[i].embedding);
        if (s < min_score) continue;
        if ((int)heap.size() < k) heap.push({s, i});
        else if (s > heap.top().s) { heap.pop(); heap.push({s, i}); }
    }
    std::vector<Node> tmp;
    while (!heap.empty()) { tmp.push_back(heap.top()); heap.pop(); }
    std::sort(tmp.begin(), tmp.end(), [](const Node &a, const Node &b) { return a.s > b.s; });
    out.reserve(tmp.size());
    for (auto &n : tmp) out.push_back({n.s, data_[n.idx]});
    return out;
}

// 写盘
bool VectorDatabase::saveToDisk(const std::string &path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) { std::cerr << "写库失败:" << path << std::endl; return false; }
    out.write((char*)&MAGIC, 4);
    out.write((char*)&VER, 4);
    uint64_t n = data_.size();
    out.write((char*)&n, 8);
    for (auto &c : data_) c.serialize(out);
    return (bool)out;
}

// 读盘
bool VectorDatabase::loadFromDisk(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "开库失败:" << path << std::endl; return false; }
    uint32_t magic = 0, ver = 0;
    in.read((char*)&magic, 4);
    in.read((char*)&ver, 4);
    if (!in || magic != MAGIC) { std::cerr << "魔数不对" << std::endl; return false; }
    if (ver != VER) { std::cerr << "版本不对" << std::endl; return false; }
    uint64_t n = 0;
    in.read((char*)&n, 8);
    if (!in) return false;
    data_.clear();
    data_.reserve((size_t)n);
    try {
        for (uint64_t i = 0; i < n; ++i) data_.push_back(Chunk::deserialize(in));
    } catch (std::exception &e) {
        std::cerr << "反序列化失败:" << e.what() << std::endl;
        data_.clear();
        return false;
    }
    return true;
}
