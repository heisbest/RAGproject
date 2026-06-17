#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

// 文本片段：存储正文、章节元数据与嵌入向量
struct Chunk {
    uint64_t id = 0;
    std::string text;
    std::string metadata;
    std::vector<float> embedding;

    void serialize(std::ofstream &out) const;
    static Chunk deserialize(std::ifstream &in);
};
