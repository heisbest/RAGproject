#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

struct Chunk
{
    uint64_t id;
    std::string text;
    std::string metadata;
    std::vector<float> embedding;
    void serialize(std::ofstream& out) const;
    static Chunk deserialize(std::ifstream& in);
};