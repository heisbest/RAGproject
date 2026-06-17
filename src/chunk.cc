#include "chunk.h"
#include <stdexcept>

namespace {
// 写字符串
void wrStr(std::ofstream &o, const std::string &s) {
    uint64_t n = s.size();
    o.write((char*)&n, 8);
    if (n) o.write(s.data(), (std::streamsize)n);
}
// 读字符串
std::string rdStr(std::ifstream &i) {
    uint64_t n = 0;
    i.read((char*)&n, 8);
    if (!i) throw std::runtime_error("读串长失败");
    std::string s(n, '\0');
    if (n) { i.read(s.data(), (std::streamsize)n); if (!i) throw std::runtime_error("读串体失败"); }
    return s;
}
}

// 序列化
void Chunk::serialize(std::ofstream &out) const {
    out.write((char*)&id, 8);
    wrStr(out, text);
    wrStr(out, metadata);
    uint64_t dim = embedding.size();
    out.write((char*)&dim, 8);
    if (dim) out.write((char*)embedding.data(), (std::streamsize)(dim * 4));
}

// 反序列化
Chunk Chunk::deserialize(std::ifstream &in) {
    Chunk c;
    in.read((char*)&c.id, 8);
    if (!in) throw std::runtime_error("读id失败");
    c.text = rdStr(in);
    c.metadata = rdStr(in);
    uint64_t dim = 0;
    in.read((char*)&dim, 8);
    if (!in) throw std::runtime_error("读dim失败");
    c.embedding.resize(dim);
    if (dim) {
        in.read((char*)c.embedding.data(), (std::streamsize)(dim * 4));
        if (!in) throw std::runtime_error("读vec失败");
    }
    return c;
}
