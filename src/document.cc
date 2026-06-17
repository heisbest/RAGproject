#include "document.h"
#include <fstream>
#include <regex>
#include <stdexcept>

// 构造
DocumentProcessor::DocumentProcessor(const AppConfig &cfg) : sz_(cfg.chunk_sz), ov_(cfg.overlap) {}

// 向后找边界
size_t DocumentProcessor::nextUtf8(const std::string &t, size_t p) {
    if (p >= t.size()) return t.size();
    while (p < t.size() && ((unsigned char)t[p] & 0xC0) == 0x80) ++p;
    return p;
}

// 向前找边界
size_t DocumentProcessor::prevUtf8(const std::string &t, size_t p) {
    if (p == 0) return 0;
    --p;
    while (p > 0 && ((unsigned char)t[p] & 0xC0) == 0x80) --p;
    return p;
}

// 找句末
size_t DocumentProcessor::sentEnd(const std::string &t, size_t a, size_t b) {
    for (size_t i = a; i < b && i < t.size();) {
        unsigned char c = (unsigned char)t[i];
        if (c == '\n') return i + 1;
        if (i+2 < t.size()) {
            unsigned char c1 = (unsigned char)t[i+1], c2 = (unsigned char)t[i+2];
            if (c == 0xE3 && c1 == 0x80 && (c2 == 0x82 || c2 == 0x81)) return i + 3;
            if (c == 0xEF && c1 == 0xBC && (c2 == 0x81 || c2 == 0x9F)) return i + 3;
        }
        if ((c & 0x80) == 0) ++i;
        else if ((c & 0xE0) == 0xC0) i += 2;
        else if ((c & 0xF0) == 0xE0) i += 3;
        else if ((c & 0xF8) == 0xF0) i += 4;
        else ++i;
    }
    return b;
}

// 切分文本
std::vector<Chunk> DocumentProcessor::cut(const std::string &t, const std::string &meta) {
    std::vector<Chunk> out;
    if (t.empty()) return out;
    size_t pos = 0;
    std::string pre;
    while (pos < t.size()) {
        size_t end = pos + (size_t)sz_;
        if (end >= t.size()) end = t.size();
        else {
            end = nextUtf8(t, end);
            size_t bd = sentEnd(t, pos, end);
            if (bd > pos && bd <= t.size()) end = bd;
        }
        std::string piece = pre + t.substr(pos, end - pos);
        if (!piece.empty()) {
            Chunk c; c.id = nid_++; c.text = std::move(piece); c.metadata = meta;
            out.push_back(std::move(c));
        }
        if (end >= t.size()) break;
        pre.clear();
        if (ov_ > 0) {
            size_t st = prevUtf8(t, end > (size_t)ov_ ? end - (size_t)ov_ : 0);
            pre = t.substr(st, end - st);
        }
        pos = end;
    }
    return out;
}

// 读小说切章
std::vector<Chunk> DocumentProcessor::processNovel(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("打不开:" + path);
    static const std::regex chap(R"(^(第.*[章节回卷]|Chapter\s+\d+))");
    std::vector<Chunk> all;
    std::string line, chap_name = "序章", buf;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (std::regex_search(line, chap)) {
            if (!buf.empty()) {
                auto p = cut(buf, chap_name);
                all.insert(all.end(), std::make_move_iterator(p.begin()), std::make_move_iterator(p.end()));
                buf.clear();
            }
            chap_name = line;
        }
        if (!line.empty()) { buf += line; buf += '\n'; }
    }
    if (!buf.empty()) {
        auto p = cut(buf, chap_name);
        all.insert(all.end(), std::make_move_iterator(p.begin()), std::make_move_iterator(p.end()));
    }
    return all;
}
