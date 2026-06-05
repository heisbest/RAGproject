#include "chunk.h"
//从文件中搞到一个chunk
void Chunk::serialize(std::ofstream& out) const
{
    if(!out){throw std::runtime_error("serialize failed");}
    out.write(reinterpret_cast<const char*>(&id),sizeof(id));
    uint64_t text_len=text.size();
    out.write(reinterpret_cast<const char*>(&text_len),sizeof(text_len));
    out.write(text.data(),text_len);
    uint64_t meta_len=metadata.size();
    out.write(reinterpret_cast<const char*>(&meta_len),sizeof(meta_len));
    out.write(metadata.data(),meta_len);
    uint64_t dim=embedding.size();
    out.write(reinterpret_cast<const char*>(&dim),sizeof(dim));
    out.write(reinterpret_cast<const char*>(embedding.data()),dim * sizeof(float));
}
//读一个二进制文件并返回chunk，搞一些错误处理
Chunk Chunk::deserialize(std::ifstream& in)
{
    if(!in){throw std::runtime_error("deserialize failed");}
    Chunk c;
    in.read(reinterpret_cast<char*>(&c.id),sizeof(c.id));
    if(!in){throw std::runtime_error("id is wrong");}
    uint64_t text_len;
    in.read(reinterpret_cast<char*>(&text_len),sizeof(text_len));
    if(!in){throw std::runtime_error("failed to read text length");}
    if(text_len>1e9){throw std::runtime_error("text length too large,are you kidding me?");}
    c.text.resize(text_len);
    in.read(c.text.data(),text_len);
    if(!in){throw std::runtime_error("failed to read text");}
    uint64_t meta_len;
    in.read(reinterpret_cast<char*>(&meta_len),sizeof(meta_len));
    if(!in){throw std::runtime_error("failed to read metadata length");}
    if(meta_len>1e9){throw std::runtime_error("metadata length too large,are you kidding me?");}
    c.metadata.resize(meta_len);
    in.read(c.metadata.data(),meta_len);
    if(!in){throw std::runtime_error("failed to read metadata");}
    uint64_t dim;
    in.read(reinterpret_cast<char*>(&dim),sizeof(dim));
    if(!in){throw std::runtime_error("failed to read embedding dimension");}
    if(dim>1e9){throw std::runtime_error("embedding dimension too large,are you kidding me?");}
    c.embedding.resize(dim);
    in.read(reinterpret_cast<char*>(c.embedding.data()),dim * sizeof(float));
    if(!in){throw std::runtime_error("failed to read embedding");}
    return c;
}