#include "generationengine.h"
#include <iostream>
#include <sstream>

// 构造
GenerationEngine::GenerationEngine(const AppConfig &cfg)
    : LlamaModelBase(cfg, ModelMode::Gen, cfg.gen_path),
      max_tok_(cfg.max_tokens), samp_k_(cfg.samp_topk), temp_(cfg.temp), top_p_(cfg.samp_topp) {}

// 热更新参数
void GenerationEngine::applyHot(const AppConfig &cfg) {
    max_tok_ = cfg.max_tokens;
    samp_k_ = cfg.samp_topk;
    temp_ = cfg.temp;
    top_p_ = cfg.samp_topp;
}

// 拼上下文
std::string GenerationEngine::mkCtx(const std::vector<RankHit> &hits) const {
    std::ostringstream os;
    for (size_t i = 0; i < hits.size(); ++i) {
        os << "【片段" << (i+1) << "｜出处：" << hits[i].chunk.metadata << "】\n";
        os << hits[i].chunk.text << "\n\n";
    }
    return os.str();
}

// 拼prompt
std::string GenerationEngine::mkPrompt(const std::string &q, const std::string &ctx) const {
    std::ostringstream os;
    os << "<|im_start|>system\n";
    os << "你是小说阅读助手，只能依据[参考上下文]回答。\n";
    os << "要求：①至少写200字，分点展开；②每个要点后标注（出处：章节名）；";
    os << "③开头先列参考章节；④无依据就说\"根据当前片段无法得出答案\"；⑤禁止编造。\n";
    os << "<|im_start|>user\n[参考上下文]：\n" << ctx << "用户问题：" << q;
    os << '<' << "|im_end|>" << '\n';
    os << "<|im_start|>assistant\n";
    os << "参考章节：";
    return os.str();
}

// batch塞token
void GenerationEngine::putTok(llama_batch &b, llama_token t, llama_pos p, llama_seq_id sid, bool logit) {
    b.token[b.n_tokens] = t; b.pos[b.n_tokens] = p;
    b.n_seq_id[b.n_tokens] = 1; b.seq_id[b.n_tokens][0] = sid;
    b.logits[b.n_tokens] = logit ? 1 : 0; ++b.n_tokens;
}

// 流式生成
void GenerationEngine::gen(const std::string &q, const std::vector<RankHit> &hits) {
    llama_memory_clear(llama_get_memory(ctx()), true);
    std::string prompt = mkPrompt(q, mkCtx(hits));
    for (size_t i = 0; i < hits.size(); ++i) {
        if (i) prompt += "、";
        prompt += hits[i].chunk.metadata;
    }
    prompt += "\n\n";
    std::vector<llama_token> tokens = tok(prompt);
    if ((int)tokens.size() >= (int)llama_n_ctx(ctx())) {
        std::cerr << "prompt太长了，跳过\n"; return;
    }
    llama_batch batch = llama_batch_init((int32_t)tokens.size(), 0, 1);
    for (int i = 0; i < (int)tokens.size(); ++i) putTok(batch, tokens[(size_t)i], i, 0, i == (int)tokens.size()-1);
    if (llama_decode(ctx(), batch) != 0) { llama_batch_free(batch); std::cerr << "prefill失败\n"; return; }
    auto sp = llama_sampler_chain_default_params();
    llama_sampler *sm = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(sm, llama_sampler_init_top_k(samp_k_));
    llama_sampler_chain_add(sm, llama_sampler_init_top_p(top_p_, 1));
    llama_sampler_chain_add(sm, llama_sampler_init_temp(temp_));
    llama_sampler_chain_add(sm, llama_sampler_init_dist(0));
    llama_batch_free(batch);
    batch = llama_batch_init(1, 0, 1);
    int cnt = 0;
    llama_pos pos = (llama_pos)tokens.size();
    while (cnt < max_tok_) {
        llama_token id = llama_sampler_sample(sm, ctx(), -1);
        if (llama_vocab_is_eog(voc(), id)) break;
        char buf[256];
        int n = llama_token_to_piece(voc(), id, buf, sizeof(buf), 0, true);
        if (n > 0) { std::cout.write(buf, n); std::cout.flush(); }
        batch.n_tokens = 0;
        putTok(batch, id, pos, 0, true);
        ++pos; ++cnt;
        if (llama_decode(ctx(), batch) != 0) { std::cerr << "\ndecode失败\n"; break; }
    }
    std::cout << std::endl;
    llama_sampler_free(sm);
    llama_batch_free(batch);
}
