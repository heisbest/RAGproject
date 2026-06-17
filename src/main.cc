#include "config.h"
#include "mragapp.h"
#include "llama.h"
#include <iostream>

// 屏蔽llama日志
static void muteLog(enum ggml_log_level, const char *, void *) {}

// 打印用法
static void usage(const char *p) {
    std::cerr << "用法:\n  " << p << " --ingest <txt> <db>\n  " << p << " --chat <db>\n";
}

// 程序入口
int main(int argc, char **argv) {
    llama_log_set(muteLog, nullptr);
    if (argc < 2) { usage(argv[0]); return 1; }
    const std::string cfg_file = "config.json";
    AppConfig cfg = AppConfig::load(cfg_file);
    try {
        MragApp app(cfg, cfg_file);
        std::string mode = argv[1];
        if (mode == "--ingest") {
            if (argc != 4) { usage(argv[0]); return 1; }
            app.buildKnowledgeBase(argv[2], argv[3]);
        } else if (mode == "--chat") {
            if (argc != 3) { usage(argv[0]); return 1; }
            app.chatLoop(argv[2]);
        } else { usage(argv[0]); return 1; }
    } catch (std::exception &e) {
        std::cerr << "出错:" << e.what() << "\n"; return 1;
    }
    return 0;
}
