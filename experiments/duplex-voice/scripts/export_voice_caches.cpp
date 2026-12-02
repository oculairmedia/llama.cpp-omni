#include "token2wav/token2wav.h"
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <t2w_gguf_dir> <voice_dir1> [voice_dir2 ...]\n", argv[0]);
        return 1;
    }
    std::string mdir = argv[1];
    omni::flow::Token2Wav t2w;
    if (!t2w.load_models(mdir + "/encoder.gguf", mdir + "/flow_matching.gguf",
                         mdir + "/flow_extra.gguf", mdir + "/hifigan2.gguf", "cpu", "cpu")) {
        std::fprintf(stderr, "load_models failed\n");
        return 2;
    }
    for (int i = 2; i < argc; ++i) {
        std::string vdir = argv[i];
        omni::flow::Token2Mel::PromptBundle pb;
        if (!omni::flow::Token2Mel::load_prompt_bundle_dir(vdir + "/bundle", pb)) {
            std::fprintf(stderr, "load_prompt_bundle_dir failed for %s\n", vdir.c_str());
            return 3;
        }
        setenv("T2W_EXPORT_CACHE_DIR", vdir.c_str(), 1);
        if (!t2w.start_stream_with_prompt(pb, 8, 0.72f)) {
            std::fprintf(stderr, "start_stream_with_prompt failed for %s\n", vdir.c_str());
            return 4;
        }
        std::printf("EXPORTED %s/prompt_cache.gguf\n", vdir.c_str());
    }
    return 0;
}
