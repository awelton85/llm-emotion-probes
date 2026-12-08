// probe-extract
//
// Runs a list of texts through a GGUF model and saves the residual-stream
// activations after every layer ("l_out-N" tensors), pooled over a marked span.
//
// Input: a UTF-8 text file, one text per line.
//   - "\n" in a line becomes a newline, "\\" becomes a backslash.
//   - Optionally mark a span with U+27E6 and U+27E7 (the characters ⟦ and ⟧).
//     Pooling then covers only the span tokens. Without markers the whole text
//     is the span.
//   - Chat-template special tokens (e.g. <|im_start|>) are parsed as specials.
//   - Blank lines and lines starting with "#" are skipped.
//
// Output (prefix given with -o):
//   <prefix>_mean.npy  float32 [N, L, D]  mean over span tokens, per layer (float16 with -f16)
//   <prefix>_last.npy  float32 [N, L, D]  last span token, per layer (float16 with -f16)
//   <prefix>_meta.tsv  one row per text: index, total tokens, span start, span end, preview
//
// No generation happens: each text is a single forward pass.

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static const std::string SPAN_OPEN  = "\xE2\x9F\xA6"; // U+27E6
static const std::string SPAN_CLOSE = "\xE2\x9F\xA7"; // U+27E7

// ------------------------------------------------------------------ capture

struct capture_state {
    int n_embd     = 0;
    int n_tokens   = 0;                    // tokens in the current text
    std::vector<std::vector<float>> layers; // [layer][token * n_embd + i]
    std::vector<int> filled;               // tokens received per layer
    bool warned_type = false;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * s = (capture_state *) user_data;
    const bool is_l_out = strncmp(t->name, "l_out-", 6) == 0;

    if (ask) {
        return is_l_out;
    }
    if (!is_l_out) {
        return true;
    }

    const int il = atoi(t->name + 6);
    if (il < 0 || il >= (int) s->layers.size()) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        if (!s->warned_type) {
            fprintf(stderr, "warning: %s is not a contiguous F32 tensor (type %s), skipped\n",
                    t->name, ggml_type_name(t->type));
            s->warned_type = true;
        }
        return true;
    }
    if (t->ne[0] != s->n_embd) {
        return true;
    }

    const int64_t rows = t->ne[1];
    const int     off  = s->filled[il];
    if (off + rows > s->n_tokens) {
        // e.g. an output-only crop of the last layer; ignore rather than corrupt
        return true;
    }

    ggml_backend_tensor_get(t, s->layers[il].data() + (size_t) off * s->n_embd, 0, ggml_nbytes(t));
    s->filled[il] += (int) rows;
    return true;
}

// ------------------------------------------------------------------ helpers

static std::string unescape(const std::string & in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\\' && i + 1 < in.size()) {
            const char c = in[i + 1];
            if (c == 'n') { out += '\n'; ++i; continue; }
            if (c == 't') { out += '\t'; ++i; continue; }
            if (c == '\\') { out += '\\'; ++i; continue; }
        }
        out += in[i];
    }
    return out;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special) {
    if (text.empty()) {
        return {};
    }
    int n = -llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, add_special, true);
    std::vector<llama_token> toks(n);
    if (llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, add_special, true) < 0) {
        fprintf(stderr, "error: tokenization failed\n");
        exit(1);
    }
    return toks;
}

// Writes a .npy v1.0 header for a C-order float32 (or float16) array of the given shape.
static void write_npy_header(FILE * f, int64_t n, int64_t l, int64_t d, bool f16) {
    char dict[256];
    snprintf(dict, sizeof(dict), "{'descr': '%s', 'fortran_order': False, 'shape': (%lld, %lld, %lld), }",
             f16 ? "<f2" : "<f4", (long long) n, (long long) l, (long long) d);
    std::string header = dict;
    // magic(6) + version(2) + len(2) + header must be a multiple of 64, header ends with '\n'
    size_t total = 10 + header.size() + 1;
    size_t pad   = (64 - total % 64) % 64;
    header.append(pad, ' ');
    header += '\n';
    const uint16_t hlen = (uint16_t) header.size();
    fwrite("\x93NUMPY", 1, 6, f);
    const unsigned char ver[2] = {1, 0};
    fwrite(ver, 1, 2, f);
    const unsigned char hl[2] = {(unsigned char) (hlen & 0xFF), (unsigned char) (hlen >> 8)};
    fwrite(hl, 1, 2, f);
    fwrite(header.data(), 1, header.size(), f);
}

static std::string preview(const std::string & s, size_t n) {
    std::string out;
    for (char c : s) {
        if (out.size() >= n) { out += "..."; break; }
        out += (c == '\n' || c == '\t' || c == '\r') ? ' ' : c;
    }
    return out;
}

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -i texts.txt -o out_prefix [options]\n"
        "  -ngl N   layers to offload to GPU (default 999 = all)\n"
        "  -c N     context size (default 4096)\n"
        "  -b N     physical batch size (default 512)\n"
        "  -t N     CPU threads (default 8)\n"
        "  -f16     write float16 .npy files (half the size)\n", argv0);
}

// ------------------------------------------------------------------ main

int main(int argc, char ** argv) {
    std::string model_path, input_path, out_prefix;
    int n_gpu_layers = 999, n_ctx = 4096, n_ubatch = 512, n_threads = 8;
    bool out_f16 = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](void) -> const char * {
            if (i + 1 >= argc) { usage(argv[0]); exit(1); }
            return argv[++i];
        };
        if      (a == "-m")   model_path   = next();
        else if (a == "-i")   input_path   = next();
        else if (a == "-o")   out_prefix   = next();
        else if (a == "-ngl") n_gpu_layers = atoi(next());
        else if (a == "-c")   n_ctx        = atoi(next());
        else if (a == "-b")   n_ubatch     = atoi(next());
        else if (a == "-t")   n_threads    = atoi(next());
        else if (a == "-f16") out_f16      = true;
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || input_path.empty() || out_prefix.empty()) {
        usage(argv[0]);
        return 1;
    }

    // ---- read texts
    std::vector<std::string> texts;
    {
        std::ifstream in(input_path, std::ios::binary);
        if (!in) { fprintf(stderr, "error: cannot open %s\n", input_path.c_str()); return 1; }
        std::string line;
        bool first = true;
        while (std::getline(in, line)) {
            if (first && line.size() >= 3 && (unsigned char) line[0] == 0xEF && (unsigned char) line[1] == 0xBB && (unsigned char) line[2] == 0xBF) {
                line = line.substr(3); // strip UTF-8 BOM
            }
            first = false;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            texts.push_back(unescape(line));
        }
    }
    if (texts.empty()) { fprintf(stderr, "error: no texts in %s\n", input_path.c_str()); return 1; }
    fprintf(stderr, "loaded %zu texts\n", texts.size());

    // ---- model + context
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "error: failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    capture_state cap;
    cap.n_embd = llama_model_n_embd(model);
    const int n_layer_total = llama_model_n_layer(model);
    cap.layers.resize(n_layer_total);
    cap.filled.resize(n_layer_total);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx             = n_ctx;
    cparams.n_batch           = n_ubatch;
    cparams.n_ubatch          = n_ubatch;
    cparams.n_threads         = n_threads;
    cparams.n_threads_batch   = n_threads;
    cparams.cb_eval           = cb_eval;
    cparams.cb_eval_user_data = &cap;
    cparams.no_perf           = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "error: failed to create context\n"); return 1; }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    fprintf(stderr, "model: n_layer=%d (as reported), n_embd=%d, add_bos=%d\n", n_layer_total, cap.n_embd, (int) add_bos);

    // ---- outputs
    FILE * f_mean = nullptr;
    FILE * f_last = nullptr;
    FILE * f_meta = fopen((out_prefix + "_meta.tsv").c_str(), "wb");
    if (!f_meta) { fprintf(stderr, "error: cannot write %s_meta.tsv\n", out_prefix.c_str()); return 1; }
    fprintf(f_meta, "idx\tn_tokens\tspan_start\tspan_end\tspan_preview\n");

    int L = -1; // number of captured layers, fixed by the first text
    std::vector<float> row_mean, row_last;
    std::vector<ggml_fp16_t> row_h;

    for (size_t ti = 0; ti < texts.size(); ++ti) {
        const std::string & text = texts[ti];

        // split on span markers
        std::string pre, span, post;
        const size_t p0 = text.find(SPAN_OPEN);
        const size_t p1 = (p0 == std::string::npos) ? std::string::npos : text.find(SPAN_CLOSE, p0);
        if (p0 != std::string::npos && p1 != std::string::npos) {
            pre  = text.substr(0, p0);
            span = text.substr(p0 + SPAN_OPEN.size(), p1 - p0 - SPAN_OPEN.size());
            post = text.substr(p1 + SPAN_CLOSE.size());
        } else {
            span = text;
        }

        std::vector<llama_token> toks = tokenize(vocab, pre, add_bos);
        const int span_start = (int) toks.size();
        auto t_span = tokenize(vocab, span, toks.empty() && add_bos);
        toks.insert(toks.end(), t_span.begin(), t_span.end());
        const int span_end = (int) toks.size();
        auto t_post = tokenize(vocab, post, false);
        toks.insert(toks.end(), t_post.begin(), t_post.end());

        if (span_end <= span_start) {
            fprintf(stderr, "error: text %zu has an empty span\n", ti);
            return 1;
        }
        if ((int) toks.size() > n_ctx) {
            fprintf(stderr, "error: text %zu has %zu tokens, more than -c %d\n", ti, toks.size(), n_ctx);
            return 1;
        }

        // reset capture buffers
        cap.n_tokens = (int) toks.size();
        for (int il = 0; il < n_layer_total; ++il) {
            cap.layers[il].assign((size_t) cap.n_tokens * cap.n_embd, 0.0f);
            cap.filled[il] = 0;
        }
        llama_memory_clear(llama_get_memory(ctx), true);

        // decode in chunks; request outputs for every token so the last layer is not cropped
        for (int start = 0; start < (int) toks.size(); start += n_ubatch) {
            const int end = std::min((int) toks.size(), start + n_ubatch);
            llama_batch_ext_clear(batch);
            for (int k = start; k < end; ++k) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[k]);
                if (idx < 0) { fprintf(stderr, "error: batch add failed (%d)\n", idx); return 1; }
                const llama_pos pos = k;
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                fprintf(stderr, "error: decode failed on text %zu\n", ti);
                return 1;
            }
        }

        // which layers came back complete
        if (L < 0) {
            L = 0;
            while (L < n_layer_total && cap.filled[L] == cap.n_tokens) ++L;
            if (L == 0) {
                fprintf(stderr, "error: no l_out tensors captured. This architecture may name its layer outputs differently.\n");
                return 1;
            }
            for (int il = L; il < n_layer_total; ++il) {
                if (cap.filled[il] != 0) {
                    fprintf(stderr, "note: layer %d returned %d of %d tokens, excluded\n", il, cap.filled[il], cap.n_tokens);
                }
            }
            fprintf(stderr, "capturing %d layers x %d dims per text\n", L, cap.n_embd);

            f_mean = fopen((out_prefix + "_mean.npy").c_str(), "wb");
            f_last = fopen((out_prefix + "_last.npy").c_str(), "wb");
            if (!f_mean || !f_last) { fprintf(stderr, "error: cannot write output .npy files\n"); return 1; }
            write_npy_header(f_mean, (int64_t) texts.size(), L, cap.n_embd, out_f16);
            write_npy_header(f_last, (int64_t) texts.size(), L, cap.n_embd, out_f16);
            row_mean.resize((size_t) cap.n_embd);
            row_last.resize((size_t) cap.n_embd);
            row_h.resize((size_t) cap.n_embd);
        } else {
            for (int il = 0; il < L; ++il) {
                if (cap.filled[il] != cap.n_tokens) {
                    fprintf(stderr, "error: text %zu layer %d returned %d of %d tokens\n", ti, il, cap.filled[il], cap.n_tokens);
                    return 1;
                }
            }
        }

        // pool and write
        const int n_span = span_end - span_start;
        for (int il = 0; il < L; ++il) {
            const float * base = cap.layers[il].data();
            std::fill(row_mean.begin(), row_mean.end(), 0.0f);
            for (int tok = span_start; tok < span_end; ++tok) {
                const float * r = base + (size_t) tok * cap.n_embd;
                for (int d = 0; d < cap.n_embd; ++d) row_mean[d] += r[d];
            }
            for (int d = 0; d < cap.n_embd; ++d) row_mean[d] /= (float) n_span;
            const float * last = base + (size_t) (span_end - 1) * cap.n_embd;
            std::copy(last, last + cap.n_embd, row_last.begin());
            if (out_f16) {
                ggml_fp32_to_fp16_row(row_mean.data(), row_h.data(), cap.n_embd);
                fwrite(row_h.data(), sizeof(ggml_fp16_t), row_h.size(), f_mean);
                ggml_fp32_to_fp16_row(row_last.data(), row_h.data(), cap.n_embd);
                fwrite(row_h.data(), sizeof(ggml_fp16_t), row_h.size(), f_last);
            } else {
                fwrite(row_mean.data(), sizeof(float), row_mean.size(), f_mean);
                fwrite(row_last.data(), sizeof(float), row_last.size(), f_last);
            }
        }

        fprintf(f_meta, "%zu\t%d\t%d\t%d\t%s\n", ti, (int) toks.size(), span_start, span_end, preview(span, 60).c_str());
        fprintf(stderr, "\r[%zu/%zu] %d tokens", ti + 1, texts.size(), (int) toks.size());
        fflush(stderr);
    }
    fprintf(stderr, "\ndone: %s_mean.npy, %s_last.npy, %s_meta.tsv\n", out_prefix.c_str(), out_prefix.c_str(), out_prefix.c_str());

    fclose(f_mean);
    fclose(f_last);
    fclose(f_meta);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
