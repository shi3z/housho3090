// Muse Glimmer 1.5 on the GPU: a dense decoder, 52 layers, grouped-query attention (32 query heads, 2 key/value
// heads of 128), attention output gate, sliding-window attention with RoPE on 3 of 4 layers and full attention
// without position encoding on the 4th, post-norms, SwiGLU, tanh-capped logits.
//
// Weights stay in the quantized form of the file (Q4_K, Q5_K, IQ3_S, IQ4_XS) on the GPU and are decoded inside the
// matrix kernels; activations are float32. Positional rows (K and V of every layer, float16) live in the paged
// pool of KvManager, which gives sequences cheap forks.
#pragma once

#include "housho/native/cuda/kv.h"
#include "housho/native/gguf.h"

#include <map>
#include <string>
#include <vector>

namespace housho::native::cuda {

struct MuseConfig {
    int n_layer = 0, n_embd = 0, n_ff = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_vocab = 0, window = 0;
    float rope_base = 0, eps = 0, post_eps = 1e-8f, logit_scale = 1, softcap = 0;
    std::vector<char> swa;   // per layer: sliding window with RoPE (else full attention, no position encoding)
    int kv_width() const { return n_head_kv * head_dim; }
    int q_width() const { return n_head * head_dim; }
};
MuseConfig muse_config(const Gguf & g);

struct MuseOptions {
    int max_tokens = 512;      // tokens per step
    int n_slots = 4;           // sequences
    int max_positions = 8192;  // positions per sequence
    int kv_pages = 0;          // pages of 64 positions; 0: what is left of the GPU memory, at most what the slots can use
    int max_outputs = 8;       // tokens per step whose logits are computed
};

class MuseGpu {
  public:
    MuseGpu(const Gguf & g, const MuseOptions & o);
    ~MuseGpu();
    MuseGpu(const MuseGpu &) = delete;
    MuseGpu & operator=(const MuseGpu &) = delete;

    const MuseConfig & config() const { return c_; }
    int position(int slot) const { return pos_[slot]; }

    // Evaluates the tokens; slots[i] is the sequence of tokens[i] and the tokens of a sequence are consecutive and
    // in order. want[i]: whether the output of token i is needed (empty: all). argmax: greedy token of each wanted
    // output; logits: [wanted][vocab], read back (large; for tests).
    void decode(const std::vector<int32_t> & tokens, const std::vector<int> & slots, const std::vector<char> & want, std::vector<int32_t> * argmax,
                std::vector<float> * logits = nullptr);
    // For the next decode() only: rows[i] (device pointer to n_embd float16 values, or nullptr) replaces the embedding of
    // tokens[i]. Used for image embeddings.
    void set_external_rows(std::vector<const void *> rows) { ext_rows_ = std::move(rows); }
    void fork(int src, int dst);   // dst must be empty
    void release(int slot);
    void read_logits(int row, float * dst);   // output row of the last decode
    // Sampling candidates of output row `row` of the last decode: [count, ids[kCandCap], float bits[kCandCap]], at least
    // the k (<= kCandK) largest logits, unordered.
    static constexpr int kCandK = 128, kCandCap = 512;
    const int32_t * candidates(int row, int k);

    // MUSE_PROF=1 in the environment: every decode synchronizes after each group of kernels and adds its time here.
    void print_profile() const;
    void reset_profile() { prof_.clear(); }
    const KvManager & kv() const { return *kv_; }
    KvManager & kv() { return *kv_; }
    size_t weight_bytes() const { return weight_bytes_; }
    double load_seconds = 0;

  private:
    struct QW {
        GType type = GType::F32;
        const void * d = nullptr;
        int rows = 0, cols = 0;
    };
    struct Layer {
        QW q, k, v, gate, o, ffn_gate, ffn_up, ffn_down;
        const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn_norm = nullptr, *ffn_norm = nullptr, *post_ffn_norm = nullptr;
        bool swa = false;
    };
    QW upload_q(const Gguf & g, const std::string & name);
    const float * upload_f32(const Gguf & g, const std::string & name, size_t n);
    void * dev_alloc(size_t n);

    MuseConfig c_;
    MuseOptions o_;
    std::vector<Layer> layers_;
    QW embd_, out_;
    const float * out_norm_ = nullptr;
    std::map<std::string, double> prof_;
    std::vector<void *> allocs_;
    size_t weight_bytes_ = 0;
    KvManager * kv_ = nullptr;
    std::vector<int> pos_;
    float *d_res_ = nullptr, *d_xn_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_attn_ = nullptr, *d_gate_ = nullptr;
    int8_t * d_q8_ = nullptr;
    float * d_q8d_ = nullptr;
    int * d_q8s_ = nullptr;
    struct F2 { float x, y; } * d_q8ds_ = nullptr;
    float *d_part_ = nullptr, *d_ffg_ = nullptr, *d_ffu_ = nullptr, *d_tmp_ = nullptr, *d_logits_ = nullptr, *d_out_rows_ = nullptr;
    std::vector<const void *> ext_rows_;
    const void ** d_ext_ = nullptr;
    int *d_tokens_ = nullptr, *d_slots_ = nullptr, *d_pos_ = nullptr, *d_want_ = nullptr, *d_argmax_ = nullptr, *d_cand_ = nullptr;
    std::vector<int32_t> cand_host_;
    int last_n_out_ = 0;
    bool cand_ready_ = false;
};

} // namespace housho::native::cuda
