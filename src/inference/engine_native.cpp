// housho::Engine on the native CUDA engine (src/native). No llama.cpp or GGML code is
// linked into the library built from this file.
//
// Sequences are the engine's slots. A decode call is one native step: single tokens of
// decoding sequences and runs of prompt tokens of others, evaluated together. Greedy
// choices come from the GPU; logits are read back only for the items that ask for them
// through logits().
#include "housho/engine.h"
#include <cstring>
#include <cstdlib>

#include "housho/native/cuda/muse.h"
#include "housho/native/tokenizer.h"

#include <algorithm>
#include <memory>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include "housho/native/cuda/vision.h"

namespace housho {

using native::cuda::MuseGpu;
using native::cuda::MuseOptions;

struct Engine::Native {
    native::Gguf gguf;
    native::Tokenizer tok;
    std::unique_ptr<MuseGpu> gpu;
    int max_tokens = 0, page_len = 64;
    bool kv_check = false;               // HOUSHO_KV_CHECK=1: verify the page bookkeeping after every operation that changes it
    std::vector<int> out_row;            // item -> output row of the last decode, -1: none
    std::vector<int32_t> argmax;         // per output row
    mutable std::vector<std::vector<float>> logits; // per output row, read on demand
    std::vector<Token> eog;
    // image input
    std::unique_ptr<native::cuda::MuseVision> vision;
    struct Image {
        void * dev = nullptr;        // float16 [n][n_embd]
        int n = 0, refs = 0;
        int64_t first_row = 0;
        uint64_t key = 0, last_use = 0;
    };
    std::mutex img_mu, enc_mu;
    std::map<uint64_t, Image> images;            // key (content, size) -> image
    std::map<int64_t, uint64_t> by_row;          // first row -> key
    int64_t next_row = 0;
    uint64_t use_clock = 0;
    int max_image_tokens = 576;
    size_t image_budget = 512ull << 20;
    Token patch_tok = -1, start_tok = -1, end_tok = -1;
    explicit Native(const std::string & path) : gguf(path), tok(gguf) {}
};

static int env_int(const char * name, int fallback) {
    const char * v = getenv(name);
    return v ? atoi(v) : fallback;
}

Engine::Engine(const EngineConfig & cfg) : cfg_(cfg) {
    std::setlocale(LC_NUMERIC, "C");
    native_ = new Native(cfg.model_path);
    Native & n = *native_;
    MuseOptions o;
    o.n_slots = cfg.n_seq_max;
    // tokens of one step: decoding sequences plus prompt runs
    n.max_tokens = std::min(cfg.n_batch, env_int("HOUSHO_NATIVE_BATCH", 512));
    n.max_tokens = std::max(n.max_tokens, std::min(cfg.n_seq_max, 512));
    o.max_tokens = n.max_tokens;
    o.max_outputs = std::min(cfg.n_seq_max, n.max_tokens);
    const int per_seq = cfg.kv_unified ? cfg.n_ctx : cfg.n_ctx / std::max(1, cfg.n_seq_max);
    o.max_positions = per_seq;
    // Positional rows come from one pool of pages shared by all sequences (52 layers x 2 x 256 x fp16 = 52 KiB per position).
    // It is sized by a VRAM budget, HOUSHO_NATIVE_KV_GIB (default 3), and decode() reports "no room" (1) when it is full.
    const double page_mib = 52.0 * n.page_len / 1024.0;
    const char * gib = getenv("HOUSHO_NATIVE_KV_GIB");
    const long budget_pages = (long) ((gib ? atof(gib) : 3.0) * 1024.0 / page_mib);
    o.kv_pages = (int) std::min<long>(((long) cfg.n_ctx + n.page_len - 1) / n.page_len + cfg.n_seq_max, budget_pages);
    n.gpu.reset(new MuseGpu(n.gguf, o));
    if (!cfg.mmproj_path.empty()) {
        n.vision.reset(new native::cuda::MuseVision(cfg.mmproj_path));
        n.patch_tok = n.tok.id_of("<|patch|>"), n.start_tok = n.tok.id_of("<|image_start|>"), n.end_tok = n.tok.id_of("<|image_end|>");
        if (n.patch_tok < 0 || n.start_tok < 0 || n.end_tok < 0) throw std::runtime_error("the vocabulary has no image tokens");
        n.max_image_tokens = std::max(1, env_int("HOUSHO_IMAGE_MAX_TOKENS", 576));
        n.image_budget = (size_t) std::max(32, env_int("HOUSHO_IMAGE_CACHE_MIB", 512)) << 20;
    }
    n.kv_check = env_int("HOUSHO_KV_CHECK", 0) != 0;
    cfg_.n_batch = n.max_tokens;
    n_vocab_ = n.gpu->config().n_vocab;
    for (const char * name : {"<|eot|>", "<|end_of_text|>"}) {
        const int32_t id = n.tok.id_of(name);
        if (id >= 0) n.eog.push_back(id);
    }
    if (n.tok.eos() >= 0 && std::find(n.eog.begin(), n.eog.end(), n.tok.eos()) == n.eog.end()) n.eog.push_back(n.tok.eos());
}

Engine::~Engine() {
    if (native_) for (auto & kv : native_->images) native::cuda::MuseVision::free_embeddings(kv.second.dev);
    delete native_;
}

bool Engine::vision_enabled() const { return native_->vision != nullptr; }
int Engine::image_tokens_max() const { return native_->max_image_tokens; }

bool Engine::add_image(const uint8_t * bytes, size_t nbytes, int max_tokens, std::vector<Token> * tokens, std::string * err) {
    Native & n = *native_;
    if (!n.vision) {
        if (err) *err = "image input is not available: the server was started without a vision projector (--mmproj)";
        return false;
    }
    if (max_tokens <= 0) max_tokens = n.max_image_tokens;
    native::VisionImage im;
    if (!native::prepare_vision_image(bytes, nbytes, max_tokens, &im, err)) return false;
    const uint64_t key = im.hash;
    auto emit = [&](const Native::Image & e) {
        tokens->clear();
        tokens->push_back(n.start_tok);
        for (int i = 0; i < e.n; ++i) tokens->push_back(kImageTokenBase + (Token) (e.first_row + i));
        tokens->push_back(n.end_tok);
    };
    {
        std::lock_guard<std::mutex> lk(n.img_mu);
        auto it = n.images.find(key);
        if (it != n.images.end()) {
            it->second.refs++, it->second.last_use = ++n.use_clock;
            emit(it->second);
            return true;
        }
    }
    std::lock_guard<std::mutex> enc(n.enc_mu);                     // one encoding at a time
    {
        std::lock_guard<std::mutex> lk(n.img_mu);                  // another thread may have finished the same image
        auto it = n.images.find(key);
        if (it != n.images.end()) {
            it->second.refs++, it->second.last_use = ++n.use_clock;
            emit(it->second);
            return true;
        }
    }
    void * dev = n.vision->encode(im, err);
    if (!dev) return false;
    std::lock_guard<std::mutex> lk(n.img_mu);
    Native::Image e;
    e.dev = dev, e.n = im.n_tokens(), e.refs = 1, e.key = key, e.last_use = ++n.use_clock;
    e.first_row = n.next_row;
    n.next_row += e.n;
    n.images[key] = e;
    n.by_row[e.first_row] = key;
    // keep the cache within its budget: the least recently used pictures that no request holds go first
    const size_t row_bytes = (size_t) n.vision->n_embd_out() * 2;
    for (;;) {
        size_t total = 0;
        for (auto & kv : n.images) total += (size_t) kv.second.n * row_bytes;
        if (total <= n.image_budget) break;
        const Native::Image * victim = nullptr;
        for (auto & kv : n.images)
            if (kv.second.refs == 0 && (!victim || kv.second.last_use < victim->last_use)) victim = &kv.second;
        if (!victim) break;
        native::cuda::MuseVision::free_embeddings(victim->dev);
        n.by_row.erase(victim->first_row);
        n.images.erase(victim->key);
    }
    emit(e);
    return true;
}

void Engine::release_image(const std::vector<Token> & tokens) {
    Native & n = *native_;
    std::lock_guard<std::mutex> lk(n.img_mu);
    for (Token t : tokens) {
        if (t < kImageTokenBase) continue;
        const int64_t row = (int64_t) t - kImageTokenBase;
        auto it = n.by_row.find(row);
        if (it == n.by_row.end()) continue;                        // not the first row of an image
        auto im = n.images.find(it->second);
        if (im != n.images.end() && im->second.refs > 0) im->second.refs--;
    }
}

int Engine::n_ctx_seq() const { return cfg_.kv_unified ? cfg_.n_ctx : cfg_.n_ctx / std::max(1, cfg_.n_seq_max); }

bool Engine::is_eog(Token t) const { return std::find(native_->eog.begin(), native_->eog.end(), t) != native_->eog.end(); }

std::vector<Token> Engine::tokenize(const std::string & text, bool, bool parse_special) const {
    return native_->tok.encode(text, parse_special); // the vocabulary adds no BOS token
}

std::string Engine::piece(Token t, bool special) const { return native_->tok.piece(t, special); }

std::string Engine::detokenize(const std::vector<Token> & toks, bool special) const { return native_->tok.decode(toks, special); }

int Engine::decode(const std::vector<Item> & items) {
    Native & n = *native_;
    MuseGpu & gpu = *n.gpu;
    if ((int) items.size() > n.max_tokens) return -100;
    if (items.empty()) return 0;
    // The native engine keeps positions itself and wants the tokens of a sequence next to
    // each other. The scheduler may hand a sequence's prompt out in several parts of one
    // batch (equal shares, then the remainder), so items are grouped by sequence here, in
    // order of first appearance; within a sequence positions must continue where it stands.
    const size_t N = items.size();
    std::vector<int> group_of_seq(cfg_.n_seq_max, -1), next_pos(cfg_.n_seq_max, 0);
    std::vector<std::vector<int>> groups;
    for (size_t i = 0; i < N; ++i) {
        const Item & it = items[i];
        if (it.seq < 0 || it.seq >= cfg_.n_seq_max) return -2;
        int & gi = group_of_seq[it.seq];
        if (gi < 0) {
            gi = (int) groups.size();
            groups.emplace_back();
            next_pos[it.seq] = gpu.position(it.seq);
        }
        if (it.pos != next_pos[it.seq]) {
            std::fprintf(stderr, "native decode: item %zu of %zu, sequence %d at position %d, expected %d (engine position %d)\n", i, N, it.seq, it.pos,
                         next_pos[it.seq], gpu.position(it.seq));
            return -3;
        }
        if (it.pos >= n_ctx_seq()) return 1;
        ++next_pos[it.seq];
        groups[gi].push_back((int) i);
    }
    std::vector<int32_t> tokens(N);
    std::vector<const void *> ext(N, nullptr);
    bool any_ext = false;
    std::vector<int> slots(N);
    std::vector<char> want(N);
    n.out_row.assign(N, -1);
    int n_out = 0;
    size_t k = 0;
    for (const auto & grp : groups)
        for (int i : grp) {
            const Item & it = items[i];
            tokens[k] = it.token, slots[k] = it.seq, want[k] = it.want_logits;
            if (it.token >= kImageTokenBase) {                                 // one row of an image
                const int64_t row = (int64_t) it.token - kImageTokenBase;
                std::lock_guard<std::mutex> lk(n.img_mu);
                auto b = n.by_row.upper_bound(row);
                const Native::Image * im = nullptr;
                if (b != n.by_row.begin()) {
                    --b;
                    const auto f = n.images.find(b->second);
                    if (f != n.images.end() && row < f->second.first_row + f->second.n) im = &f->second;
                }
                if (!im) {
                    std::fprintf(stderr, "native decode: image row %lld is not in the cache\n", (long long) row);
                    return -4;
                }
                ext[k] = (const char *) im->dev + (size_t) (row - im->first_row) * n.vision->n_embd_out() * 2;
                tokens[k] = n.patch_tok;
                any_ext = true;
            }
            if (it.want_logits) n.out_row[i] = n_out++;
            ++k;
        }
    // room: every new position may need a page slot; each run may copy one shared page
    const long new_positions = (long) N, runs = (long) groups.size();
    {
        std::vector<int> batch_slots, batch_new;
        for (const auto & grp : groups) batch_slots.push_back(items[grp[0]].seq), batch_new.push_back((int) grp.size());
        (void) new_positions; (void) runs;
        if (!gpu.kv().step_fits(batch_slots, batch_new)) return 1;         // exact: decode() cannot run out of pages after this
    }
    n.logits.assign(n_out, {});
    try {
        if (any_ext) gpu.set_external_rows(std::move(ext));
        gpu.decode(tokens, slots, want, &n.argmax, nullptr);
        if (n.kv_check) gpu.kv().check();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "housho: decode failed: %s\n", e.what());      // the reason must not be lost with the return code
        return -1;
    }
    return 0;
}

Token Engine::argmax(int i) const {
    const Native & n = *native_;
    if (i < 0 || i >= (int) n.out_row.size() || n.out_row[i] < 0) return -1;
    return n.argmax[n.out_row[i]];
}

// No host tier: the KV pool is the GPU's alone.
void Engine::prefetch(int) {}
std::string Engine::memory_report() const {
    const auto & kv = native_->gpu->kv();
    char b[256];
    snprintf(b, sizeof b, "{\"kv_tiered\":false,\"pages_total\":%d,\"pages_in_use\":%d,\"page_bytes\":%zu}", kv.pages_total(), kv.pages_in_use(), kv.page_bytes());
    return b;
}
bool Engine::kv_tiered() const { return false; }
Engine::SeqTier Engine::seq_tier(int) const { return SeqTier(); }
void Engine::tier_unit_bytes(size_t * kv_page, size_t * state) const { *kv_page = native_->gpu->kv().page_bytes(); *state = 0; }
bool Engine::kv_fits(const std::vector<int> & seqs, const std::vector<int> & new_positions) const { return native_->gpu->kv().step_fits(seqs, new_positions); }
int64_t Engine::kv_free_positions() const {
    const auto & kv = native_->gpu->kv();
    return (int64_t) (kv.pages_total() - kv.pages_in_use()) * native_->page_len;
}

bool Engine::candidates(int i, int k, std::vector<Token> * ids, std::vector<float> * vals) const {
    Native & n = *native_;
    static const bool on = !(getenv("HOUSHO_GPU_SAMPLING") && atoi(getenv("HOUSHO_GPU_SAMPLING")) == 0);
    if (!on || i < 0 || i >= (int) n.out_row.size() || n.out_row[i] < 0) return false;
    const int32_t * r = n.gpu->candidates(n.out_row[i], k);
    if (!r) return false;
    const int cap = housho::native::cuda::MuseGpu::kCandCap;
    ids->assign(r + 1, r + 1 + r[0]);
    vals->resize(r[0]);
    std::memcpy(vals->data(), r + 1 + cap, (size_t) r[0] * 4);
    return true;
}

const float * Engine::logits(int i) const {
    Native & n = *native_;
    if (i < 0 || i >= (int) n.out_row.size() || n.out_row[i] < 0) return nullptr;
    std::vector<float> & row = n.logits[n.out_row[i]];
    if (row.empty()) {
        row.resize(n_vocab_);
        n.gpu->read_logits(n.out_row[i], row.data());
    }
    return row.data();
}

void Engine::seq_copy(int src, int dst) {
    MuseGpu & gpu = *native_->gpu;
    if (gpu.position(dst) != 0) gpu.release(dst);
    if (gpu.position(src) == 0) return; // nothing to share yet
    gpu.fork(src, dst);                 // pages and the state snapshot are shared, copied on write
    if (native_->kv_check) gpu.kv().check();
}

void Engine::seq_remove(int seq) {
    native_->gpu->release(seq);
    if (native_->kv_check) native_->gpu->kv().check();
}

int Engine::seq_pos_max(int seq) const { return native_->gpu->position(seq) - 1; }

size_t Engine::seq_state_bytes(int seq) const {
    const MuseGpu & gpu = *native_->gpu;
    const size_t pages = ((size_t) gpu.position(seq) + native_->page_len - 1) / native_->page_len;
    return pages * gpu.kv().page_bytes();
}

std::map<std::string, size_t> Engine::memory_breakdown() const {
    std::map<std::string, size_t> out;
    out["CUDA0.model"] = native_->gpu->weight_bytes();
    out["CUDA0.context"] = native_->gpu->kv().bytes();
    return out;
}

}  // namespace housho
