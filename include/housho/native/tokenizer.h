// Tokenizer and chat template of the model, implemented from the vocabulary in the model
// file: byte-level BPE ("gpt2") with the "inkling2" pre-tokenizer of Muse Glimmer (see
// Tokenizer::split in tokenizer.cpp for the pattern), ignore_merges, matched by a hand-written matcher (no regex engine). No text normalization is applied.
#pragma once

#include "housho/native/gguf.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace housho::native {

class Tokenizer {
  public:
    explicit Tokenizer(const Gguf & g);

    // parse_special: control tokens written in the text (<|im_start|> ...) become their
    // ids; otherwise they are tokenized as plain text. User-defined tokens always match.
    std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const;
    // The bytes of the tokens. Special tokens are written as their text when render_special.
    std::string decode(const std::vector<int32_t> & ids, bool render_special = true) const;
    std::string piece(int32_t id, bool render_special = true) const;

    int32_t id_of(const std::string & special) const; // -1 when absent
    int32_t eos() const { return eos_; }
    int32_t bos() const { return bos_; }
    int n_vocab() const { return (int) text_.size(); }
    bool is_special(int32_t id) const { return type_[id] != 1; }

    // The pre-tokenizer alone (for tests): the pieces of a text without special tokens.
    static std::vector<std::string_view> split(std::string_view text);

  private:
    void bpe(std::string_view piece, std::vector<int32_t> & out) const;
    std::vector<std::string> text_;   // token text as stored (byte-level alphabet)
    std::vector<std::string> bytes_;  // decoded bytes of each ordinary token
    std::vector<uint8_t> type_;
    std::unordered_map<std::string, int32_t> id_;
    std::unordered_map<std::string, int32_t> rank_; // "left right" -> merge rank
    std::vector<std::pair<std::string, int32_t>> special_control_, special_user_; // longest first
    int32_t eos_ = -1, bos_ = -1;
    mutable std::unordered_map<std::string, std::vector<int32_t>> cache_; // guarded by cache_mu_: encode may run on any thread
    mutable std::mutex cache_mu_;
};

// ---- chat template (the template of the model file, implemented directly)

struct ToolCall {
    std::string name;
    // argument name -> value as the template prints it: a string argument verbatim, true/false/null as such, any
    // other value as JSON text (json.dumps(v, ensure_ascii=False))
    std::vector<std::pair<std::string, std::string>> arguments;
};

// In the content of a message, this stands for one attached image (the template prints <|patch|> for it). Text the caller
// does not control must not contain it.
inline constexpr const char * kImageMarker = "\x01IMG\x02";

struct ChatMessage {
    std::string role; // system | developer | user | assistant | tool
    std::string content;
    std::string reasoning_content; // assistant: printed as a message to "self"
    std::vector<ToolCall> tool_calls;
    std::string name;      // tool: the name of the function that was called
    std::string recipient; // assistant: "user" (default), "self", "commentary" or a tool name
    int end_turn = -1;     // assistant, recipient other than user/self/commentary: -1 undefined, 0, 1
    std::string timestamp; // user: printed as "[timestamp] " when not empty
};

struct ToolDef {
    std::string name, description;
    std::string parameters_json; // the JSON schema as json.dumps prints it; empty: no parameters
};

struct ChatOptions {
    std::vector<ToolDef> tools;
    bool add_generation_prompt = true;
    std::string reasoning_effort;               // "" (default xhigh), xhigh, high, medium, low
    std::string cutoff_date = "2026-02-28";
    std::string current_date;                   // "" : the line is left out
};

// The prompt text, starting with <|begin_of_text|> (the tokenizer adds no BOS of its own). Throws
// std::runtime_error where the template raises an exception.
std::string render_chat(const std::vector<ChatMessage> & messages, const ChatOptions & o = {});

} // namespace housho::native
