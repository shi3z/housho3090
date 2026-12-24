#include "housho/native/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <stdexcept>

namespace housho::native {

namespace {

#include "unicode_tables.inc"

template <size_t N> bool in_table(const uint32_t (&t)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp > t[mid][1]) lo = mid + 1;
        else hi = mid;
    }
    return lo < N && cp >= t[lo][0];
}
bool is_l(uint32_t c) { return in_table(kUniL, c); }
bool is_m(uint32_t c) { return in_table(kUniM, c); }
bool is_n(uint32_t c) { return in_table(kUniN, c); }
bool is_ws(uint32_t c) { return in_table(kUniWs, c); }
bool is_nl(uint32_t c) { return c == '\r' || c == '\n'; }

// One code point of UTF-8 at p; invalid bytes are returned as single units above the
// Unicode range so that they fall into the "other" class and stay one byte long.
uint32_t next_cp(std::string_view s, size_t p, size_t & len) {
    const unsigned char c = (unsigned char) s[p];
    auto cont = [&](size_t k) { return p + k < s.size() && ((unsigned char) s[p + k] & 0xc0) == 0x80; };
    if (c < 0x80) return len = 1, c;
    if ((c & 0xe0) == 0xc0 && cont(1)) return len = 2, ((uint32_t) (c & 0x1f) << 6) | ((unsigned char) s[p + 1] & 0x3f);
    if ((c & 0xf0) == 0xe0 && cont(1) && cont(2))
        return len = 3, ((uint32_t) (c & 0x0f) << 12) | (((uint32_t) (unsigned char) s[p + 1] & 0x3f) << 6) | ((unsigned char) s[p + 2] & 0x3f);
    if ((c & 0xf8) == 0xf0 && cont(1) && cont(2) && cont(3))
        return len = 4, ((uint32_t) (c & 0x07) << 18) | (((uint32_t) (unsigned char) s[p + 1] & 0x3f) << 12) | (((uint32_t) (unsigned char) s[p + 2] & 0x3f) << 6) |
                            ((unsigned char) s[p + 3] & 0x3f);
    return len = 1, 0x110000u + c;
}

void put_utf8(std::string & o, uint32_t cp) {
    if (cp < 0x80) o += (char) cp;
    else if (cp < 0x800) o += (char) (0xc0 | (cp >> 6)), o += (char) (0x80 | (cp & 0x3f));
    else if (cp < 0x10000) o += (char) (0xe0 | (cp >> 12)), o += (char) (0x80 | ((cp >> 6) & 0x3f)), o += (char) (0x80 | (cp & 0x3f));
    else o += (char) (0xf0 | (cp >> 18)), o += (char) (0x80 | ((cp >> 12) & 0x3f)), o += (char) (0x80 | ((cp >> 6) & 0x3f)), o += (char) (0x80 | (cp & 0x3f));
}

// The byte-level alphabet of GPT-2: printable bytes are themselves, the others are moved
// to U+0100 and up in order.
struct ByteAlphabet {
    uint32_t cp[256];
    std::string utf8[256];
    std::unordered_map<uint32_t, uint8_t> back;
    ByteAlphabet() {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool keep = (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) || (b >= 0xae && b <= 0xff);
            cp[b] = keep ? (uint32_t) b : (uint32_t) (256 + n++);
            put_utf8(utf8[b], cp[b]);
            back[cp[b]] = (uint8_t) b;
        }
    }
};
const ByteAlphabet & alphabet() {
    static const ByteAlphabet a;
    return a;
}

} // namespace

// The split pattern of Muse Glimmer (tokenizer.json), one alternative after the other at each position (leftmost
// match, first alternative that matches, greedy with backtracking as in the regex):
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string_view> Tokenizer::split(std::string_view s) {
    std::vector<uint32_t> cp;
    std::vector<size_t> at;
    for (size_t p = 0; p < s.size();) {
        size_t len;
        cp.push_back(next_cp(s, p, len));
        at.push_back(p);
        p += len;
    }
    at.push_back(s.size());
    const size_t n = cp.size();
    auto lower = [&](size_t i) -> uint32_t { return i < n ? (cp[i] >= 'A' && cp[i] <= 'Z' ? cp[i] + 32 : cp[i]) : 0; };
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    auto up = [&](size_t j) { return j < n && (in_table(kUniLu, cp[j]) || in_table(kUniLt, cp[j]) || in_table(kUniLm, cp[j]) || in_table(kUniLo, cp[j]) || is_m(cp[j])); };
    auto lo = [&](size_t j) { return j < n && (in_table(kUniLl, cp[j]) || in_table(kUniLm, cp[j]) || in_table(kUniLo, cp[j]) || is_m(cp[j])); };
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)? at j: the end of the suffix, or j
    auto contraction = [&](size_t j) -> size_t {
        if (j >= n || cp[j] != '\'') return j;
        const uint32_t a = lower(j + 1), b = lower(j + 2);
        if (a == 's' || a == 0x17f || a == 't' || a == 'm' || a == 'd') return j + 2; // (?i) folds U+017F to s
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return j + 3;
        return j;
    };
    // word alternative starting at j (after the optional prefix); upper_first: the second alternative. 0: no match
    auto word = [&](size_t j, bool second) -> size_t {
        size_t u = j;
        while (up(u)) ++u;
        if (!second) { // UP* LO+ : longest UP* first, give characters back until LO+ can start
            for (size_t k = u + 1; k-- > j;) {
                if (!lo(k)) continue;
                size_t e = k;
                while (lo(e)) ++e;
                return contraction(e);
            }
            return 0;
        }
        if (u == j) return 0; // UP+ LO*
        size_t e = u;
        while (lo(e)) ++e;
        return contraction(e);
    };
    std::vector<std::string_view> out;
    size_t i = 0;
    while (i < n) {
        size_t e = 0; // end of the match, 0: none yet
        for (int alt = 0; alt < 2 && !e; ++alt) {
            if (!is_nl(cp[i]) && !is_l(cp[i]) && !is_n(cp[i]) && i + 1 <= n) e = word(i + 1, alt == 1); // with the prefix character
            if (!e) e = word(i, alt == 1);
        }
        // \p{N}{1,3}
        if (!e && is_n(cp[i])) {
            e = i + 1;
            while (e < n && e - i < 3 && is_n(cp[e])) ++e;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
        if (!e) {
            auto other = [&](size_t j) { return j < n && !is_ws(cp[j]) && !is_l(cp[j]) && !is_n(cp[j]); };
            size_t j = i;
            if (cp[i] == ' ' && other(i + 1)) j = i + 1;
            if (other(j)) {
                while (other(j)) ++j;
                while (j < n && (is_nl(cp[j]) || cp[j] == '/')) ++j;
                e = j;
            }
        }
        if (!e && is_ws(cp[i])) {
            size_t j = i;
            while (j < n && is_ws(cp[j])) ++j;
            // \s*[\r\n]+ : up to the last line break of the whitespace run
            size_t k = j;
            while (k > i && !is_nl(cp[k - 1])) --k;
            if (k > i) e = k;
            // \s+(?!\S) : the run when the text ends there, else all but its last character
            else if (j == n) e = j;
            else if (j - i >= 2) e = j - 1;
            // \s+
            else e = j;
        }
        if (!e) e = i + 1; // not reachable: every character is in one of the classes
        out.push_back(s.substr(at[i], at[e] - at[i]));
        i = e;
    }
    return out;
}

Tokenizer::Tokenizer(const Gguf & g) {
    const auto & md = g.metadata();
    if (g.str("tokenizer.ggml.model") != "gpt2" || g.str("tokenizer.ggml.pre") != "inkling2")
        throw std::runtime_error("tokenizer: only the byte-level BPE of Muse Glimmer (pre-tokenizer \"inkling2\") is implemented");
    text_ = std::get<std::vector<std::string>>(md.at("tokenizer.ggml.tokens"));
    const auto & merges = std::get<std::vector<std::string>>(md.at("tokenizer.ggml.merges"));
    std::vector<int64_t> types;
    if (auto p = std::get_if<std::vector<int64_t>>(&md.at("tokenizer.ggml.token_type"))) types = *p;
    else
        for (auto v : std::get<std::vector<uint64_t>>(md.at("tokenizer.ggml.token_type"))) types.push_back((int64_t) v);
    if (types.size() != text_.size()) throw std::runtime_error("tokenizer: token types do not match the vocabulary");
    eos_ = (int32_t) g.u64("tokenizer.ggml.eos_token_id", (uint64_t) -1);
    bos_ = (int32_t) g.u64("tokenizer.ggml.bos_token_id", (uint64_t) -1);
    // add_bos_token is set in the file, but the Muse tokenizer adds no BOS itself: the chat template writes
    // <|begin_of_text|> and it is parsed as a special token.
    const ByteAlphabet & ab = alphabet();
    type_.resize(text_.size());
    bytes_.resize(text_.size());
    id_.reserve(text_.size() * 2);
    for (size_t i = 0; i < text_.size(); ++i) {
        type_[i] = (uint8_t) types[i];
        id_.emplace(text_[i], (int32_t) i);
        if (types[i] == 1) {
            for (size_t p = 0; p < text_[i].size();) {
                size_t len;
                const uint32_t c = next_cp(text_[i], p, len);
                auto it = ab.back.find(c);
                if (it == ab.back.end()) throw std::runtime_error("tokenizer: token outside the byte-level alphabet: " + text_[i]);
                bytes_[i] += (char) it->second;
                p += len;
            }
        } else {
            bytes_[i] = text_[i];
            if (types[i] == 3) special_control_.emplace_back(text_[i], (int32_t) i);
            if (types[i] == 4) special_user_.emplace_back(text_[i], (int32_t) i);
        }
    }
    rank_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) rank_.emplace(merges[i], (int32_t) i);
}

int32_t Tokenizer::id_of(const std::string & special) const {
    auto it = id_.find(special);
    return it == id_.end() ? -1 : it->second;
}

void Tokenizer::bpe(std::string_view piece, std::vector<int32_t> & out) const {
    const std::string key(piece);
    {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (auto it = cache_.find(key); it != cache_.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
    }
    const ByteAlphabet & ab = alphabet();
    {   // ignore_merges: a piece that is a token by itself is that token
        std::string whole;
        for (unsigned char b : piece) whole += ab.utf8[b];
        auto w = id_.find(whole);
        if (w != id_.end() && type_[w->second] == 1) {
            out.push_back(w->second);
            return;
        }
    }
    std::vector<std::string> sym;
    sym.reserve(piece.size());
    for (unsigned char b : piece) sym.push_back(ab.utf8[b]);
    // merge the adjacent pair of lowest rank, leftmost first, until none is left
    std::string k;
    while (sym.size() > 1) {
        int32_t best = INT32_MAX;
        size_t where = 0;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            k.assign(sym[i]);
            k += ' ';
            k += sym[i + 1];
            auto it = rank_.find(k);
            if (it != rank_.end() && it->second < best) best = it->second, where = i;
        }
        if (best == INT32_MAX) break;
        // all occurrences of this pair, left to right
        const std::string a = sym[where], b = sym[where + 1];
        std::vector<std::string> next;
        next.reserve(sym.size());
        for (size_t i = 0; i < sym.size(); ++i) {
            if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) next.push_back(a + b), ++i;
            else next.push_back(std::move(sym[i]));
        }
        sym.swap(next);
    }
    std::vector<int32_t> ids;
    for (const std::string & s : sym) {
        auto it = id_.find(s);
        if (it != id_.end() && type_[it->second] == 1) {
            ids.push_back(it->second);
            continue;
        }
        for (size_t p = 0; p < s.size();) { // a symbol without a token: its bytes
            size_t len;
            next_cp(s, p, len);
            auto bt = id_.find(s.substr(p, len));
            if (bt == id_.end()) throw std::runtime_error("tokenizer: byte without a token");
            ids.push_back(bt->second);
            p += len;
        }
    }
    out.insert(out.end(), ids.begin(), ids.end());
    std::lock_guard<std::mutex> lk(cache_mu_);
    if (cache_.size() < (1u << 20)) cache_.emplace(key, std::move(ids));
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    // split the text at special tokens, the longest tokens first
    struct Frag {
        std::string_view text;
        int32_t id; // >= 0: a special token
    };
    std::vector<std::pair<std::string, int32_t>> specials = special_user_;
    if (parse_special) specials.insert(specials.end(), special_control_.begin(), special_control_.end());
    std::stable_sort(specials.begin(), specials.end(), [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    std::vector<Frag> frags = {{text, -1}};
    for (const auto & sp : specials) {
        if (text.find(sp.first) == std::string_view::npos) continue;
        std::vector<Frag> next;
        for (const Frag & f : frags) {
            if (f.id >= 0) {
                next.push_back(f);
                continue;
            }
            size_t p = 0;
            for (;;) {
                const size_t q = f.text.find(sp.first, p);
                if (q == std::string_view::npos) break;
                if (q > p) next.push_back({f.text.substr(p, q - p), -1});
                next.push_back({f.text.substr(q, sp.first.size()), sp.second});
                p = q + sp.first.size();
            }
            if (p < f.text.size()) next.push_back({f.text.substr(p), -1});
        }
        frags.swap(next);
    }
    std::vector<int32_t> out;
    for (const Frag & f : frags) {
        if (f.id >= 0) {
            out.push_back(f.id);
            continue;
        }
        for (std::string_view piece : split(f.text)) bpe(piece, out);
    }
    return out;
}

std::string Tokenizer::piece(int32_t id, bool render_special) const {
    if (id < 0 || id >= (int32_t) bytes_.size()) throw std::out_of_range("tokenizer: token id out of range");
    if (type_[id] != 1 && !render_special) return "";
    return bytes_[id];
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids, bool render_special) const {
    std::string o;
    for (int32_t id : ids) o += piece(id, render_special);
    return o;
}

// ---- chat template (the Jinja template of the Muse Glimmer model file, implemented directly)

namespace {

// Python's str.strip()
std::string_view trim(std::string_view s) {
    auto ws = [](uint32_t c) { return is_ws(c) || (c >= 0x1c && c <= 0x1f); };
    size_t a = 0;
    while (a < s.size()) {
        size_t len;
        if (!ws(next_cp(s, a, len))) break;
        a += len;
    }
    size_t b = s.size();
    while (b > a) {
        size_t p = b - 1;
        while (p > a && ((unsigned char) s[p] & 0xc0) == 0x80) --p;
        size_t len;
        if (!ws(next_cp(s, p, len)) || p + len != b) break;
        b = p;
    }
    return s.substr(a, b - a);
}

std::string replace_all(std::string s, const std::string & from, const std::string & to) {
    std::string o;
    for (size_t p = 0;;) {
        const size_t q = s.find(from, p);
        if (q == std::string::npos) return o + s.substr(p);
        o += s.substr(p, q - p) + to;
        p = q + from.size();
    }
}

// esc(): neutralise control sequences in caller-supplied text
std::string esc(const std::string & v) {
    return replace_all(replace_all(replace_all(v, "<|", "< |"), "<image>", "< image>"), "<video>", "< video>");
}
// message text: like esc(), and the marker of an attached image becomes the placeholder token of the template
std::string esc_content(const std::string & v) { return replace_all(esc(v), kImageMarker, "<|patch|>"); }
std::string esc_header(const std::string & v) { return replace_all(replace_all(esc(v), "\r", " "), "\n", " "); }
std::string esc_attr(const std::string & v) {
    std::string r = esc_header(v);
    r = replace_all(r, "&", "&amp;");
    r = replace_all(r, "\"", "&quot;");
    r = replace_all(r, "'", "&#39;");
    r = replace_all(r, "<", "&lt;");
    return replace_all(r, ">", "&gt;");
}
// json.dumps(str, ensure_ascii=False)
std::string json_str(const std::string & v) {
    std::string o = "\"";
    for (unsigned char c : v) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        case '\b': o += "\\b"; break;
        case '\f': o += "\\f"; break;
        default:
            if (c < 0x20) {
                char b[8];
                snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else o += (char) c;
        }
    }
    return o + "\"";
}
// whether the JSON object text has a key at its top level
bool json_top_has_key(const std::string & j, const std::string & key) {
    int depth = 0;
    for (size_t i = 0; i < j.size(); ++i) {
        const char c = j[i];
        if (c == '"') {
            size_t e = i + 1;
            while (e < j.size() && j[e] != '"') e += j[e] == '\\' ? 2 : 1;
            if (depth == 1) {
                size_t k = e + 1;
                while (k < j.size() && (j[k] == ' ' || j[k] == '\n')) ++k;
                if (k < j.size() && j[k] == ':' && j.substr(i + 1, e - i - 1) == key) return true;
            }
            i = e;
        } else if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') --depth;
    }
    return false;
}

std::string fn_line(const ToolDef & t) {
    std::string p(trim(t.parameters_json));
    if (p.empty() || p == "{}") p = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    else if (p.front() == '{' && !json_top_has_key(p, "additionalProperties")) p = p.substr(0, p.size() - 1) + ", \"additionalProperties\": false}";
    return "\n{\"name\": " + esc(json_str(t.name)) + ", \"description\": " + esc(json_str(t.description)) + ", \"parameters\": " + esc(p) + "}";
}

std::string render_tool_defs(const std::vector<ToolDef> & tools) {
    std::string o =
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. "
        "The output is not expected to be valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n";
    std::string fns;
    for (const ToolDef & t : tools) fns += fn_line(t);
    o += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas" + fns + "\n\n";
    o += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
         "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
         "to=example_tool_name_1.example_function_name_1\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
         "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "to=example_tool_name_2.example_function_name_2\n\n"
         "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
         "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
         "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
         "</atem:invoke>\n</atem:function_calls>\n\n"
         "Tool Use Constraints:\n"
         "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
    return o;
}

std::string render_valid_recipients(const std::vector<ToolDef> & tools) {
    std::vector<std::string> recipients = {"\"self\"", "\"commentary\""};
    std::string o = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
    if (!tools.empty()) {
        recipients.push_back("\"" + esc_header("[func_name] (e.g., " + tools[0].name + ")") + "\"");
        o += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    o += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    std::string list;
    for (size_t i = 0; i < recipients.size(); ++i) list += (i ? ", " : "") + recipients[i];
    return o + "\n# Valid recipients: " + list + ".";
}

std::string render_atem(const ToolCall & tc) {
    std::string o = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(tc.name) + "\">\n";
    for (const auto & a : tc.arguments) o += "<atem:parameter name=\"" + esc_attr(a.first) + "\">" + esc(a.second) + "</atem:parameter>\n";
    return o + "</atem:invoke>\n</atem:function_calls>";
}

} // namespace

std::string render_chat(const std::vector<ChatMessage> & messages, const ChatOptions & o) {
    if (messages.empty()) throw std::runtime_error("No messages provided.");
    static const std::pair<const char *, int> kEffort[] = {{"low", 8}, {"medium", 32}, {"high", 256}, {"xhigh", 512}};
    const std::string effort = o.reasoning_effort.empty() ? "xhigh" : o.reasoning_effort;
    int strength = -1;
    for (const auto & e : kEffort)
        if (effort == e.first) strength = e.second;
    if (strength < 0) throw std::runtime_error("Unsupported reasoning_effort: " + effort + ". Expected one of: low, medium, high, xhigh.");

    std::string instructions;
    size_t first = 0;
    if (messages[0].role == "system" || messages[0].role == "developer") {
        instructions = esc_content(messages[0].content);
        for (const char * w : {"Reasoning effort", "Reasoning Effort", "reasoning effort", "REASONING EFFORT"})
            instructions = replace_all(instructions, w, replace_all(replace_all(replace_all(w, "Effort", "Strength"), "effort", "strength"), "EFFORT", "STRENGTH"));
        first = 1;
    }
    std::vector<std::string> parts = {"You are an open source large language model trained by Meta Superintelligence Labs", "Knowledge cutoff: " + o.cutoff_date + "."};
    if (!o.current_date.empty()) parts.push_back("Current date: " + o.current_date + ".");
    if (!instructions.empty()) parts.push_back(instructions);
    if (!o.tools.empty()) parts.push_back(std::string(trim(render_tool_defs(o.tools))));
    std::string lowered = instructions;
    for (char & c : lowered) c = (char) tolower((unsigned char) c);
    if (lowered.find("reasoning strength:") == std::string::npos) parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    parts.push_back(std::string(trim(render_valid_recipients(o.tools))));

    std::string out = "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < parts.size(); ++i) out += (i ? "\n\n" : "") + parts[i];
    out += "<|eot|>";
    for (size_t i = first; i < messages.size(); ++i) {
        const ChatMessage & m = messages[i];
        const bool last = i + 1 == messages.size();
        const std::string end_token = (!last && messages[i + 1].role == m.role) ? "<|eom|>" : "<|eot|>";
        if (m.role == "system" || m.role == "developer") {
            out += "<|start|>" + m.role + "<|message|>" + esc_content(m.content) + "<|eot|>";
        } else if (m.role == "user") {
            out += "<|start|>user<|message|>";
            if (!m.timestamp.empty()) out += "[" + esc_header(m.timestamp) + "] ";
            out += esc_content(m.content) + "<|eot|>";
        } else if (m.role == "tool") {
            if (m.name.empty()) throw std::runtime_error("tool message has no name and no matching tool_call_id");
            out += "<|start|>tool " + esc_header(m.name) + "<|message|><tool_output name=\"" + esc_attr(m.name) + "\">\n" + esc_content(m.content) + "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) out += "<|start|>assistant to=self<|message|>" + esc(m.reasoning_content) + "<|eom|>";
            const std::string body = esc_content(m.content);
            if (!m.tool_calls.empty()) {
                if (!body.empty()) out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                    out += "<|start|>assistant to=" + esc_header(m.tool_calls[k].name) + "<|message|>" + render_atem(m.tool_calls[k]);
                    out += k + 1 == m.tool_calls.size() ? end_token : "<|eom|>";
                }
            } else if (!body.empty() || m.reasoning_content.empty()) {
                const std::string recipient = m.recipient.empty() ? "user" : m.recipient;
                bool end_turn = false;
                if (recipient == "user") end_turn = true;
                else if (recipient != "self" && recipient != "commentary") end_turn = m.end_turn == 1;
                out += "<|start|>assistant to=" + esc_header(recipient) + "<|message|>" + body + (end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }
    if (o.add_generation_prompt) out += "<|start|>assistant";
    return out;
}

} // namespace housho::native
