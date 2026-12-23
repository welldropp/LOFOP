// Readers for the JSON values LOFOP's exporter stores in an ONNX graph's
// metadata_props (lofop.class_names, lofop.image_size, ...).
//
// The exporter writes them with Python's json.dumps, so this only needs the
// small subset that produces: strings, a list of strings, an integer, and a
// fraction. Pulling in a JSON library for that would add a dependency to every
// SDK build; these readers are self-contained and compiled with or without ONNX Runtime, which
// also lets the test suite cover them in every build.

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

#include "lofop/lofop.hpp"

namespace lofop {
namespace {

void skip_space(const std::string& text, std::size_t& pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
}

void append_utf8(std::string& out, uint32_t code) {
    if (code < 0x80) {
        out += static_cast<char>(code);
    } else if (code < 0x800) {
        out += static_cast<char>(0xC0 | (code >> 6));
        out += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        out += static_cast<char>(0xE0 | (code >> 12));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (code >> 18));
        out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code & 0x3F));
    }
}

bool read_hex4(const std::string& text, std::size_t& pos, uint32_t& value) {
    if (pos + 4 > text.size()) {
        return false;
    }
    value = 0;
    for (int i = 0; i < 4; ++i) {
        const char c = text[pos++];
        value <<= 4;
        if (c >= '0' && c <= '9') {
            value |= static_cast<uint32_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            value |= static_cast<uint32_t>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            value |= static_cast<uint32_t>(c - 'A' + 10);
        } else {
            return false;
        }
    }
    return true;
}

// Read one JSON string starting at text[pos] == '"'; false when malformed.
bool read_string(const std::string& text, std::size_t& pos, std::string& out) {
    if (pos >= text.size() || text[pos] != '"') {
        return false;
    }
    ++pos;
    out.clear();
    while (pos < text.size()) {
        const char c = text[pos++];
        if (c == '"') {
            return true;
        }
        if (c != '\\') {
            out += c;  // raw UTF-8 bytes pass through (json.dumps ensure_ascii=False)
            continue;
        }
        if (pos >= text.size()) {
            return false;
        }
        const char escape = text[pos++];
        switch (escape) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t code = 0;
                if (!read_hex4(text, pos, code)) {
                    return false;
                }
                // A UTF-16 surrogate pair encodes one code point above U+FFFF.
                if (code >= 0xD800 && code <= 0xDBFF && pos + 1 < text.size() &&
                    text[pos] == '\\' && text[pos + 1] == 'u') {
                    std::size_t next = pos + 2;
                    uint32_t low = 0;
                    if (read_hex4(text, next, low) && low >= 0xDC00 && low <= 0xDFFF) {
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                        pos = next;
                    }
                }
                if (code >= 0xD800 && code <= 0xDFFF) {
                    code = 0xFFFD;  // lone surrogate: replacement character
                }
                append_utf8(out, code);
                break;
            }
            default:
                return false;
        }
    }
    return false;  // unterminated
}

}  // namespace

std::vector<std::string> parse_json_string_list(const std::string& json) {
    std::vector<std::string> values;
    std::size_t pos = 0;
    skip_space(json, pos);
    if (pos >= json.size() || json[pos] != '[') {
        return {};
    }
    ++pos;
    skip_space(json, pos);
    if (pos < json.size() && json[pos] == ']') {
        ++pos;
        skip_space(json, pos);
        return pos == json.size() ? values : std::vector<std::string>{};
    }
    while (true) {
        skip_space(json, pos);
        std::string value;
        if (!read_string(json, pos, value)) {
            return {};
        }
        values.push_back(std::move(value));
        skip_space(json, pos);
        if (pos < json.size() && json[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < json.size() && json[pos] == ']') {
            ++pos;
            break;
        }
        return {};
    }
    skip_space(json, pos);
    return pos == json.size() ? values : std::vector<std::string>{};
}

std::string parse_json_string(const std::string& json) {
    std::size_t pos = 0;
    skip_space(json, pos);
    std::string value;
    if (!read_string(json, pos, value)) {
        return {};
    }
    skip_space(json, pos);
    return pos == json.size() ? value : std::string();
}

namespace {

// Skip one JSON value of any kind starting at text[pos]; false when malformed.
bool skip_value(const std::string& text, std::size_t& pos) {
    skip_space(text, pos);
    if (pos >= text.size()) {
        return false;
    }
    if (text[pos] == '"') {
        std::string ignored;
        return read_string(text, pos, ignored);
    }
    if (text[pos] == '[' || text[pos] == '{') {
        int depth = 0;
        while (pos < text.size()) {
            const char c = text[pos];
            if (c == '"') {
                std::string ignored;
                if (!read_string(text, pos, ignored)) {
                    return false;
                }
                continue;
            }
            if (c == '[' || c == '{') {
                ++depth;
            } else if (c == ']' || c == '}') {
                --depth;
                if (depth == 0) {
                    ++pos;
                    return true;
                }
            }
            ++pos;
        }
        return false;
    }
    // A number, true, false or null: run to the next delimiter.
    const std::size_t start = pos;
    while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(text[pos]))) {
        ++pos;
    }
    return pos > start;
}

}  // namespace

std::string parse_json_object_string(const std::string& json, const std::string& key) {
    std::size_t pos = 0;
    skip_space(json, pos);
    if (pos >= json.size() || json[pos] != '{') {
        return {};
    }
    ++pos;
    skip_space(json, pos);
    if (pos < json.size() && json[pos] == '}') {
        return {};
    }
    while (pos < json.size()) {
        skip_space(json, pos);
        std::string name;
        if (!read_string(json, pos, name)) {
            return {};
        }
        skip_space(json, pos);
        if (pos >= json.size() || json[pos] != ':') {
            return {};
        }
        ++pos;
        skip_space(json, pos);
        if (name == key && pos < json.size() && json[pos] == '"') {
            std::string value;
            return read_string(json, pos, value) ? value : std::string();
        }
        if (!skip_value(json, pos)) {
            return {};
        }
        skip_space(json, pos);
        if (pos < json.size() && json[pos] == ',') {
            ++pos;
            continue;
        }
        return {};  // '}' (key not found) or malformed
    }
    return {};
}

ModelContract parse_model_contract(const std::string& preprocess, const std::string& box_format,
                                   const std::string& box_units, const std::string& score_kind) {
    ModelContract contract;
    contract.resize = parse_json_object_string(preprocess, "resize");
    contract.box_format = parse_json_string(box_format);
    contract.box_units = parse_json_string(box_units);
    contract.score_kind = parse_json_string(score_kind);
    return contract;
}

std::string unsupported_contract(const ModelContract& contract) {
    // Each field is checked only when the model states it: exports from
    // before these keys existed are LOFOP's own letterbox / xyxy graphs.
    if (!contract.resize.empty() && contract.resize != "letterbox") {
        return "it expects '" + contract.resize +
               "' preprocessing, but the C++ SDK letterboxes every input";
    }
    if (!contract.box_format.empty() && contract.box_format != "xyxy") {
        return "its boxes are '" + contract.box_format +
               "', but the C++ SDK decodes xyxy corners";
    }
    if (!contract.box_units.empty() && contract.box_units != "pixels") {
        return "its boxes are in '" + contract.box_units +
               "' units, but the C++ SDK expects input pixels";
    }
    if (!contract.score_kind.empty() && contract.score_kind != "probabilities") {
        return "its scores are '" + contract.score_kind +
               "', but the C++ SDK expects probabilities";
    }
    return {};
}

int parse_json_positive_int(const std::string& json) {
    std::size_t pos = 0;
    skip_space(json, pos);
    const std::size_t start = pos;
    long long value = 0;
    while (pos < json.size() && std::isdigit(static_cast<unsigned char>(json[pos]))) {
        value = value * 10 + (json[pos] - '0');
        if (value > 1000000) {
            return 0;
        }
        ++pos;
    }
    if (pos == start) {
        return 0;
    }
    skip_space(json, pos);
    if (pos != json.size()) {
        return 0;  // a float, a list, a string... not a side length
    }
    return static_cast<int>(value);
}

float parse_json_fraction(const std::string& json) {
    // The classic locale reads "0.6" the same way whatever the host program set.
    std::istringstream stream(json);
    stream.imbue(std::locale::classic());
    double value = 0.0;
    if (!(stream >> value) || !(value >= 0.0 && value <= 1.0)) {
        return -1.0f;
    }
    stream >> std::ws;
    return stream.eof() ? static_cast<float>(value) : -1.0f;
}

}  // namespace lofop
