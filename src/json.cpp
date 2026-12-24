// SPDX-License-Identifier: Apache-2.0
#include "json.h"
#include <cmath>

Json::Json(double v) : type(NUM) {
    if (!std::isfinite(v)) { type = NUL; return; }
    s = strf("%.15g", v);
}
void Json::quote(std::string & r, const std::string & s) {
    r += '"';
    for (size_t i = 0; i < s.size(); i++) {
        const u8 c = (u8) s[i];
        switch (c) {
            case '"': r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n"; break;
            case '\r': r += "\\r"; break;
            case '\t': r += "\\t"; break;
            case '\b': r += "\\b"; break;
            case '\f': r += "\\f"; break;
            default:
                if (c < 0x20) { r += strf("\\u%04x", c); break; }
                if (c < 0x80) { r += (char) c; break; }
                // UTF-8, checked: broken sequences become the replacement character
                size_t n = c >= 0xc2 && c < 0xe0 ? 2 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xf0 && c < 0xf5 ? 4 : 0;
                for (size_t k = 1; k < n; k++) if (i + k >= s.size() || ((u8) s[i + k] & 0xc0) != 0x80) n = 0;
                if (n == 3 && ((c == 0xe0 && (u8) s[i + 1] < 0xa0) || (c == 0xed && (u8) s[i + 1] >= 0xa0))) n = 0;
                if (n == 4 && ((c == 0xf0 && (u8) s[i + 1] < 0x90) || (c == 0xf4 && (u8) s[i + 1] >= 0x90))) n = 0;
                if (!n) { r += "\xef\xbf\xbd"; break; }
                r.append(s, i, n);
                i += n - 1;
        }
    }
    r += '"';
}
void Json::write(std::string & r, bool sp) const {
    switch (type) {
        case NUL: r += "null"; break;
        case BOOL: r += b ? "true" : "false"; break;
        case NUM: r += s; break;
        case STR: quote(r, s); break;
        case ARR:
            r += '[';
            for (size_t i = 0; i < a.size(); i++) { if (i) r += sp ? ", " : ","; a[i].write(r, sp); }
            r += ']';
            break;
        case OBJ:
            r += '{';
            for (size_t i = 0; i < o.size(); i++) { if (i) r += sp ? ", " : ","; quote(r, o[i].first); r += sp ? ": " : ":"; o[i].second.write(r, sp); }
            r += '}';
            break;
    }
}

namespace {
struct Reader {
    const std::string & t;
    size_t i = 0;
    [[noreturn]] void bad(const char * what) const { KIRA_FAIL("invalid JSON at byte %zu: %s", i, what); }
    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\n' || t[i] == '\r' || t[i] == '\t')) i++; }
    bool word(const char * w) { const size_t n = strlen(w); if (t.compare(i, n, w)) return false; i += n; return true; }
    u32 hex4() {
        if (i + 4 > t.size()) bad("short \\u escape");
        u32 v = 0;
        for (int k = 0; k < 4; k++) {
            const char c = t[i++];
            v = v << 4 | (u32) (c >= '0' && c <= '9' ? c - '0' : (c | 32) >= 'a' && (c | 32) <= 'f' ? (c | 32) - 'a' + 10 : 99);
            if (v > 0xffff) bad("bad \\u escape");
        }
        return v;
    }
    static void put(std::string & s, u32 c) {
        if (c < 0x80) s += (char) c;
        else if (c < 0x800) { s += (char) (0xc0 | c >> 6); s += (char) (0x80 | (c & 63)); }
        else if (c < 0x10000) { s += (char) (0xe0 | c >> 12); s += (char) (0x80 | (c >> 6 & 63)); s += (char) (0x80 | (c & 63)); }
        else { s += (char) (0xf0 | c >> 18); s += (char) (0x80 | (c >> 12 & 63)); s += (char) (0x80 | (c >> 6 & 63)); s += (char) (0x80 | (c & 63)); }
    }
    std::string string() {
        std::string s;
        for (i++;;) {
            if (i >= t.size()) bad("open string");
            const char c = t[i++];
            if (c == '"') return s;
            if ((u8) c < 0x20) bad("control character in a string");
            if (c != '\\') { s += c; continue; }
            if (i >= t.size()) bad("open string");
            switch (t[i++]) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    u32 u = hex4();
                    if (u >= 0xd800 && u < 0xdc00 && t.compare(i, 2, "\\u") == 0) {
                        i += 2;
                        const u32 l = hex4();
                        if (l >= 0xdc00 && l < 0xe000) u = 0x10000 + ((u - 0xd800) << 10) + (l - 0xdc00);
                        else { put(s, 0xfffd); u = l; }
                    }
                    put(s, u >= 0xd800 && u < 0xe000 ? 0xfffd : u);
                    break;
                }
                default: bad("unknown escape");
            }
        }
    }
    Json value(int depth) {
        if (depth > 200) bad("nested too deeply");
        ws();
        if (i >= t.size()) bad("unexpected end");
        const char c = t[i];
        Json j;
        if (c == '{') {
            j.type = Json::OBJ;
            i++; ws();
            if (i < t.size() && t[i] == '}') { i++; return j; }
            for (;;) {
                ws();
                if (i >= t.size() || t[i] != '"') bad("expected a name");
                std::string k = string();
                ws();
                if (i >= t.size() || t[i++] != ':') bad("expected ':'");
                j.o.emplace_back(std::move(k), value(depth + 1));
                ws();
                if (i < t.size() && t[i] == ',') { i++; continue; }
                if (i < t.size() && t[i] == '}') { i++; return j; }
                bad("expected ',' or '}'");
            }
        }
        if (c == '[') {
            j.type = Json::ARR;
            i++; ws();
            if (i < t.size() && t[i] == ']') { i++; return j; }
            for (;;) {
                j.a.push_back(value(depth + 1));
                ws();
                if (i < t.size() && t[i] == ',') { i++; continue; }
                if (i < t.size() && t[i] == ']') { i++; return j; }
                bad("expected ',' or ']'");
            }
        }
        if (c == '"') { j.type = Json::STR; j.s = string(); return j; }
        if (word("true")) { j.type = Json::BOOL; j.b = true; return j; }
        if (word("false")) { j.type = Json::BOOL; return j; }
        if (word("null")) return j;
        const size_t a = i;
        auto digits = [&] { const size_t k = i; while (i < t.size() && t[i] >= '0' && t[i] <= '9') i++; return i > k; };
        if (t[i] == '-') i++;
        if (i + 1 < t.size() && t[i] == '0' && t[i + 1] >= '0' && t[i + 1] <= '9') bad("bad number");        // 0644: others would refuse it
        if (!digits()) bad("unexpected character");
        if (i < t.size() && t[i] == '.') { i++; if (!digits()) bad("bad number"); }
        if (i < t.size() && (t[i] | 32) == 'e') { i++; if (i < t.size() && (t[i] == '+' || t[i] == '-')) i++; if (!digits()) bad("bad number"); }
        j.type = Json::NUM;
        j.s = t.substr(a, i - a);
        return j;
    }
};
}  // namespace
Json Json::parse(const std::string & text) {
    Reader r{text};
    Json j = r.value(0);
    r.ws();
    if (r.i != text.size()) r.bad("text behind the value");
    return j;
}
