// SPDX-License-Identifier: Apache-2.0 AND MIT
#include "chat.h"
#include "picture.h"
#include <algorithm>

#define DSML "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c"            // ｜DSML｜
static const char * BOS = "<\xef\xbd\x9c" "begin\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
static const char * EOS = "<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>";
static const char * SYSTEM = "<\xef\xbd\x9cSystem\xef\xbd\x9c>";
static const char * USER = "<\xef\xbd\x9cUser\xef\xbd\x9c>";
static const char * ASSISTANT = "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";

namespace {
struct Writer {                                   // neighbouring pieces of text are tokenised together
    const Tokenizer & t;
    std::vector<int> ids;
    std::string open;
    void flush() { if (!open.empty()) t.plain(open, ids); open.clear(); }
    void text(const std::string & s) { open += s; }                   // of the user or the model: taken literally
    void form(const std::string & s) {                                // of the format: may hold special tokens
        for (size_t i = 0; i < s.size();) {
            const int id = t.special_at(s, i);
            if (id < 0) { open += s[i++]; continue; }
            flush();
            ids.push_back(id);
            i += t.bytes(id).size();
        }
    }
};
}  // namespace

static std::string text_of(const Json * c) {      // a string, or a list of text blocks
    if (!c || c->is(Json::NUL)) return "";
    if (c->is(Json::STR)) return c->s;
    KIRA_CHECK(c->is(Json::ARR), "message content must be a string or a list");
    std::string r;
    for (size_t i = 0; i < c->a.size(); i++) {
        const Json & p = c->a[i];
        const std::string ty = p.str("type", p.is(Json::STR) ? "text" : "");
        KIRA_CHECK(ty == "text" || ty == "input_text" || ty == "output_text", "content of type '%s' is not supported%s", ty.c_str(), is_picture(p) ? " here" : "");
        if (i) r += "\n\n";
        r += p.is(Json::STR) ? p.s : p.str("text");
    }
    return r;
}
// Text and pictures of a message.  Pictures stand between the texts like another piece of text.
static void write_content(Writer & w, const Json * c, const PictureTokens & pictures) {
    if (!c || !c->is(Json::ARR) || std::none_of(c->a.begin(), c->a.end(), is_picture)) { w.text(text_of(c)); return; }
    KIRA_CHECK(pictures, "this server cannot see pictures: it was started without the vision file (--mmproj)");
    for (size_t i = 0; i < c->a.size(); i++) {
        if (i) w.text("\n\n");
        if (is_picture(c->a[i])) { w.flush(); const std::vector<int> v = pictures(c->a[i]); w.ids.insert(w.ids.end(), v.begin(), v.end()); continue; }
        Json one = Json::array();
        one.add(c->a[i]);
        w.text(text_of(&one));
    }
}
static Json arguments_of(const Json & f) {
    const Json * a = f.get("arguments");
    if (!a) return Json::object();
    Json v = *a;
    for (int i = 0; i < 2 && v.is(Json::STR); i++) {
        if (v.s.find_first_not_of(" \t\r\n") == std::string::npos) return Json::object();
        try { v = Json::parse(v.s); } catch (const std::exception &) { break; }
    }
    if (!v.is(Json::OBJ)) { Json o = Json::object(); o.set("arguments", v); return o; }
    return v;
}
static void write_tools(Writer & w, const Json & tools) {
    w.form("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<" DSML " calls>\" block like the following:\n\n"
           "<" DSML " calls>\n<" DSML " invoke name=\"$TOOL_NAME\">\n<" DSML " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</" DSML " parameter>\n...\n"
           "</" DSML " invoke>\n<" DSML " invoke name=\"$TOOL_NAME2\">\n...\n</" DSML " invoke>\n</" DSML " calls>\n\n"
           "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
           "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
           "Otherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n");
    for (size_t i = 0; i < tools.a.size(); i++) {
        const Json * f = tools.a[i].get("function");
        if (i) w.text("\n");
        w.text((f ? *f : tools.a[i]).dump(true));
    }
    w.form("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

int effort_of(const std::string & s) {
    if (s == "minimal" || s == "low") return 50;
    if (s == "medium" || s == "high" || s == "xhigh") return 75;
    if (s == "max") return 100;
    char * e;
    const long v = strtol(s.c_str(), &e, 10);
    return !s.empty() && !*e && v >= 1 && v <= 100 ? (int) v : 0;
}
std::vector<int> chat_prompt(const Tokenizer & t, const Json & msgs, const Json * tools, const ChatOptions & o, const PictureTokens & pictures) {
    KIRA_CHECK(msgs.is(Json::ARR) && !msgs.a.empty(), "messages must be a list with at least one entry");
    if (tools && (!tools->is(Json::ARR) || tools->a.empty())) tools = nullptr;
    const int n = (int) msgs.a.size();
    enum Role { SYS, USR, TOOL, ASS };
    std::vector<Role> role;
    int last_user = -1;
    for (int i = 0; i < n; i++) {
        const std::string r = msgs.a[(size_t) i].str("role");
        KIRA_CHECK(r == "system" || r == "developer" || r == "user" || r == "tool" || r == "assistant", "message %d has the unknown role '%s'", i, r.c_str());
        role.push_back(r == "user" ? USR : r == "tool" ? TOOL : r == "assistant" ? ASS : SYS);
        if (role.back() == USR || (role.back() == SYS && i && !(o.aside && i == n - 1))) last_user = i;
    }
    // earlier reasoning is left out, except when there are tools
    auto reasons = [&](int i) { return o.think && (tools || i >= last_user); };
    Writer w{t, {}, ""};
    w.form(BOS);
    const bool sys = role[0] == SYS;
    if (sys || tools || o.think || !o.schema.empty()) w.form(SYSTEM);
    if (o.think) w.text(strf("Reasoning Effort: %d (range 1-100, the higher the value, the more thorough the reasoning)\n\n", vmin(100, vmax(1, o.effort))));
    if (sys) write_content(w, msgs.a[0].get("content"), pictures);
    if (tools) { w.text("\n\n"); write_tools(w, *tools); }
    if (!o.schema.empty()) w.text("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" + o.schema);

    std::vector<std::string> call_ids;            // of the last assistant message
    for (int i = sys; i < n; i++) {
        const Json & m = msgs.a[(size_t) i];
        if (role[(size_t) i] == ASS) {
            const bool last = i == n - 1;         // a started answer that the model shall continue
            const std::string why = m.str("reasoning_content", m.str("reasoning")), said = text_of(m.get("content"));
            const Json * calls = m.get("tool_calls");
            if (calls && (!calls->is(Json::ARR) || calls->a.empty())) calls = nullptr;
            if (reasons(i)) {
                w.text(why);
                if (!last || !said.empty() || calls) w.form("</think>");
            }
            w.text(said);
            call_ids.clear();
            if (calls) {
                w.form("\n\n<" DSML " calls>\n");
                for (size_t k = 0; k < calls->a.size(); k++) {
                    const Json & c = calls->a[k], & f = c.get("function") ? *c.get("function") : c;
                    call_ids.push_back(c.str("id"));
                    if (k) w.text("\n");
                    w.form("<" DSML " invoke name=\"");
                    w.text(f.str("name"));
                    w.form("\">\n");
                    const Json args = arguments_of(f);
                    for (size_t q = 0; q < args.o.size(); q++) {
                        const Json & v = args.o[q].second;
                        if (q) w.text("\n");
                        w.form("<" DSML " parameter name=\"");
                        w.text(args.o[q].first);
                        w.form(v.is(Json::STR) ? "\" string=\"true\">" : "\" string=\"false\">");
                        w.text(v.is(Json::STR) ? v.s : v.dump(true));
                        w.form("</" DSML " parameter>");
                    }
                    w.form("\n</" DSML " invoke>");
                }
                w.form("\n</" DSML " calls>");
            }
            if (!last || calls) w.form(EOS);
            continue;
        }
        // a run of user messages and tool results is one turn; results in the order of the calls
        std::vector<int> turn;
        int e = i;
        if (role[(size_t) i] == SYS) { w.form(SYSTEM); turn.push_back(e++); }
        else {
            w.form(USER);
            while (e < n && (role[(size_t) e] == USR || role[(size_t) e] == TOOL)) turn.push_back(e++);
            auto at = [&](int k) { return std::find(call_ids.begin(), call_ids.end(), msgs.a[(size_t) k].str("tool_call_id")) - call_ids.begin(); };
            for (size_t a = 0; a < turn.size();) {
                size_t b = a;
                while (b < turn.size() && role[(size_t) turn[b]] == TOOL) b++;
                std::stable_sort(turn.begin() + (long) a, turn.begin() + (long) b, [&](int x, int y) { return at(x) < at(y); });
                a = b + 1;
            }
        }
        for (size_t k = 0; k < turn.size(); k++) {
            const Json & x = msgs.a[(size_t) turn[k]];
            if (k) w.text("\n\n");
            const bool res = role[(size_t) turn[k]] == TOOL;
            if (res) w.form("<tool_result>");
            write_content(w, x.get("content"), pictures);
            if (res) w.form("</tool_result>");
        }
        i = e - 1;
        if (e == n || role[(size_t) e] == ASS) { w.form(ASSISTANT); w.form(reasons(e == n ? n : e) ? "<think>" : "</think>"); }
    }
    w.flush();
    return w.ids;
}

// ---------------------------------------------------------------------------------------------------- the answer
static const std::string M = ChatParser::MARK, kCalls = "<" + M + " calls", kInvoke = "<" + M + " invoke name=\"", kInvokeEnd = "</" + M + " invoke>",
                         kParam = "<" + M + " parameter name=\"", kParamEnd = "</" + M + " parameter>";
std::string ChatParser::shown(std::string s) { for (size_t p; (p = s.find(MARK)) != std::string::npos;) s.replace(p, 1, DSML); return s; }

static size_t held(const std::string & s, const std::string & mark) {     // length of the longest end of s that starts mark
    for (size_t n = vmin(s.size(), mark.size() - 1); n; n--) if (s.compare(s.size() - n, n, mark, 0, n) == 0) return n;
    return 0;
}
std::string call_start(const std::string & tool) { return "\n\n" + kCalls + ">\n" + kInvoke + (tool.empty() ? "" : tool + "\">\n"); }

void ChatParser::scan_calls(std::vector<ToolCall> & calls) {
    const size_t none = std::string::npos;
    for (;;) {
        const size_t end = buf.find(kInvokeEnd);
        if (at == OUTSIDE || at == BETWEEN) {     // the next tag: <invoke name="..."> or <parameter name="..." string="...">
            const std::string & tag = at == OUTSIDE ? kInvoke : kParam;
            const size_t a = buf.find(tag);
            if (at == BETWEEN && end < a) {
                call.args += '}';
                calls.push_back(call);
                n_calls++;
                raw.clear();
                buf.erase(0, end + kInvokeEnd.size());
                at = OUTSIDE;
                continue;
            }
            const size_t k = a == none ? a : a + tag.size(), q = k == none ? k : buf.find('"', k), gt = q == none ? q : buf.find('>', q);
            if (gt == none) return;
            const std::string name = shown(buf.substr(k, q - k));
            const bool json = buf.substr(q, gt - q).find("string=\"false\"") != none;
            buf.erase(0, gt + 1);
            if (at == OUTSIDE) { call = {name, "{"}; at = BETWEEN; continue; }
            if (call.args.size() > 1) call.args += ", ";
            Json::quote(call.args, name);
            call.args += json ? ": " : ": \"";
            at = json ? VALUE : TEXT;
            continue;
        }
        const size_t e = vmin(buf.find(kParamEnd), end);
        if (at == VALUE) {
            if (e == none) return;
            Json v(shown(buf.substr(0, e)));
            try { v = Json::parse(v.s); } catch (const std::exception &) {}
            call.args += v.dump(true);
        } else {                                  // text goes on as it comes
            const size_t n = e != none ? e : utf8_complete(buf.substr(0, buf.size() - vmax(held(buf, kParamEnd), held(buf, kInvokeEnd))));
            std::string s;
            Json::quote(s, shown(buf.substr(0, n)));
            call.args.append(s, 1, s.size() - 2);
            if (e == none) { buf.erase(0, n); return; }
            call.args += '"';
        }
        buf.erase(0, e != end ? e + kParamEnd.size() : e);
        at = BETWEEN;
    }
}
bool ChatParser::feed(const std::string & bytes, std::string & reasoning, std::string & content, std::vector<ToolCall> & calls) {
    if (stopped) return false;
    if (think) {
        if (flush_think) { reasoning += shown(buf); buf.clear(); think = flush_think = false; }
        else {
            buf += bytes;
            const size_t n = utf8_complete(buf);
            reasoning += shown(buf.substr(0, n));
            buf.erase(0, n);
            return true;
        }
    }
    flush_think = false;
    buf += with_tools ? bytes : shown(bytes);     // without tools the mark is text, and a stop string may hold it
    if (in_calls) { if (!n_calls) raw += bytes; scan_calls(calls); return true; }
    if (with_tools) {
        const size_t p = buf.find(kCalls);
        if (p != std::string::npos) {
            size_t q = p;
            while (q && p - q < 2 && buf[q - 1] == '\n') q--;
            content += shown(buf.substr(0, q));
            raw = buf.substr(q);
            buf.erase(0, p + kCalls.size());
            in_calls = true;
            scan_calls(calls);
            return true;
        }
    }
    size_t cut = std::string::npos;
    for (auto & s : stop) if (!s.empty() && buf.find(s) < cut) { cut = buf.find(s); hit = s; }
    if (cut != std::string::npos) { content += shown(buf.substr(0, cut)); buf.clear(); stopped = true; return false; }
    size_t keep = buf.size() - utf8_complete(buf);
    if (with_tools) keep = vmax(keep, vmax(held(buf, "\n\n" + kCalls), held(buf, kCalls)));
    for (auto & s : stop) if (!s.empty()) keep = vmax(keep, held(buf, s));
    content += shown(buf.substr(0, buf.size() - keep));
    buf.erase(0, buf.size() - keep);
    return true;
}
void ChatParser::finish(std::string & reasoning, std::string & content, std::vector<ToolCall> & calls) {
    if (stopped) return;
    if (in_calls) { scan_calls(calls); if (!n_calls) content += shown(raw); }      // cut off inside: show what there is
    else (think ? reasoning : content) += shown(buf);
    buf.clear();
}
