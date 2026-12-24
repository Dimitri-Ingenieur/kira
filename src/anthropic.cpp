// SPDX-License-Identifier: Apache-2.0
#include "anthropic.h"
#include "picture.h"
#include <map>

static const std::string OURS = "kira:";          // a signature is this and the reasoning, if the block does not show it
static const char * const BILLING = "x-anthropic-billing-header:";
static Json typed(const char * type) { Json j = Json::object(); j.set("type", type); return j; }

// ---------------------------------------------------------------------------------------------------- the request
namespace {
struct Reader {
    const PictureCheck & check;
    std::map<std::string, Json> tools;            // all of them, also those that the model does not know yet

    static void text(Json & to, const std::string & s) { if (!s.empty()) { Json b = typed("text"); b.set("text", s); to.add(b); } }
    static Json tool(const Json & x) {
        const std::string name = x.str("name"), type = x.str("type", "custom");
        KIRA_CHECK(type == "custom", "the tool '%s' of type '%s' is not available: this server has no tools of its own, and only knows those that come with an input_schema", name.c_str(), type.c_str());
        KIRA_CHECK(!name.empty(), "a tool has no name");
        Json f = Json::object();
        f.set("name", name);
        if (x.get("description")) f.set("description", *x.get("description"));
        f.set("parameters", x.get("input_schema") ? *x.get("input_schema") : typed("object"));
        if (x.get("input_examples")) f.set("input_examples", *x.get("input_examples"));
        return f;
    }
    // tools that a message brings into the conversation, in the words of the tools section
    void offer(Json & to, const std::vector<std::string> & names) const {
        if (names.empty()) return;
        std::string s = "### Available Tool Schemas\n";
        for (auto & n : names) { const auto t = tools.find(n); s += "\n" + (t == tools.end() ? "The tool " + n + " is not there." : t->second.dump(true)); }
        text(to, s);
    }
    void blocks(Json & to, const Json * c) const {
        if (!c || c->is(Json::NUL)) return;
        if (c->is(Json::STR)) { text(to, c->s); return; }
        KIRA_CHECK(c->is(Json::ARR), "content must be a string or a list of blocks");
        std::vector<std::string> found;
        for (const Json & b : c->a) {
            const std::string type = b.str("type");
            if (type == "tool_reference") { found.push_back(b.str("tool_name")); continue; }
            offer(to, found);
            found.clear();
            const Json * s = b.get("source"), * more = b.get("content");
            const std::string from = s ? s->str("type") : "";
            if (type == "text") text(to, b.str("text"));
            else if (is_picture(b)) {
                try { check(b); to.add(b); }
                catch (const std::exception & x) { text(to, std::string("[Here was a picture that you cannot see: ") + x.what() + "]"); }
            } else if (type == "document" && (from == "text" || from == "content")) {
                text(to, b.str("title"));
                text(to, b.str("context"));
                if (from == "text") text(to, s->str("data")); else blocks(to, s->get("content"));
            } else if (type == "search_result") { text(to, b.str("title") + "\n" + b.str("source")); blocks(to, more); }
            else {
                text(to, "[Here was a " + (type.empty() ? "block" : type) + " " + b.str("title") + (b.str("title").empty() ? "" : " ") + "that you cannot read]");
                text(to, b.str("context"));
                if (more && (more->is(Json::STR) || more->is(Json::ARR))) blocks(to, more);
            }
        }
        offer(to, found);
    }
};
}  // namespace

MessagesRequest messages_request(const Json & q, const ChatOptions & o, const PictureCheck & check) {
    MessagesRequest r;
    Reader in{check, {}};
    r.chat = o;
    auto effort = [&](const Json * c) {
        const Json * e = c ? c->get("effort") : nullptr;
        if (!e || e->is(Json::NUL)) return;
        const int n = effort_of(e->s);
        KIRA_CHECK(n, "unknown effort '%s'", e->s.c_str());
        r.chat.effort = n;
    };
    const Json * think = q.get("thinking"), * conf = q.get("output_config"), * form = conf ? conf->get("format") : nullptr;
    if (!form || form->is(Json::NUL)) form = q.get("output_format");           // its name before output_config
    const std::string how = think ? think->str("type") : "";
    r.chat.think = how == "adaptive" || how == "enabled";
    r.show = !think || think->str("display", "summarized") == "summarized";
    effort(conf);
    if (form && form->get("schema")) r.chat.schema = form->get("schema")->dump(true);
    if (const Json * s = q.get("stop_sequences")) for (auto & x : s->a) if (x.is(Json::STR)) r.stops.push_back(x.s);

    if (const Json * l = q.get("tools")) for (const Json & x : l->a) {
        const Json f = Reader::tool(x);
        in.tools[f.str("name")] = f;
        if (!x.flag("defer_loading", false)) r.tools.add(f);
    }
    const Json * pick = q.get("tool_choice");
    const std::string must = pick ? pick->str("type", "auto") : "auto", only = must == "tool" ? pick->str("name") : "";
    KIRA_CHECK(must == "auto" || must == "none" || must == "any" || must == "tool", "unknown tool_choice '%s'", must.c_str());
    r.one_call = pick && pick->flag("disable_parallel_tool_use", false);
    if (must == "none") r.tools = Json::array(); else r.calls = !in.tools.empty();

    auto add = [&](const char * role, const Json & content) -> Json & {
        Json m = Json::object();
        m.set("role", role).set("content", content);
        r.messages.add(m);
        return r.messages.a.back();
    };
    Json sys = Json::array();
    in.blocks(sys, q.get("system"));
    // the first block of Claude Code says who pays and is different in every conversation: not for the model
    if (!sys.a.empty() && sys.a[0].str("text").compare(0, strlen(BILLING), BILLING) == 0) sys.a.erase(sys.a.begin());
    if (!sys.a.empty()) add("system", sys);

    const Json * ms = q.get("messages");
    KIRA_CHECK(ms && ms->is(Json::ARR) && !ms->a.empty(), "messages must be a list with at least one entry");
    size_t last_user = 0;
    bool tooled = false;                          // has the model used tools, or read of them in a message?
    for (size_t i = 0; i < ms->a.size(); i++) if (ms->a[i].str("role") == "user") last_user = i;
    struct { bool any = false; std::string why; Json said = Json::array(), calls = Json::array(); } a;           // the model's turn, may come in several messages
    auto end_answer = [&] {
        if (!a.any) return;
        Json & m = add("assistant", a.said);
        if (!a.why.empty()) m.set("reasoning_content", a.why);
        if (!a.calls.a.empty()) m.set("tool_calls", a.calls);
        a = {};
    };
    for (size_t i = 0; i < ms->a.size(); i++) {
        const Json & m = ms->a[i], * c = m.get("content");
        const std::string role = m.str("role");
        Json part = Json::array();
        auto end_part = [&](const char * who) { if (part.a.empty()) return; end_answer(); add(who, part); part = Json::array(); };
        if (role == "assistant") {
            a.any = true;
            if (c && c->is(Json::STR)) Reader::text(a.said, c->s);
            if (c) for (const Json & b : c->a) {
                const std::string type = b.str("type"), sig = b.str("signature");
                if (type == "text" || type == "compaction") Reader::text(a.said, b.str(type == "text" ? "text" : "content"));
                else if (type == "thinking") a.why += (a.why.empty() ? "" : "\n\n") + (sig.size() > OURS.size() && sig.compare(0, OURS.size(), OURS) == 0 ? sig.substr(OURS.size()) : b.str("thinking"));
                else if (type == "tool_use") {
                    Json f = Json::object(), x = Json::object();
                    f.set("name", b.str("name")).set("arguments", b.get("input") ? *b.get("input") : Json::object());
                    x.set("id", b.str("id")).set("function", f);
                    a.calls.add(x);
                    tooled = true;
                } else if (type != "redacted_thinking" && type != "fallback") {          // from tools of another server
                    Json one = Json::array();
                    one.add(b);
                    Reader{[](const Json &) { KIRA_FAIL("it is part of an answer"); }, in.tools}.blocks(a.said, &one);
                }
            }
        } else if (role == "user") {
            const size_t had = r.messages.a.size();
            if (c && c->is(Json::ARR)) for (const Json & b : c->a) {
                if (b.str("type") != "tool_result") { Json one = Json::array(); one.add(b); in.blocks(part, &one); continue; }
                end_part("user");
                end_answer();
                Json res = Json::array();
                if (b.flag("is_error", false) || b.str("status") == "failed") Reader::text(res, "Error:");
                in.blocks(res, b.get("content"));
                add("tool", res).set("tool_call_id", b.str("tool_use_id"));
            } else in.blocks(part, c);
            end_part("user");
            KIRA_CHECK(r.messages.a.size() > had, "message %zu has no content", i);
        } else if (role == "system") {
            effort(m.get("output_config"));
            if (m.str("clear_at") == "next_user_message" && i < last_user) continue;       // was for an earlier turn only
            if (c && c->is(Json::ARR)) for (const Json & b : c->a) {
                const std::string type = b.str("type");
                const Json * x = b.get("tool"), * def = x ? x->get("definition") : nullptr;
                const std::string name = def ? def->str("name") : x ? x->str("name") : "";
                if (type == "tool_addition") { if (def) in.tools[name] = Reader::tool(*def); in.offer(part, {name}); r.calls = must != "none"; tooled = true; }
                else if (type == "tool_removal") Reader::text(part, "The tool " + name + " is no longer available.");
                else { Json one = Json::array(); one.add(b); in.blocks(part, &one); }
            } else in.blocks(part, c);
            end_part("system");
        } else KIRA_FAIL("message %zu has the unknown role '%s'", i, role.c_str());
    }
    const bool begun = a.any;                     // the answer
    end_answer();
    if (must == "any" || must == "tool") {
        KIRA_CHECK(r.calls && (must == "any" || in.tools.count(only)), "tool_choice asks for the tool '%s', which is not among the tools", only.c_str());
        r.forced = call_start(only);
        r.chat.think = false;                     // there is no room for reasoning before it
    }
    // The model does not know that it may no longer call tools.  Without this it often goes on as before, and its call is the answer.
    if (tooled && !r.calls && !begun) {
        add("system", std::string("You have no tools now. Do not write a tool call. ") + (r.chat.schema.empty() ? "Answer in plain text with what you know, and say so if something is missing." : "Answer with what you know, as JSON that follows the schema of the response format."));
        r.chat.aside = true;
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------- the answer
void MessageWriter::start(const Json & usage) {
    Json m = Json::object(), e = typed("message_start");
    m.set("id", id).set("type", "message").set("role", "assistant").set("model", model).set("content", Json::array());
    m.set("stop_reason", Json()).set("stop_sequence", Json()).set("usage", usage);
    e.set("message", m);
    if (send) send(e);
}
void MessageWriter::open(Kind k, const Json & b) {
    close();
    kind = k;
    block = b;
    Json e = typed("content_block_start");
    e.set("index", (int) done.a.size()).set("content_block", b);
    if (send) send(e);
}
void MessageWriter::delta(const char * type, const char * key, const std::string & s, int tokens) {
    Json d = typed(type), e = typed("content_block_delta");
    d.set(key, s);
    if (tokens >= 0) d.set("estimated_tokens", tokens);
    e.set("index", (int) done.a.size()).set("delta", d);
    if (send) send(e);
}
void MessageWriter::close() {
    if (kind == NONE) return;
    if (kind == THINK) {
        const std::string sig = OURS + (show ? "" : text);
        if (uncounted) delta("thinking_delta", "thinking", "", uncounted);
        delta("signature_delta", "signature", sig);
        block.set("thinking", show ? text : "").set("signature", sig);
    }
    if (kind == TEXT) block.set("text", text);
    Json e = typed("content_block_stop");
    e.set("index", (int) done.a.size());
    if (send) send(e);
    // a call that was cut off is no call: half a command must not look like a whole one
    bool whole = true;
    if (kind == CALL) try { block.set("input", Json::parse(text)); } catch (const std::exception &) { whole = false; }
    if (whole || send) done.add(block);
    text.clear();
    uncounted = 0;
    kind = NONE;
}
void MessageWriter::call(const ToolCall & c) {
    if (kind != CALL) {
        Json b = typed("tool_use");
        b.set("id", strf("toolu_%s_%d", id.substr(id.find('_') + 1).c_str(), n_calls++)).set("name", c.name).set("input", Json::object());
        open(CALL, b);
    }
    if (c.args.size() > text.size()) delta("input_json_delta", "partial_json", c.args.substr(text.size()));
    text = c.args;
}
void MessageWriter::add(const std::string & why, const std::string & said, const std::vector<ToolCall> & calls, const ToolCall * writing, int thought) {
    if (!why.empty()) {
        if (kind != THINK) open(THINK, typed("thinking").set("thinking", "").set("signature", ""));
        text += why;
        if (show) delta("thinking_delta", "thinking", why);
        else if ((uncounted += thought) >= 16) { delta("thinking_delta", "thinking", "", uncounted); uncounted = 0; }
    }
    if (!said.empty()) {
        if (kind != TEXT) open(TEXT, typed("text").set("text", ""));
        text += said;
        delta("text_delta", "text", said);
    }
    for (auto & c : calls) { call(c); close(); }
    if (writing) call(*writing);
}
void MessageWriter::wait() {
    // Clients give up after some minutes with nothing but pings.  Where reasoning will come it begins after one, still empty.
    if (think && kind == NONE && done.a.empty() && ++waits > 12) open(THINK, typed("thinking").set("thinking", "").set("signature", ""));
    if (kind == THINK) delta("thinking_delta", "thinking", "", show ? -1 : 0);
    else if (send) send(typed("ping"));
}
Json MessageWriter::finish(const std::string & reason, const std::string & stop, const Json & usage) {
    close();
    Json m = Json::object(), d = Json::object(), e = typed("message_delta");
    const Json which = stop.empty() ? Json() : Json(stop);
    d.set("stop_reason", reason).set("stop_sequence", which);
    e.set("delta", d).set("usage", usage);
    if (send) { send(e); send(typed("message_stop")); }
    m.set("id", id).set("type", "message").set("role", "assistant").set("model", model).set("content", done);
    m.set("stop_reason", reason).set("stop_sequence", which).set("usage", usage);
    return m;
}
Json api_error(int code, const std::string & text, const std::string & why) {
    Json e = typed(code == 401 ? "authentication_error" : code == 404 ? "not_found_error" : code == 413 ? "request_too_large" : code < 500 ? "invalid_request_error" : "api_error"), r = typed("error");
    e.set("message", text);
    if (!why.empty()) e.set("details", Json::object().set("error_code", why));
    r.set("error", e);
    return r;
}
