// SPDX-License-Identifier: Apache-2.0
// t_anthropic MODEL     requests of the Messages API against the same ones in OpenAI's form, and answers: their events, and whether
//                       a client that returns them gets the same tokens again
#include "../src/anthropic.h"
#include "../src/picture.h"
#include <random>
static int bad = 0;
static void check(const std::string & what, bool ok, const std::string & more = "") { if (!ok) bad++; printf("%s: %s%s%s\n", what.c_str(), ok ? "ok" : "WRONG", ok ? "" : " ", ok ? "" : more.c_str()); }
static void check(const std::string & what, const std::string & got, const std::string & want) { check(what, got == want, "\n  got  " + got + "\n  want " + want); }
#define M "\xff"          // ChatParser::MARK, the control token DSML
#define D "｜DSML｜"      // its letters

static const Tokenizer * T;
static void blind(const Json &) { throw std::runtime_error("no eyes"); }
static MessagesRequest read(const std::string & q) { return messages_request(Json::parse(q), ChatOptions(), blind); }
static std::vector<int> tokens(const MessagesRequest & r) { return chat_prompt(*T, r.messages, &r.tools, r.chat); }
// the text of a prompt, for comparison with one in OpenAI's form
static std::string prompt(const std::string & q) { return T->decode(tokens(read(q))); }
static std::string openai(const std::string & messages, const std::string & tools, bool think, int effort = 75, const std::string & schema = "") {
    ChatOptions o;
    o.think = think;
    o.effort = effort;
    o.schema = schema;
    const Json l = tools.empty() ? Json() : Json::parse(tools);
    return T->decode(chat_prompt(*T, Json::parse(messages), tools.empty() ? nullptr : &l, o));
}
static void fails(const std::string & what, const std::string & q, const std::string & part) {
    std::string got = "no error";
    try { (void) tokens(read(q)); } catch (const std::runtime_error & x) { got = x.what(); }
    check(what, got.find(part) != std::string::npos, got);
}
// what a client makes of the events; checks their order
struct Client {
    Json content = Json::array();
    std::string args, order;
    bool open = false;
    int counted = 0;
    void operator()(const Json & e) {
        const std::string t = e.str("type");
        if (t != "content_block_delta" && t != "ping") order += t + " ";
        if (t == "content_block_start") { if (open || (size_t) e.num("index", -1) != content.a.size()) order += "BAD "; open = true; args.clear(); content.add(*e.get("content_block")); }
        if (t == "content_block_stop") {
            if (!open) order += "BAD ";
            open = false;
            if (content.a.back().str("type") == "tool_use") { try { content.a.back().set("input", Json::parse(args)); } catch (const std::exception &) { content.a.back().set("input", args); } }
        }
        if (t == "content_block_delta") {
            const Json & d = *e.get("delta");
            Json & b = content.a.back();
            if (!open || (size_t) e.num("index", -1) + 1 != content.a.size()) order += "BAD ";
            for (const char * k : {"text", "thinking", "signature"}) if (d.get(k)) b.set(k, b.str(k) + d.str(k));
            args += d.str("partial_json");
            if (utf8_complete(d.str("partial_json")) != d.str("partial_json").size()) order += "CUT ";
            counted += (int) d.num("estimated_tokens", 0);
        }
    }
};
// sends the text of an answer through parser and writer as the server does, in random pieces
struct Answer { Client events; Json whole; };
static Answer answer(const std::string & s, bool think, bool tools, bool show, bool stream, std::mt19937 & r, size_t most) {
    Answer a;
    ChatParser p(think, tools);
    MessageWriter w("msg_1", "m", think, show, stream ? MessageWriter::Send([&](const Json & e) { a.events(e); }) : MessageWriter::Send());
    w.start(Json::object());
    for (size_t i = 0; i < s.size();) {
        std::string why, said;
        std::vector<ToolCall> calls;
        size_t n = 1 + r() % most;
        if (p.thinking()) {
            const size_t e = s.find("</think>", i);
            if (e == i) { p.end_think(); (void) p.feed("", why, said, calls); n = 8; }
            else { n = vmin(n, e - i); (void) p.feed(s.substr(i, n), why, said, calls); }
        } else (void) p.feed(s.substr(i, n), why, said, calls);
        w.add(why, said, calls, p.writing(), why.empty() ? 0 : 1);
        if (r() % 9 == 0) w.wait();
        i += n;
    }
    std::string why, said;
    std::vector<ToolCall> calls;
    if (!p.calling()) p.finish(why, said, calls);
    w.add(why, said, calls, nullptr, 0);
    a.whole = w.finish(w.calls() ? "tool_use" : "end_turn", "", Json::object());
    return a;
}
static std::vector<int> encode(const std::string & s) {                  // the tokens that the model writes for such a text
    std::vector<int> v;
    std::string open;
    auto one = [&](const char * token) { const int id = T->find(token); if (id < 0) { open += token; return; } T->plain(open, v); open.clear(); v.push_back(id); };
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == *M) one(D);
        else if (s.compare(i, 8, "</think>") == 0) { one("</think>"); i += 7; }
        else open += s[i];
    }
    T->plain(open, v);
    return v;
}
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: t_anthropic MODEL\n"); return 2; }
    Gguf g(argv[1]);
    Tokenizer t(g);
    T = &t;
    const std::string tool = R"({"name":"Read","description":"Reads","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}})", late = R"({"name":"Late","description":"Comes later","defer_loading":true,"input_schema":{"type":"object"}})";
    const std::string otool = R"([{"name":"Read","description":"Reads","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}])", olate = R"({"name": "Late", "description": "Comes later", "parameters": {"type": "object"}})";
    const std::string hi = R"("messages":[{"role":"user","content":"Hi"}])";

    // ---- requests
    check("plain", prompt("{" + hi + "}"), openai(R"([{"role":"user","content":"Hi"}])", "", false));
    check("system and reasoning", prompt(R"({"system":"Be kind","thinking":{"type":"adaptive"},)" + hi + "}"), openai(R"([{"role":"system","content":"Be kind"},{"role":"user","content":"Hi"}])", "", true));
    check("the billing block is dropped", prompt(R"({"system":[{"type":"text","text":"x-anthropic-billing-header: cc_version=1;"},{"type":"text","text":"A"},{"type":"text","text":"B","cache_control":{"type":"ephemeral"}}],)" + hi + "}"),
          openai(R"([{"role":"system","content":"A\n\nB"},{"role":"user","content":"Hi"}])", "", false));
    check("text and list of one text", prompt(R"({"messages":[{"role":"user","content":[{"type":"text","text":"Hi","cache_control":{"type":"ephemeral"}}]}]})"), prompt("{" + hi + "}"));
    for (const char * h : {"disabled", "between_tools"}) check(std::string("thinking ") + h, !read(std::string(R"({"thinking":{"type":")") + h + "\"}," + hi + "}").chat.think);
    check("thinking with a budget", read(R"({"thinking":{"type":"enabled","budget_tokens":2000},)" + hi + "}").chat.think);
    check("reasoning is shown unless", read(R"({"thinking":{"type":"adaptive"},)" + hi + "}").show && read(R"({"thinking":{"type":"adaptive","display":"summarized"},)" + hi + "}").show);
    for (const char * d : {"omitted", "updates"}) check(std::string("display ") + d, !read(std::string(R"({"thinking":{"type":"adaptive","display":")") + d + "\"}," + hi + "}").show);
    check("effort", read(R"({"output_config":{"effort":"low"},)" + hi + "}").chat.effort == 50 && read(R"({"output_config":{"effort":"max"},)" + hi + "}").chat.effort == 100);
    check("effort in a message", read(R"({"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"},{"role":"system","content":[],"output_config":{"effort":"max"}}]})").chat.effort == 100);
    check("schema", prompt(R"({"system":"S","output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},)" + hi + "}"), openai(R"([{"role":"system","content":"S"},{"role":"user","content":"Hi"}])", "", false, 75, "{\"type\": \"object\"}"));
    check("schema by its older name", prompt(R"({"system":"S","output_format":{"type":"json_schema","schema":{"type":"object"}},)" + hi + "}"), openai(R"([{"role":"system","content":"S"},{"role":"user","content":"Hi"}])", "", false, 75, "{\"type\": \"object\"}"));
    check("schema by its older name beside an empty new one", prompt(R"({"output_config":{"format":null},"output_format":{"type":"json_schema","schema":{"type":"object"}},)" + hi + "}"), openai(R"([{"role":"user","content":"Hi"}])", "", false, 75, "{\"type\": \"object\"}"));
    check("stop sequences", read(R"({"stop_sequences":["a","b"],)" + hi + "}").stops == std::vector<std::string>{"a", "b"});

    check("tools", prompt("{\"tools\":[" + tool + "]," + hi + "}"), openai(R"([{"role":"user","content":"Hi"}])", otool, false));
    check("a tool with examples", prompt(R"({"tools":[{"name":"Run","input_schema":{"type":"object"},"input_examples":[{"a":1}],"strict":true}],)" + hi + "}"), openai(R"([{"role":"user","content":"Hi"}])", R"([{"name":"Run","parameters":{"type":"object"},"input_examples":[{"a":1}]}])", false));
    check("a tool for later", prompt("{\"tools\":[" + tool + "," + late + "]," + hi + "}"), openai(R"([{"role":"user","content":"Hi"}])", otool, false));
    const std::string call = R"({"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"text","text":"I look"},{"type":"tool_use","id":"t1","name":"Read","input":{"path":"a","n":1}},{"type":"tool_use","id":"t2","name":"Read","input":{}}]},)";
    const std::string ocall = R"({"role":"user","content":"Hi"},{"role":"assistant","content":"I look","tool_calls":[{"id":"t1","function":{"name":"Read","arguments":"{\"path\":\"a\",\"n\":1}"}},{"id":"t2","function":{"name":"Read","arguments":"{}"}}]},)";
    check("results and text", prompt("{\"tools\":[" + tool + "],\"messages\":[" + call + R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"two"},{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"one"},{"type":"text","text":"more"}]},{"type":"text","text":"and?"}]}]})"),
          openai("[" + ocall + R"({"role":"tool","tool_call_id":"t1","content":"one\n\nmore"},{"role":"tool","tool_call_id":"t2","content":"two"},{"role":"user","content":"and?"}])", otool, false));
    check("a failed and an empty result", prompt("{\"tools\":[" + tool + "],\"messages\":[" + call + R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"not there"},{"type":"tool_result","tool_use_id":"t2"}]}]})"),
          openai("[" + ocall + R"({"role":"tool","tool_call_id":"t1","content":"Error:\n\nnot there"},{"role":"tool","tool_call_id":"t2","content":""}])", otool, false));
    check("a tool that was found", prompt("{\"tools\":[" + tool + "," + late + "],\"messages\":[" + call + R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"tool_reference","tool_name":"Late"}]},{"type":"tool_result","tool_use_id":"t2","content":"x"}]}]})"),
          openai("[" + ocall + R"({"role":"tool","tool_call_id":"t1","content":)" + Json("### Available Tool Schemas\n\n" + olate).dump() + R"(},{"role":"tool","tool_call_id":"t2","content":"x"}])", otool, false));
    check("a message brings a tool and takes one away", prompt("{\"tools\":[" + tool + R"(],"messages":[{"role":"user","content":"Hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":)" + late + R"(}},{"type":"tool_removal","tool":{"type":"tool_reference","name":"Read"}}]}]})"),
          openai(R"([{"role":"user","content":"Hi"},{"role":"system","content":)" + Json("### Available Tool Schemas\n\n" + olate + "\n\nThe tool Read is no longer available.").dump() + "}]", otool, false));
    const std::string brings = R"({"role":"user","content":"Hi"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_definition","definition":)" + late + "}}]}";
    check("which can be asked for", ChatParser::shown(read(R"({"tool_choice":{"type":"tool","name":"Late"},"messages":[)" + brings + "]}").forced), "\n\n<" D " calls>\n<" D " invoke name=\"Late\">\n");
    const std::string results = R"({"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"1"},{"type":"tool_result","tool_use_id":"t2","content":"2"}]})", oresults = R"({"role":"tool","tool_call_id":"t1","content":"1"},{"role":"tool","tool_call_id":"t2","content":"2"})";
    const std::string over = R"(,{"role":"system","content":"You have no tools now. Do not write a tool call. Answer in plain text with what you know, and say so if something is missing."})";
    check("calls and now no tools", prompt("{\"messages\":[" + call + results + "]}"), openai("[" + ocall + oresults + over + "]", "", false));
    check("the same by tool_choice", prompt("{\"tools\":[" + tool + R"(],"tool_choice":{"type":"none"},"messages":[)" + call + results + "]}"), openai("[" + ocall + oresults + over + "]", "", false));
    check("the same in an answer that was begun", prompt("{\"messages\":[" + call + results + R"(,{"role":"assistant","content":"So"}]})"), openai("[" + ocall + oresults + R"(,{"role":"assistant","content":"So"}])", "", false));
    check("the same with a schema", prompt(R"({"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},"messages":[)" + call + results + "]}"),
          openai("[" + ocall + oresults + R"(,{"role":"system","content":"You have no tools now. Do not write a tool call. Answer with what you know, as JSON that follows the schema of the response format."}])", "", false, 75, "{\"type\": \"object\"}"));
    check("the same for a tool that a message brought", prompt(R"({"tool_choice":{"type":"none"},"messages":[)" + brings + "]}"),
          openai(R"([{"role":"user","content":"Hi"},{"role":"system","content":)" + Json("### Available Tool Schemas\n\n" + olate).dump() + "}" + over + "]", "", false));
    const std::string mind = prompt(R"({"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"Old"},{"role":"assistant","content":[{"type":"thinking","thinking":"Past","signature":""},{"type":"text","text":"Yes"}]},{"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"Hm","signature":""},{"type":"tool_use","id":"t1","name":"Read","input":{}},{"type":"tool_use","id":"t2","name":"Read","input":{}}]},)" + results + "]}");
    check("the reasoning of this turn stays, that of an earlier one does not", mind.find("Hm</think>") != std::string::npos && mind.find("Past") == std::string::npos, mind);
    const std::string turn = R"({"role":"system","clear_at":"next_user_message","content":"Hurry"})";
    check("a hint for this turn", prompt(R"({"messages":[{"role":"user","content":"Hi"},)" + turn + "]}"), openai(R"([{"role":"user","content":"Hi"},{"role":"system","content":"Hurry"}])", "", false));
    check("and in the next one", prompt(R"({"messages":[{"role":"user","content":"Hi"},)" + turn + R"(,{"role":"assistant","content":"Yes"},{"role":"user","content":"Go"}]})"), openai(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"Yes"},{"role":"user","content":"Go"}])", "", false));
    check("the model's turn in two messages", prompt(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"A"},{"role":"assistant","content":[{"type":"text","text":"B"}]},{"role":"user","content":"Go"}]})"),
          openai(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"A\n\nB"},{"role":"user","content":"Go"}])", "", false));
    check("an answer that was begun", prompt(R"({"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Dear"}]})"), openai(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"Dear"}])", "", true));
    const std::string seen = prompt(R"({"messages":[{"role":"user","content":[{"type":"text","text":"Look"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"document","title":"a.pdf","source":{"type":"base64","media_type":"application/pdf","data":"AAAA"}},{"type":"document","source":{"type":"text","media_type":"text/plain","data":"plain"}}]}]})");
    check("what cannot be read becomes a note", seen, openai(R"([{"role":"user","content":"Look\n\n[Here was a picture that you cannot see: no eyes]\n\n[Here was a document a.pdf that you cannot read]\n\nplain"}])", "", false));
    check("a document with its context", prompt(R"({"messages":[{"role":"user","content":[{"type":"document","title":"T","context":"C","source":{"type":"text","media_type":"text/plain","data":"plain"}},{"type":"document","context":"C2","source":{"type":"content","content":[{"type":"text","text":"parts"}]}},{"type":"document","title":"P","context":"C3","source":{"type":"url","url":"u"}}]}]})"),
          openai(R"([{"role":"user","content":"T\n\nC\n\nplain\n\nC2\n\nparts\n\n[Here was a document P that you cannot read]\n\nC3"}])", "", false));
    check("a picture in an answer, on a server that can see", T->decode(tokens(messages_request(Json::parse(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"mcp_tool_result","tool_use_id":"m1","content":[{"type":"text","text":"Here"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]},{"role":"user","content":"Go"}]})"), ChatOptions(), [](const Json &) {}))),
          openai(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"[Here was a mcp_tool_result that you cannot read]\n\nHere\n\n[Here was a picture that you cannot see: it is part of an answer]"},{"role":"user","content":"Go"}])", "", false));
    check("what the tools of another server did", prompt(R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"server_tool_use","id":"s1","name":"web_search","input":{"query":"q"}},{"type":"web_search_tool_result","tool_use_id":"s1","content":[{"type":"web_search_result","title":"A page","url":"u"}]},{"type":"mcp_tool_result","tool_use_id":"m1","content":[{"type":"text","text":"found"}]},{"type":"web_fetch_tool_result","content":{"type":"web_fetch_tool_result_error"}},{"type":"text","text":"So"}]},{"role":"user","content":"Go"}]})"),
          openai(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"[Here was a server_tool_use that you cannot read]\n\n[Here was a web_search_tool_result that you cannot read]\n\n[Here was a web_search_result A page that you cannot read]\n\n[Here was a mcp_tool_result that you cannot read]\n\nfound\n\n[Here was a web_fetch_tool_result that you cannot read]\n\nSo"},{"role":"user","content":"Go"}])", "", false));
    const MessagesRequest any = read("{\"tools\":[" + tool + R"(],"thinking":{"type":"adaptive"},"tool_choice":{"type":"any","disable_parallel_tool_use":true},)" + hi + "}"), one = read("{\"tools\":[" + tool + R"(],"tool_choice":{"type":"tool","name":"Read"},)" + hi + "}");
    check("a tool must be called", ChatParser::shown(any.forced) == "\n\n<" D " calls>\n<" D " invoke name=\"" && !any.chat.think && any.calls && any.one_call);
    check("this tool must be called", ChatParser::shown(one.forced) == "\n\n<" D " calls>\n<" D " invoke name=\"Read\">\n" && !one.one_call);
    const MessagesRequest none = read("{\"tools\":[" + tool + R"(],"tool_choice":{"type":"none"},)" + hi + "}");
    check("no tool may be called", none.tools.a.empty() && !none.calls);

    fails("no messages", "{}", "messages must be a list");
    fails("empty messages", R"({"messages":[]})", "messages must be a list");
    fails("unknown role", R"({"messages":[{"role":"tool","content":"x"}]})", "unknown role 'tool'");
    fails("content of a wrong kind", R"({"messages":[{"role":"user","content":5}]})", "content must be a string or a list");
    fails("a question without content", R"({"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":""},{"role":"user","content":[{"type":"text","text":""}]}]})", "message 2 has no content");
    fails("a tool of the server", R"({"tools":[{"type":"web_search_20250305","name":"web_search"}],)" + hi + "}", "'web_search_20250305' is not available");
    fails("tool_choice without the tool", "{\"tools\":[" + tool + R"(],"tool_choice":{"type":"tool","name":"Write"},)" + hi + "}", "'Write', which is not among the tools");
    fails("tool_choice without tools", R"({"tool_choice":{"type":"any"},)" + hi + "}", "not among the tools");
    fails("unknown effort", R"({"output_config":{"effort":"huge"},)" + hi + "}", "unknown effort 'huge'");

    // ---- answers
    const std::string calls = "\n\n<" M " calls>\n<" M " invoke name=\"Read\">\n<" M " parameter name=\"path\" string=\"true\">/a b/\"ü\"\\n\n\t😀</" M " parameter>\n<" M " parameter name=\"list\" string=\"false\">[1, 2.50, {\"a\": null}]</" M " parameter>\n</" M " invoke>\n<" M " invoke name=\"Now\">\n\n</" M " invoke>\n</" M " calls>";
    std::mt19937 r(7);
    const struct { const char * what, * text; bool think; size_t blocks; } cases[] = {
        {"text", "Grüße 😀!\n\nZwei", false, 1}, {"reasoning and text", "Hm, 2+2…\nso</think>Vier.", true, 2}, {"calls", calls.c_str(), false, 2}, {"all", nullptr, true, 4}};
    const std::string all = "Ich <schaue>\n\n nach </b></think>Moment:" + ChatParser::shown(calls) + " war zitiert." + calls;
    for (auto & c : cases) {
        const std::string text = c.text ? c.text : all, start = "{\"tools\":[" + tool + "]," + (c.think ? R"("thinking":{"type":"adaptive"},)" : "");
        std::vector<int> before = tokens(read(start + hi + "}"));
        for (int id : encode(text)) before.push_back(id);
        std::string why, order = "message_start ";
        for (size_t i = 0; i < c.blocks; i++) order += "content_block_start content_block_stop ";
        for (int k = 0; k < 300 && why.empty(); k++) {
            const bool show = k & 1, stream = k % 5 != 0;
            const Answer a = answer(text, c.think, true, show, stream, r, 1 + (size_t) k % 40);
            const Json & got = stream ? a.events.content : *a.whole.get("content");
            if (stream && got.dump() != a.whole.get("content")->dump()) why = "the events say " + got.dump() + ", the message " + a.whole.dump();
            if (stream && a.events.order != order + "message_delta message_stop ") why = "order " + a.events.order;
            if (stream && !show && c.think && !a.events.counted) why = "the reasoning was not counted";
            if (c.think && got.a[0].str("thinking").empty() == show) why = "reasoning " + got.dump();
            Json m = Json::object();                                       // the client sends it back
            m.set("role", "assistant").set("content", got);
            const std::vector<int> after = tokens(read(start + R"("messages":[{"role":"user","content":"Hi"},)" + m.dump() + R"(,{"role":"user","content":"Go"}]})"));
            if (after.size() <= before.size() || !std::equal(before.begin(), before.end(), after.begin())) why = "comes back as " + t.decode(after);
        }
        check(std::string("answer: ") + c.what, why.empty(), why);
    }
    const std::string half = calls.substr(0, calls.find("ü"));
    const Answer cut = answer(half, false, true, true, true, r, 5), quiet = answer(half, false, true, true, false, r, 5);
    check("a call that was cut off stays broken", cut.events.content.a.size() == 1 && cut.events.content.a[0].get("input")->is(Json::STR) && quiet.whole.get("content")->a.empty(), cut.events.content.dump());
    check("foreign signatures are not read", prompt(R"({"thinking":{"type":"adaptive"},"tools":[)" + tool + R"(],"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"","signature":"Eabc=="},{"type":"redacted_thinking","data":"zzz"},{"type":"text","text":"A"}]},{"role":"user","content":"Go"}]})"),
          openai(R"([{"role":"user","content":"Hi"},{"role":"assistant","content":"A"},{"role":"user","content":"Go"}])", otool, true));
    check("errors", api_error(400, "no").dump(), R"({"type":"error","error":{"type":"invalid_request_error","message":"no"}})");
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad != 0;
}
