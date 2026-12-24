// SPDX-License-Identifier: Apache-2.0
// t_chat MODEL prompt < cases.jsonl     one {"messages":[...],"tools":[...],"think":bool,"effort":n} per line -> token ids per line
// t_chat MODEL parse                    checks the parser of generated text with random cuts
#include "../src/chat.h"
#include <iostream>
#include <random>
#define M "\xff"          // ChatParser::MARK, the control token DSML
#define D "｜DSML｜"      // its letters
static int bad = 0;
struct Res { std::string why, said, hit; std::vector<ToolCall> calls; bool go = true, grows = true; };
static Res run(const std::string & s, bool think, bool tools, const std::vector<std::string> & stops, std::mt19937 & r, size_t most) {
    ChatParser p(think, tools, stops);
    Res x;
    std::string seen;                             // of the unfinished call: what was given out must stay
    auto look = [&](const std::string & args) { x.grows &= args.compare(0, seen.size(), seen) == 0 && utf8_complete(args) == args.size(); seen = args; };
    for (size_t i = 0; i < s.size() && x.go;) {
        if (think && p.thinking() && s.compare(i, 8, "</think>") == 0) { p.end_think(); x.go = p.feed("", x.why, x.said, x.calls); i += 8; continue; }
        size_t n = 1 + r() % most;
        if (p.thinking()) { const size_t e = s.find("</think>", i); if (e != std::string::npos) n = vmin(n, e - i); }
        const size_t had = x.calls.size();
        x.go = p.feed(s.substr(i, n), x.why, x.said, x.calls);
        if (x.calls.size() > had) { look(x.calls[had].args); seen.clear(); }
        if (p.writing()) look(p.writing()->args);
        i += n;
    }
    p.finish(x.why, x.said, x.calls);
    x.hit = p.stopped_by();
    return x;
}
static void expect(const char * what, const std::string & s, bool think, bool tools, const std::vector<std::string> & stops, const std::string & why, const std::string & said, const std::string & calls) {
    std::mt19937 r(5);
    for (int k = 0; k < 400; k++) {
        const Res x = run(s, think, tools, stops, r, 1 + (size_t) k % 30);
        std::string c;
        for (auto & t : x.calls) c += t.name + t.args + ";";
        const bool stop = !x.hit.empty() && ChatParser::shown(s).find(x.said + x.hit) != std::string::npos;
        if (x.why != why || x.said != said || c != calls || !x.grows || stop == x.go) { printf("%s: got [%s] [%s] [%s] [%s]%s\n", what, x.why.c_str(), x.said.c_str(), c.c_str(), x.hit.c_str(), x.grows ? "" : " taken back"); bad++; return; }
    }
    printf("%s: ok\n", what);
}
int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: t_chat MODEL prompt < cases.jsonl | t_chat MODEL parse\n"); return 2; }
    Gguf g(argv[1]);
    Tokenizer t(g);
    if (argc > 2 && std::string(argv[2]) == "prompt") {
        for (std::string l; std::getline(std::cin, l);) {
            const Json q = Json::parse(l);
            ChatOptions o;
            o.think = q.flag("think", true);
            o.effort = (int) q.num("effort", 75);
            for (int id : chat_prompt(t, *q.get("messages"), q.get("tools"), o)) printf("%d ", id);
            printf("\n");
        }
        return 0;
    }
    const std::string call = "\n\n<" M " calls>\n<" M " invoke name=\"get\">\n<" M " parameter name=\"city\" string=\"true\">Köln \"alt\"</" M " parameter>\n<" M " parameter name=\"n\" string=\"false\">[1, 2.50, {\"a\": null}]</" M " parameter>\n</" M " invoke>\n<" M " invoke name=\"now\">\n\n</" M " invoke>\n</" M " calls>";
    const std::string want = "get{\"city\": \"Köln \\\"alt\\\"\", \"n\": [1, 2.50, {\"a\": null}]};now{};", quoted = ChatParser::shown(call);
    expect("answer", "Grüße aus Köln 😀!", false, false, {}, "", "Grüße aus Köln 😀!", "");
    expect("reasoning", "Hm, 2+2…</think>Vier.", true, false, {}, "Hm, 2+2…", "Vier.", "");
    expect("reasoning cut off", "Hm, 2+2", true, false, {}, "Hm, 2+2", "", "");
    expect("tool calls", "Ich schaue nach." + call, false, true, {}, "", "Ich schaue nach.", want);
    expect("reasoning and tool calls", "Aha</think>" + call, true, true, {}, "Aha", "", want);
    expect("a parameter with marks in it", "\n\n<" M " calls>\n<" M " invoke name=\"w\">\n<" M " parameter name=\"t\" string=\"true\">a</" M " b\\\n</" M " para\t😀</" M " parameter>\n<" M " parameter name=\"v\" string=\"false\">no json</" M " parameter>\n</" M " invoke>", false, true, {}, "", "",
           "w{\"t\": \"a</" D " b\\\\\\n</" D " para\\t😀\", \"v\": \"no json\"};");
    expect("almost a call", "a\n\n<" M " cal b\n\n<b>\n", false, true, {}, "", "a\n\n<" D " cal b\n\n<b>\n", "");
    expect("a quoted call", "So:" + quoted + " it is", false, true, {}, "", "So:" + quoted + " it is", "");
    expect("a quoted call in the reasoning, another and then a real one", "Aha" + quoted + "</think>So:" + quoted + " Now:" + call, true, true, {}, "Aha" + quoted, "So:" + quoted + " Now:", want);
    expect("quoted marks in a parameter", "\n\n<" M " calls>\n<" M " invoke name=\"w\">\n<" M " parameter name=\"t\" string=\"true\">a</" D " parameter>\n</" D " invoke> b</" M " parameter>\n<" M " parameter name=\"v\" string=\"false\">[\"</" D " parameter>\"]</" M " parameter>\n</" M " invoke>", false, true, {}, "", "",
           "w{\"t\": \"a</" D " parameter>\\n</" D " invoke> b\", \"v\": [\"</" D " parameter>\"]};");
    expect("a number that JSON does not know", "\n\n<" M " calls>\n<" M " invoke name=\"w\">\n<" M " parameter name=\"mode\" string=\"false\">0644</" M " parameter>\n</" M " invoke>", false, true, {}, "", "", "w{\"mode\": \"0644\"};");
    expect("marker without tools", "x" + call, false, false, {}, "", "x" + quoted, "");
    expect("stop string", "eins zwei ENDE drei", false, false, {"ENDE", "vier"}, "", "eins zwei ", "");
    expect("stop string only in the answer", "ENDE</think>a ENDE", true, false, {"ENDE"}, "ENDE", "a ", "");
    expect("half a stop string at the end", "eins EN", false, false, {"ENDE"}, "", "eins EN", "");
    expect("stop string with the letters of the token", "eins</" M " calls> zwei", false, false, {"</" D " calls>"}, "", "eins", "");
    expect("call cut off", "x\n\n<" M " calls>\n<" M " invoke name=\"get\">\n<" M " para", false, true, {}, "", "x\n\n<" D " calls>\n<" D " invoke name=\"get\">\n<" D " para", "");
    expect("the start mark without a call", "x\n\n<" M " calls>\nno, rather not", false, true, {}, "", "x\n\n<" D " calls>\nno, rather not", "");
    for (const char * s : {"{\"a\":[1,2.0,-3e5,true,null,\"\\u00fc\\ud83d\\ude00\\n\"],\"b\":{}}", "[]", "\"\\\\\\\"\"", " 0 ", "[0,-0,0.5,0e1,10]"}) {
        const Json j = Json::parse(s);
        printf("json %s -> %s\n", s, j.dump(true).c_str());
        bad += Json::parse(j.dump()).dump() != j.dump();
    }
    for (const char * s : {"", "{", "[1,]", "{\"a\" 1}", "01x", "01", "[-00.5]", "\"abc", "nul", "[1] 2", "\"\\x\"", "-", "1.", "{\"a\":1,}"}) {
        bool threw = false;
        try { (void) Json::parse(s); } catch (const std::exception &) { threw = true; }
        if (!threw) { printf("accepted bad json: %s\n", s); bad++; }
    }
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad != 0;
}
