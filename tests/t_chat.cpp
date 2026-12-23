// SPDX-License-Identifier: Apache-2.0
// t_chat MODEL prompt < cases.jsonl     one {"messages":[...],"tools":[...],"think":bool,"effort":n} per line -> token ids per line
// t_chat MODEL parse                    checks the parser of generated text with random cuts
#include "../src/chat.h"
#include <iostream>
#include <random>
static int bad = 0;
struct Res { std::string why, said; std::vector<ToolCall> calls; bool go = true; };
static Res run(const std::string & s, bool think, bool tools, const std::vector<std::string> & stops, std::mt19937 & r, size_t most) {
    ChatParser p(think, tools, stops);
    Res x;
    for (size_t i = 0; i < s.size() && x.go;) {
        if (think && p.thinking() && s.compare(i, 8, "</think>") == 0) { p.end_think(); x.go = p.feed("", x.why, x.said, x.calls); i += 8; continue; }
        size_t n = 1 + r() % most;
        if (p.thinking()) { const size_t e = s.find("</think>", i); if (e != std::string::npos) n = vmin(n, e - i); }
        x.go = p.feed(s.substr(i, n), x.why, x.said, x.calls);
        i += n;
    }
    p.finish(x.why, x.said, x.calls);
    return x;
}
static void expect(const char * what, const std::string & s, bool think, bool tools, const std::vector<std::string> & stops, const std::string & why, const std::string & said, const std::string & calls) {
    std::mt19937 r(5);
    for (int k = 0; k < 400; k++) {
        const Res x = run(s, think, tools, stops, r, 1 + (size_t) k % 30);
        std::string c;
        for (auto & t : x.calls) c += t.name + t.args + ";";
        if (x.why != why || x.said != said || c != calls) { printf("%s: got [%s] [%s] [%s]\n", what, x.why.c_str(), x.said.c_str(), c.c_str()); bad++; return; }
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
#define D "｜DSML｜"
    const std::string call = "\n\n<" D " calls>\n<" D " invoke name=\"get\">\n<" D " parameter name=\"city\" string=\"true\">Köln \"alt\"</" D " parameter>\n<" D " parameter name=\"n\" string=\"false\">[1, 2.50, {\"a\": null}]</" D " parameter>\n</" D " invoke>\n<" D " invoke name=\"now\">\n\n</" D " invoke>\n</" D " calls>";
    const std::string want = "get{\"city\": \"Köln \\\"alt\\\"\", \"n\": [1, 2.50, {\"a\": null}]};now{};";
    expect("answer", "Grüße aus Köln 😀!", false, false, {}, "", "Grüße aus Köln 😀!", "");
    expect("reasoning", "Hm, 2+2…</think>Vier.", true, false, {}, "Hm, 2+2…", "Vier.", "");
    expect("reasoning cut off", "Hm, 2+2", true, false, {}, "Hm, 2+2", "", "");
    expect("tool calls", "Ich schaue nach." + call, false, true, {}, "", "Ich schaue nach.", want);
    expect("reasoning and tool calls", "Aha</think>" + call, true, true, {}, "Aha", "", want);
    expect("almost a call", "a\n\n<" D " cal b\n\n<b>\n", false, true, {}, "", "a\n\n<" D " cal b\n\n<b>\n", "");
    expect("marker without tools", "x" + call, false, false, {}, "", "x" + call, "");
    expect("stop string", "eins zwei ENDE drei", false, false, {"ENDE", "vier"}, "", "eins zwei ", "");
    expect("stop string only in the answer", "ENDE</think>a ENDE", true, false, {"ENDE"}, "ENDE", "a ", "");
    expect("half a stop string at the end", "eins EN", false, false, {"ENDE"}, "", "eins EN", "");
    expect("call cut off", "x\n\n<" D " calls>\n<" D " invoke name=\"get\">\n<" D " para", false, true, {}, "", "x<" D " calls>\n<" D " invoke name=\"get\">\n<" D " para", "");
    for (const char * s : {"{\"a\":[1,2.0,-3e5,true,null,\"\\u00fc\\ud83d\\ude00\\n\"],\"b\":{}}", "[]", "\"\\\\\\\"\"", " 0 "}) {
        const Json j = Json::parse(s);
        printf("json %s -> %s\n", s, j.dump(true).c_str());
        bad += Json::parse(j.dump()).dump() != j.dump();
    }
    for (const char * s : {"", "{", "[1,]", "{\"a\" 1}", "01x", "\"abc", "nul", "[1] 2", "\"\\x\"", "-", "1.", "{\"a\":1,}"}) {
        bool threw = false;
        try { (void) Json::parse(s); } catch (const std::exception &) { threw = true; }
        if (!threw) { printf("accepted bad json: %s\n", s); bad++; }
    }
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad != 0;
}
