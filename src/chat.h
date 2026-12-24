// SPDX-License-Identifier: Apache-2.0
// The conversation format of DeepSeek V4.1: messages -> tokens, and the model's text -> reasoning, answer, tool calls.
// The wording of the prompts in chat.cpp is that of DeepSeek's encoding/encoding.py, Copyright (c) 2023 DeepSeek, MIT
// License; see LICENSES/MIT-DeepSeek.txt.
#pragma once
#include "json.h"
#include "tokenizer.h"
#include <functional>
#include <string>
#include <vector>

struct ChatOptions {
    bool think = true;
    int effort = 75;                              // 1..100, a hint to the model and not a limit
    std::string schema;                           // JSON schema that the answer shall follow: also a hint
    bool aside = false;                           // the last message is a remark of the server and no new question
};
int effort_of(const std::string & s);             // a number or a name as in the model's own template; 0 = neither
typedef std::function<std::vector<int>(const Json & block)> PictureTokens;      // content block with a picture -> its tokens
// messages in OpenAI's format; tools may be null.  Text of the messages never turns into control tokens.  Without `pictures`
// they must not hold any.
std::vector<int> chat_prompt(const Tokenizer & t, const Json & messages, const Json * tools, const ChatOptions & o, const PictureTokens & pictures = {});

struct ToolCall { std::string name, args; };      // args: JSON object as text
std::string call_start(const std::string & tool); // how an answer begins that has to call this tool, or any if it is empty; with MARK

// Splits the stream of generated text.  Text is given out as soon as it cannot belong to a marker any more.
class ChatParser {
public:
    // Calls are written with the control token DSML, and feed() gets this byte for it, which occurs in no text.  The same letters
    // from ordinary tokens are a quotation: a file or a web page that shows a call must not start one.
    static constexpr const char * MARK = "\xff";
    static std::string shown(std::string s);      // with the letters of the token again
    ChatParser(bool thinking, bool tools, std::vector<std::string> stops = {}) : think(thinking), with_tools(tools), stop(std::move(stops)) {}
    // appends to the outputs; returns false when a stop string was reached
    bool feed(const std::string & bytes, std::string & reasoning, std::string & content, std::vector<ToolCall> & calls);
    void end_think() { flush_think = true; }      // the token </think> was generated
    void finish(std::string & reasoning, std::string & content, std::vector<ToolCall> & calls);
    bool thinking() const { return think; }
    bool calling() const { return in_calls; }     // the text has come to the tool calls, nothing else follows
    const ToolCall * writing() const { return at == OUTSIDE ? nullptr : &call; }       // the unfinished call; its args only grow
    const std::string & stopped_by() const { return hit; }                             // the stop string
private:
    void scan_calls(std::vector<ToolCall> & calls);
    bool think, with_tools, in_calls = false, flush_think = false, stopped = false;
    enum { OUTSIDE, BETWEEN, TEXT, VALUE } at = OUTSIDE;       // of a call; between its parameters; in one that is text or JSON
    ToolCall call;
    int n_calls = 0;
    std::vector<std::string> stop;
    std::string buf, hit, raw;                    // raw: all since the newlines before the calls, until one of them is complete
};
