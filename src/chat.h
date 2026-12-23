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
};
int effort_of(const std::string & s);             // a number or a name as in the model's own template; 0 = neither
typedef std::function<std::vector<int>(const Json & block)> PictureTokens;      // content block with a picture -> its tokens
// messages in OpenAI's format; tools may be null.  Text of the messages never turns into control tokens.  Without `pictures`
// they must not hold any.
std::vector<int> chat_prompt(const Tokenizer & t, const Json & messages, const Json * tools, const ChatOptions & o, const PictureTokens & pictures = {});

struct ToolCall { std::string name, args; };      // args: JSON object as text

// Splits the stream of generated text.  Text is given out as soon as it cannot belong to a marker any more.
class ChatParser {
public:
    ChatParser(bool thinking, bool tools, std::vector<std::string> stops = {}) : think(thinking), with_tools(tools), stop(std::move(stops)) {}
    // appends to the outputs; returns false when a stop string was reached
    bool feed(const std::string & bytes, std::string & reasoning, std::string & content, std::vector<ToolCall> & calls);
    void end_think() { flush_think = true; }      // the token </think> was generated
    void finish(std::string & reasoning, std::string & content, std::vector<ToolCall> & calls);
    bool thinking() const { return think; }
    bool any_call() const { return n_calls > 0; }
private:
    void scan_calls(std::vector<ToolCall> & calls);
    bool think, with_tools, in_calls = false, flush_think = false, stopped = false;
    int n_calls = 0;
    std::vector<std::string> stop;
    std::string buf;
};
