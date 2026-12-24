// SPDX-License-Identifier: Apache-2.0
// Anthropic's Messages API as Claude Code speaks it: a request becomes messages for chat_prompt, the answer becomes content
// blocks, which are sent as events or as a whole.
#pragma once
#include "chat.h"

struct MessagesRequest {
    Json messages = Json::array(), tools = Json::array();      // for chat_prompt; tools: those that are known from the start
    ChatOptions chat;
    std::vector<std::string> stops;
    std::string forced;                           // the answer has to begin with this, see call_start
    bool calls = false, one_call = false;         // the model may call tools; no more than one
    bool show = true;                             // reasoning as text; otherwise only in the signature
};
typedef std::function<void(const Json & block)> PictureCheck;                  // throws if nobody can see this picture
// What a prompt cannot hold (a PDF, a picture without the vision file) becomes a note to the model: a conversation that has
// such a thing in it must be able to go on.  Throws std::runtime_error if the request makes no sense.
MessagesRequest messages_request(const Json & q, const ChatOptions & o, const PictureCheck & check);

// Builds the answer.  The client returns its blocks with the next question, and then they must give the same tokens again, or
// the engine could not continue from there.  So reasoning that is not shown travels in the signature, where nobody reads it.
class MessageWriter {
public:
    typedef std::function<void(const Json & event)> Send;
    MessageWriter(const std::string & id, const std::string & model, bool think, bool show, Send send) : id(id), model(model), think(think), show(show), send(std::move(send)) {}
    void start(const Json & usage);
    // new text; `writing` is the call that is not finished yet, `thought` the number of new tokens of reasoning
    void add(const std::string & why, const std::string & said, const std::vector<ToolCall> & calls, const ToolCall * writing, int thought);
    void wait();                                  // nothing new for five seconds
    Json finish(const std::string & reason, const std::string & stop, const Json & usage);       // the whole message
    int  calls() const { return n_calls; }        // so far, with an unfinished one
private:
    enum Kind { NONE, THINK, TEXT, CALL };
    void open(Kind k, const Json & block);
    void delta(const char * type, const char * key, const std::string & text, int tokens = -1);
    void close();
    void call(const ToolCall & c);
    const std::string id, model;
    const bool think, show;                       // there will be reasoning; as text
    const Send send;                              // empty: no events
    Json done = Json::array(), block;             // finished blocks and the open one
    Kind kind = NONE;
    std::string text;                             // of the open block
    int uncounted = 0, n_calls = 0, waits = 0;    // uncounted: tokens of reasoning that no event has told of
};
Json api_error(int code, const std::string & text, const std::string & why = "");       // why: for programs, goes to details
