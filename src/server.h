// SPDX-License-Identifier: Apache-2.0
// HTTP server with the APIs of OpenAI and Anthropic.  One request is computed at a time, the others wait in line.
#pragma once
#include "chat.h"
#include "engine.h"
#include "picture.h"
#include "sampler.h"
#include "tokenizer.h"
#include <string>

struct ServerOptions {
    bool guess = true;
    std::string host = "127.0.0.1", api_key, name, cors;
    int port = 8081;
    ChatOptions chat;                             // when the request does not say
    SampleOptions sample;
    std::shared_ptr<Pictures> pictures;           // null: text only
};
int reserve_address(const ServerOptions & o);     // a socket bound to host and port; for use before the model is loaded
// Runs until SIGINT or SIGTERM.  Must be called by the thread that made the engine.
int serve(Engine & e, const Tokenizer & t, const ServerOptions & o, int sock);

extern std::atomic<int> g_signal;                 // number of SIGINT/SIGTERM so far
extern std::atomic<bool> g_term;                  // SIGTERM has come: do not just end the answer
void catch_signals();
