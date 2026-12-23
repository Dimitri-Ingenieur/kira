// SPDX-License-Identifier: Apache-2.0
// A small JSON reader and writer.  Objects keep their order and numbers keep their spelling.
#pragma once
#include "common.h"
#include <string>
#include <utility>
#include <vector>

struct Json {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    std::string s;                                // text of a string or spelling of a number
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    Json() {}
    Json(bool v) : type(BOOL), b(v) {}
    Json(const char * v) : type(STR), s(v) {}
    Json(const std::string & v) : type(STR), s(v) {}
    Json(int v) : type(NUM), s(std::to_string(v)) {}
    Json(i64 v) : type(NUM), s(std::to_string(v)) {}
    Json(double v);
    static Json array() { Json j; j.type = ARR; return j; }
    static Json object() { Json j; j.type = OBJ; return j; }
    static Json parse(const std::string & text);  // throws std::runtime_error

    Json & set(const std::string & k, Json v) { type = OBJ; for (auto & p : o) if (p.first == k) { p.second = std::move(v); return *this; } o.emplace_back(k, std::move(v)); return *this; }
    Json & add(Json v) { type = ARR; a.push_back(std::move(v)); return *this; }
    const Json * get(const char * k) const { if (type == OBJ) for (auto & p : o) if (p.first == k) return &p.second; return nullptr; }
    bool is(Type t) const { return type == t; }
    double num() const { return type == NUM ? atof(s.c_str()) : type == BOOL ? b : 0; }
    // value of a member, or the default when it is missing or of another kind
    double num(const char * k, double def) const { const Json * j = get(k); return j && j->type == NUM ? j->num() : def; }
    bool   flag(const char * k, bool def) const { const Json * j = get(k); return j && j->type == BOOL ? j->b : def; }
    std::string str(const char * k, const std::string & def = "") const { const Json * j = get(k); return j && j->type == STR ? j->s : def; }

    // spaced: ", " and ": " as Python's json.dumps writes them
    std::string dump(bool spaced = false) const { std::string r; write(r, spaced); return r; }
    void write(std::string & r, bool spaced) const;
    static void quote(std::string & r, const std::string & s);
};
