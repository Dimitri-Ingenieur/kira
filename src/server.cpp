// SPDX-License-Identifier: Apache-2.0
#include "server.h"
#include "anthropic.h"
#include "writer.h"
#include <algorithm>
#include <arpa/inet.h>
#include <condition_variable>
#include <deque>
#include <list>
#include <mutex>
#include <netdb.h>
#include <set>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <system_error>
#include <thread>
#include <unistd.h>

std::atomic<int> g_signal{0};
std::atomic<bool> g_term{false};
void catch_signals() {
    struct sigaction a = {};
    a.sa_handler = [](int s) { if (s == SIGTERM) g_term = true; if (g_signal.fetch_add(s == SIGTERM ? 2 : 1) >= 3) _exit(130); };      // the first Ctrl-C lets the answer end
    sigaction(SIGINT, &a, nullptr);
    sigaction(SIGTERM, &a, nullptr);
    signal(SIGPIPE, SIG_IGN);
}

namespace {
struct HttpError { int code; std::string text; const char * why = ""; };       // why: Anthropic's name for some of them

struct Job {                                      // one request on its way through the engine
    std::vector<int> prompt;
    std::vector<PicturePtr> pictures;             // those in the prompt: they must live until it is computed
    SampleOptions sample;
    int max_new = 0;
    int common = 0;                               // tokens at the start that other conversations will probably share: system text and tools
    std::atomic<bool> cancel{false};
    // filled by the engine thread
    std::mutex m;
    std::condition_variable cv;
    std::deque<int> out;                          // generated tokens; the stop token is not among them
    bool done = false, stopped = false;           // stopped: by the model itself
    int prefill = 0, cached = 0;                  // prompt tokens done, taken over
    std::string error;
    double t_prompt = 0, t_gen = 0;
    int made = 0;
    void push(std::function<void()> f) { { std::lock_guard<std::mutex> l(m); f(); } cv.notify_all(); }
};

class Conn {                                      // one HTTP connection, one request
public:
    explicit Conn(int f) : fd(f) {
        timeval t = {60, 0};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
        const int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    }
    ~Conn() { shutdown(fd, SHUT_WR); close(fd); }
    std::string method, path, body;
    std::vector<std::pair<std::string, std::string>> head;
    std::string cors;
    std::string header(const char * k) const { for (auto & h : head) if (h.first == k) return h.second; return ""; }
    bool gone() const {                           // has the other side closed?
        pollfd p = {fd, POLLIN | POLLRDHUP, 0};
        return poll(&p, 1, 0) > 0 && (p.revents & (POLLERR | POLLHUP | POLLRDHUP));
    }
    bool send_all(const char * d, size_t n) const {
        while (n) {
            const ssize_t r = ::send(fd, d, n, MSG_NOSIGNAL);
            if (r <= 0) { if (r < 0 && errno == EINTR) continue; return false; }
            d += r;
            n -= (size_t) r;
        }
        return true;
    }
    bool send_all(const std::string & s) const { return send_all(s.data(), s.size()); }
    bool reply(int code, const std::string & text, const char * type = "application/json") const {
        const char * why = code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 404 ? "Not Found" :
                           code == 405 ? "Method Not Allowed" : code == 413 ? "Content Too Large" : code == 503 ? "Service Unavailable" : "Internal Server Error";
        const char * retry = code == 401 ? "x-should-retry: false\r\n" : "";     // Claude Code would try for minutes without a word
        return send_all(strf("HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n%s", code, why, type, text.size(), retry) + cors + "\r\n" + (method == "HEAD" ? "" : text));
    }
    bool events() const { return send_all("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n" + cors + "\r\n"); }
    bool fail(const HttpError & x) const {
        if (path.compare(0, 12, "/v1/messages") == 0 || !header("anthropic-version").empty()) return reply(x.code, api_error(x.code, x.text, x.why).dump());
        Json e = Json::object(), r = Json::object();
        e.set("message", x.text).set("type", x.code < 500 ? "invalid_request_error" : "server_error").set("code", x.code);
        r.set("error", e);
        return reply(x.code, r.dump());
    }
    void read() {
        std::string in;
        size_t end;
        while ((end = in.find("\r\n\r\n")) == std::string::npos) {
            if (in.size() > 65536) throw HttpError{413, "the header is too long"};
            more(in);
        }
        size_t p = in.find("\r\n");
        const std::string first = in.substr(0, p);
        const size_t a = first.find(' '), b = first.find(' ', a + 1);
        if (a == std::string::npos || b == std::string::npos) throw HttpError{400, "not an HTTP request"};
        method = first.substr(0, a);
        path = first.substr(a + 1, b - a - 1);
        path = path.substr(0, path.find('?'));
        for (p += 2; p < end + 2;) {
            const size_t q = in.find("\r\n", p), c = in.find(':', p);
            if (c != std::string::npos && c < q) {
                std::string k = in.substr(p, c - p), v = in.substr(c + 1, q - c - 1);
                for (char & x : k) x = (char) tolower((u8) x);
                while (!v.empty() && (v[0] == ' ' || v[0] == '\t')) v.erase(0, 1);
                while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
                head.emplace_back(k, v);
            }
            p = q + 2;
        }
        in.erase(0, end + 4);
        constexpr size_t MOST = (size_t) 64 << 20;
        std::string te = header("transfer-encoding");
        for (char & x : te) x = (char) tolower((u8) x);
        const std::string len = header("content-length");
        if ((!te.empty() || (!len.empty() && len != "0")) && header("expect").find("100") == 0) send_all("HTTP/1.1 100 Continue\r\n\r\n");
        if (te.find("chunked") != std::string::npos) {
            for (;;) {
                size_t nl;
                while ((nl = in.find("\r\n")) == std::string::npos) more(in);
                const size_t n = strtoull(in.c_str(), nullptr, 16);
                if (n > MOST || body.size() + n > MOST) throw HttpError{413, "the request is too long"};
                while (in.size() < nl + 2 + n + 2) more(in);
                body.append(in, nl + 2, n);
                in.erase(0, nl + 2 + n + 2);
                if (!n) break;
            }
        } else if (!len.empty()) {
            const size_t n = strtoull(len.c_str(), nullptr, 10);
            if (n > MOST) throw HttpError{413, "the request is too long"};
            while (in.size() < n) more(in);
            body = in.substr(0, n);
        }
    }
private:
    void more(std::string & in) const {
        char b[16384];
        ssize_t r;
        do r = recv(fd, b, sizeof b, 0); while (r < 0 && errno == EINTR);
        if (r <= 0) throw HttpError{0, ""};       // closed or too slow
        in.append(b, (size_t) r);
    }
    int fd;
};

const char * const CLOSING = "the server is shutting down";

struct Server {
    Engine & e;
    const Tokenizer & t;
    const ServerOptions & o;
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> line;
    std::atomic<int> conns{0}, busy{0};
    std::mutex fm;
    std::set<int> fds;                            // open connections
    std::atomic<u64> count{0};
    std::string stats = "{}";                     // written by the engine thread, guarded by m
    const time_t born = time(nullptr);
    const int think_start = t.find("<think>"), think_end = t.find("</think>"), user = t.find("<\xef\xbd\x9cUser\xef\xbd\x9c>"), dsml = t.find(ChatParser::shown(ChatParser::MARK));

    // ------------------------------------------------------------------------------------------------ engine thread
    void work(Job & j) {
        const double t0 = now_s();
        const int n = (int) j.prompt.size();
        const int keep = e.reuse(j.prompt);
        j.push([&] { j.cached = j.prefill = keep; });
        const float * z = nullptr;
        int at = keep;
        e.on_progress = [&](int done, int) { j.push([&] { j.prefill = at + done; }); return !j.cancel.load() && !g_signal.load(); };
        for (int to : {j.common, n}) if (to > at && (to == n || e.reaches(to))) {
            if (!(z = e.eval(j.prompt.data() + at, to - at))) break;
            if (to < n) e.checkpoint();           // here they may go on
            at = to;
        }
        e.on_progress = nullptr;
        if (!z) { if (!j.cancel.load()) j.push([&] { j.error = CLOSING; }); return; }
        e.checkpoint(1);                          // the next question usually differs from the last prompt token on
        const double t1 = now_s();
        j.push([&] { j.prefill = n; j.t_prompt = t1 - t0; });
        Writer w(e, j.sample, j.prompt, z, o.guess);
        const std::vector<int> & made = w.made;
        bool told = false;
        while ((int) made.size() < j.max_new && !j.cancel.load() && g_signal.load() < 2) {
            if (g_signal.load() && !told) { told = true; KIRA_LOG("\nstopping after this answer; Ctrl-C again stops it now"); }
            const int id = w.pick();
            if (id == t.eos) { j.push([&] { j.stopped = true; }); break; }
            j.push([&] { j.out.push_back(id); j.made++; j.t_gen = now_s() - t1; });
            if ((int) made.size() >= j.max_new) break;
            w.go_on();
        }
        w.finish();
        j.push([&] {
            j.t_gen = now_s() - t1;
            if (g_signal.load() >= 2 && !j.stopped && !j.cancel.load() && j.made < j.max_new) j.error = CLOSING;      // cut off, not finished
        });
    }
    void loop() {
        double saved = now_s();
        while (!g_signal.load()) {
            std::shared_ptr<Job> j;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait_for(l, std::chrono::milliseconds(200), [&] { return !line.empty(); });
                if (line.empty()) continue;
                j = line.front();
                line.pop_front();
            }
            if (!j->cancel) {
                busy = 1;
                const StoreStats a = e.experts().st;
                try { work(*j); }
                catch (const std::exception & x) {
                    e.on_progress = nullptr;
                    try { e.clear(); } catch (...) {}
                    j->push([&] { j->error = x.what(); });
                    KIRA_LOG("error: %s", x.what());
                }
                const StoreStats & b = e.experts().st;
                const double all = vmax(1.0, (double) (b.vram + b.ram + b.disk - a.vram - a.ram - a.disk));
                KIRA_LOG("%s%zu prompt tokens (%d reused) in %.2f s = %.0f/s, %d generated in %.2f s = %.1f/s; experts VRAM %.0f%% RAM %.0f%% disk %.1f%%",
                       j->cancel ? "stopped: " : "", j->prompt.size(), j->cached, j->t_prompt, (double) (j->prefill - j->cached) / vmax(1e-9, j->t_prompt),
                       j->made, j->t_gen, (double) j->made / vmax(1e-9, j->t_gen), 100 * (double) (b.vram - a.vram) / all, 100 * (double) (b.ram - a.ram) / all, 100 * (double) (b.disk - a.disk) / all);
                const std::string s = stats_json();
                { std::lock_guard<std::mutex> l(m); stats = s; }
                busy = 0;
            }
            j->push([&] { j->done = true; });
            if (now_s() - saved > 300) { e.experts().save_usage(); saved = now_s(); }
        }
        std::deque<std::shared_ptr<Job>> left;
        { std::lock_guard<std::mutex> l(m); left.swap(line); }
        for (auto & j : left) j->push([&] { j->error = CLOSING; j->done = true; });
    }
    std::string stats_json() {
        const StoreStats & s = e.experts().st;
        Json x = Json::object(), y = Json::object();
        x.set("vram", (i64) s.vram).set("ram", (i64) s.ram).set("disk", (i64) s.disk).set("streamed", (i64) s.streamed).set("swaps", (i64) s.swaps);
        x.set("vram_gb", (double) e.experts().vram_bytes() / 1e9).set("ram_gb", (double) e.experts().ram_bytes() / 1e9);
        const Profile & p = e.prof;
        y.set("tokens", (i64) p.tokens).set("total_s", p.total).set("wait_for_routing_s", p.route_wait).set("experts_s", p.few).set("cpu_experts_s", s.t_cpu)
         .set("disk_s", s.t_disk).set("vision_s", p.vision).set("engram_s", p.engram).set("gpu_launches", (i64) p.launches);
        Json r = Json::object();
        r.set("experts", x).set("time", y).set("context", e.ctx()).set("tokens_held", e.n_past());
        return r.dump();
    }

    // ------------------------------------------------------------------------------------------------ connections
    static std::vector<std::string> stops(const Json & q) {
        std::vector<std::string> v;
        if (const Json * s = q.get("stop")) {
            if (s->is(Json::STR)) v.push_back(s->s);
            if (s->is(Json::ARR)) for (auto & x : s->a) if (x.is(Json::STR)) v.push_back(x.s);
        }
        return v;
    }
    std::shared_ptr<Job> make_job(const Json & q) const {
        std::shared_ptr<Job> j(new Job);
        SampleOptions & s = j->sample;
        s = o.sample;
        s.temp = (float) q.num("temperature", s.temp);
        s.top_p = (float) q.num("top_p", s.top_p);
        s.min_p = (float) q.num("min_p", s.min_p);
        s.top_k = (int) q.num("top_k", s.top_k);
        s.presence = (float) q.num("presence_penalty", s.presence);
        s.frequency = (float) q.num("frequency_penalty", s.frequency);
        s.repeat = (float) q.num("repeat_penalty", s.repeat);
        s.seed = (u64) vmax(0.0, q.num("seed", (double) s.seed));
        if (s.repeat <= 0) throw HttpError{400, "repeat_penalty must be positive"};
        if (const Json * b = q.get("logit_bias")) for (auto & p : b->o) s.bias.emplace_back(atoi(p.first.c_str()), (float) p.second.num());
        if (q.num("n", 1) != 1) throw HttpError{400, "n must be 1"};
        j->max_new = (int) vmin(1e9, vmax(-1.0, q.num("max_completion_tokens", q.num("max_tokens", 1e9))));
        return j;
    }
    void enqueue(const std::shared_ptr<Job> & j) {
        const int room = e.ctx() - (int) j->prompt.size();
        if (room < 1) throw HttpError{400, strf("the prompt has %zu tokens, the context %d (start with a larger --ctx)", j->prompt.size(), e.ctx())};
        if (j->max_new < 0) throw HttpError{400, "max_tokens must not be negative"};
        j->max_new = vmin(j->max_new, room);
        const std::vector<int> & p = j->prompt;
        const size_t u = (size_t) (std::find(p.begin(), p.end(), user) - p.begin());
        if (u >= 4096 && u < p.size()) j->common = (int) u;                    // stopping there costs a pass, which must be worth it
        { std::lock_guard<std::mutex> l(m); line.push_back(j); }
        cv.notify_all();
    }
    ChatOptions chat_options(const Json & q) const {
        ChatOptions c = o.chat;
        auto effort = [&](const Json * v) {
            if (!v) return;
            if (v->is(Json::NUM)) { c.think = v->num() > 0; c.effort = (int) vmin(100.0, vmax(1.0, v->num())); }
            if (!v->is(Json::STR)) return;
            const std::string & s = v->s;
            if (s == "none") { c.think = false; return; }
            const int f = effort_of(s);
            if (!f) throw HttpError{400, "unknown reasoning_effort '" + s + "'"};
            c.think = true;
            c.effort = f;
        };
        effort(q.get("reasoning_effort"));
        if (const Json * r = q.get("reasoning")) effort(r->get("effort"));
        if (const Json * k = q.get("chat_template_kwargs")) {
            effort(k->get("reasoning_effort"));
            c.think = k->flag("enable_thinking", k->flag("thinking", c.think));
        }
        if (const Json * k = q.get("thinking")) {                          // {"type": "enabled" | "disabled"}
            const std::string ty = k->str("type");
            if (ty == "disabled") c.think = false;
            if (ty == "enabled") c.think = true;
        }
        return c;
    }
    static Json usage(const Job & j) {
        Json u = Json::object(), d = Json::object();
        const int n = (int) j.prompt.size();
        d.set("cached_tokens", j.cached);
        u.set("prompt_tokens", n).set("completion_tokens", j.made).set("total_tokens", n + j.made).set("prompt_tokens_details", d);
        return u;
    }
    static double r1(double v) { return (double) (i64) (v * 10 + 0.5) / 10; }
    static Json timings(const Job & j) {
        Json x = Json::object();
        const int n = (int) j.prompt.size() - j.cached;
        x.set("cache_n", j.cached).set("prompt_n", n).set("prompt_ms", r1(j.t_prompt * 1e3)).set("prompt_per_second", r1(n / vmax(1e-9, j.t_prompt)));
        x.set("predicted_n", j.made).set("predicted_ms", r1(j.t_gen * 1e3)).set("predicted_per_second", r1(j.made / vmax(1e-9, j.t_gen)));
        return x;
    }

    PictureTokens look(Job & j) const {           // the tokens of the pictures in a prompt; null without the vision file
        if (!o.pictures) return nullptr;
        return [&](const Json & block) {
            const PicturePtr p = o.pictures->add(picture_file(block, false));
            j.pictures.push_back(p);
            std::vector<int> v;
            for (int i = 0; i < p->tokens(); i++) v.push_back(p->id(i));
            return v;
        };
    }
    // a prompt may end inside an answer; the last of the two marks tells whether it is still reasoning
    bool reasoning(const std::vector<int> & prompt) const {
        for (size_t i = prompt.size(); i--;) { if (prompt[i] == think_end) return false; if (prompt[i] == think_start) return true; }
        return false;
    }
    struct Piece { std::string why, said; std::vector<ToolCall> calls; int thought = 0; };       // thought: tokens of reasoning
    // The next piece of an answer, after half a second at most and then perhaps empty.  False: there is no more.
    bool next(Job & j, ChatParser & ps, Piece & p) const {
        std::deque<int> got;
        bool done;
        {
            std::unique_lock<std::mutex> l(j.m);
            j.cv.wait_for(l, std::chrono::milliseconds(500), [&] { return !j.out.empty() || j.done; });
            got.swap(j.out);
            done = j.done;
        }
        for (int k : got) {
            p.thought += ps.thinking();
            if (k == think_end && ps.thinking()) { ps.end_think(); (void) ps.feed("", p.why, p.said, p.calls); continue; }
            if (t.control(k) && k != dsml) continue;
            if (!ps.feed(k == dsml ? ChatParser::MARK : t.bytes(k), p.why, p.said, p.calls)) { j.cancel = true; break; }
        }
        return !done;
    }

    void generate(Conn & c, const Json & q, bool chat) {
        std::shared_ptr<Job> j = make_job(q);
        if (!j->max_new) j->max_new = 1;
        const bool stream = q.flag("stream", false);
        ChatOptions co;
        const Json * tools = nullptr;
        bool echo = false;
        if (chat) {
            const Json * ms = q.get("messages");
            if (!ms) throw HttpError{400, "messages is missing"};
            co = chat_options(q);
            tools = q.get("tools");
            if (tools && (!tools->is(Json::ARR) || tools->a.empty())) tools = nullptr;
            if (tools && q.str("tool_choice") == "none") tools = nullptr;
            j->prompt = chat_prompt(t, *ms, tools, co, look(*j));
        } else {
            const Json * p = q.get("prompt");
            if (p && p->is(Json::ARR) && p->a.size() == 1 && p->a[0].is(Json::STR)) p = &p->a[0];
            if (!p) throw HttpError{400, "prompt is missing"};
            if (p->is(Json::STR)) j->prompt = t.encode(p->s, true);
            else if (p->is(Json::ARR)) for (auto & x : p->a) {
                const int id = x.is(Json::NUM) ? (int) x.num() : -1;
                if (id < 0 || id >= t.size()) throw HttpError{400, "prompt must be a text or a list of token ids"};
                j->prompt.push_back(id);
            }
            if (t.bos >= 0 && (j->prompt.empty() || j->prompt[0] != t.bos)) j->prompt.insert(j->prompt.begin(), t.bos);
            echo = q.flag("echo", false);
        }
        enqueue(j);

        ChatParser ps(chat && co.think && reasoning(j->prompt), tools != nullptr, stops(q));
        const std::string id = strf("%s-%llx%04llx", chat ? "chatcmpl" : "cmpl", (unsigned long long) born, (unsigned long long) ++count);
        const std::string name = q.str("model", o.name);
        auto frame = [&](Json choice) {
            Json r = Json::object(), l = Json::array();
            r.set("id", id).set("object", chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion").set("created", (i64) time(nullptr)).set("model", name);
            if (!choice.is(Json::NUL)) l.add(std::move(choice));
            r.set("choices", l);
            return r;
        };
        auto send = [&](const Json & r) { return c.send_all("data: " + r.dump() + "\n\n"); };
        std::string why, text;                    // whole answer when not streaming
        std::vector<ToolCall> calls;
        bool alive = true, started = false;
        auto begin = [&] {
            if (started) return;
            started = true;
            alive &= c.events();
            if (chat) {
                Json d = Json::object(), ch = Json::object();
                d.set("role", "assistant").set("content", "");
                ch.set("index", 0).set("delta", d).set("finish_reason", Json());
                alive &= send(frame(ch));
            }
        };
        auto give = [&](const std::string & r, const std::string & s, const std::vector<ToolCall> & tc) {
            if (!stream) { why += r; text += s; calls.insert(calls.end(), tc.begin(), tc.end()); return; }
            if (r.empty() && s.empty() && tc.empty()) return;
            begin();
            Json ch = Json::object();
            ch.set("index", 0);
            if (chat) {
                Json d = Json::object();
                if (!r.empty()) d.set("reasoning_content", r);
                if (!s.empty()) d.set("content", s);
                if (!tc.empty()) {
                    Json l = Json::array();
                    for (auto & x : tc) l.add(call_json(x, id, calls.size(), true)), calls.push_back(x);
                    d.set("tool_calls", l);
                }
                ch.set("delta", d);
            } else ch.set("text", s);
            ch.set("finish_reason", Json());
            alive &= send(frame(ch));
        };
        if (echo) { const std::string s = t.decode(j->prompt); give("", s, {}); }

        double beat = now_s();
        for (bool more = true; more;) {
            Piece p;
            more = next(*j, ps, p);
            if (!more && !j->error.empty() && !started) throw HttpError{500, j->error};
            give(p.why, p.said, p.calls);
            if (more && now_s() - beat > 5) {     // keeps connections open during long prompts and notices closed ones
                beat = now_s();
                if (stream) { begin(); alive &= c.send_all(strf(": %d of %zu prompt tokens\n\n", j->prefill, j->prompt.size())); }
            }
            if (!alive || c.gone()) { j->cancel = true; return; }
        }
        std::string r, s;
        std::vector<ToolCall> tc;
        ps.finish(r, s, tc);
        give(r, s, tc);
        const std::string reason = !calls.empty() ? "tool_calls" : j->stopped || j->cancel ? "stop" : "length";
        if (stream) {
            begin();
            Json ch = Json::object();
            ch.set("index", 0);
            if (chat) ch.set("delta", Json::object()); else ch.set("text", "");
            ch.set("finish_reason", reason);
            Json f = frame(ch);
            f.set("timings", timings(*j));
            const Json * so = q.get("stream_options");
            const bool u = so && so->flag("include_usage", false);
            if (!j->error.empty()) { Json x = Json::object(); x.set("message", j->error); f.set("error", x); }
            send(f);
            if (u) { Json z = frame(Json()); z.set("usage", usage(*j)); send(z); }
            c.send_all("data: [DONE]\n\n");
            return;
        }
        if (!j->error.empty()) throw HttpError{500, j->error};
        Json ch = Json::object();
        ch.set("index", 0);
        if (chat) {
            Json ms = Json::object();
            ms.set("role", "assistant").set("content", text.empty() && !calls.empty() ? Json() : Json(text));
            if (!why.empty()) ms.set("reasoning_content", why);
            if (!calls.empty()) { Json l = Json::array(); for (size_t i = 0; i < calls.size(); i++) l.add(call_json(calls[i], id, i, false)); ms.set("tool_calls", l); }
            ch.set("message", ms);
        } else ch.set("text", text);
        ch.set("finish_reason", reason);
        Json f = frame(ch);
        f.set("usage", usage(*j)).set("timings", timings(*j));
        c.reply(200, f.dump());
    }
    // ---- Anthropic's API
    static Json spent(const Job & j, int thought) {
        Json u = Json::object(), d = Json::object();
        d.set("thinking_tokens", thought);
        u.set("input_tokens", (int) j.prompt.size() - j.cached).set("cache_creation_input_tokens", 0).set("cache_read_input_tokens", j.cached).set("output_tokens", j.made).set("output_tokens_details", d);
        return u;
    }
    void messages(Conn & c, const Json & q, bool count) {
        auto has = [&](const char * k) { const Json * x = q.get(k); return x && !x->is(Json::NUL); };
        // these two would get a wrong answer if they were passed over; the SDKs then send the whole conversation
        if (has("thread")) throw HttpError{400, "thread is not available: this server keeps no conversations, send the whole one", "thread_unsupported_request"};
        if (has("compaction") && !count) throw HttpError{400, "compaction is not available: ask for a summary in a message"};
        std::shared_ptr<Job> j = make_job(q);
        const PictureTokens see = look(*j);
        const MessagesRequest r = messages_request(q, o.chat, [&](const Json & block) {
            KIRA_CHECK(see, "the server was started without the vision file (--mmproj)");
            (void) see(block);
        });
        j->prompt = chat_prompt(t, r.messages, &r.tools, r.chat, see);
        t.encode(ChatParser::shown(r.forced), true, j->prompt);
        const int n = (int) j->prompt.size(), most = e.ctx() - vmin(j->max_new, vmin(8192, e.ctx() / 8));      // room for a short answer at least
        if (count) { Json x = Json::object(); x.set("input_tokens", n); c.reply(200, x.dump()); return; }
        if (n > most) throw HttpError{400, strf("prompt is too long: %d tokens > %d maximum", n, most)};       // at these words Claude Code sums up the conversation
        const bool cut = j->max_new > e.ctx() - n;                             // the end of the context comes first
        enqueue(j);

        const bool think = r.chat.think && reasoning(j->prompt), stream = q.flag("stream", false);
        ChatParser ps(think, r.calls, r.stops);
        bool alive = true, started = false;
        MessageWriter w(strf("msg_%llx%04llx", (unsigned long long) born, (unsigned long long) ++this->count), q.str("model", o.name), think, r.show,
                        stream ? [&](const Json & x) { alive &= c.send_all("event: " + x.str("type") + "\ndata: " + x.dump() + "\n\n"); } : MessageWriter::Send());
        Piece first;
        (void) ps.feed(r.forced, first.why, first.said, first.calls);
        int thought = 0;
        auto use = [&] { std::lock_guard<std::mutex> l(j->m); return spent(*j, thought); };
        double beat = now_s();
        for (bool more = true; more;) {
            Piece p;
            more = next(*j, ps, p);
            if (!more && !j->error.empty()) {
                if (!started) throw HttpError{500, j->error};
                c.send_all("event: error\ndata: " + api_error(500, j->error).dump() + "\n\n");
                return;
            }
            if (stream && !started) {
                started = true;
                alive &= c.events();
                w.start(use());
            }
            thought += p.thought;
            if (r.one_call && !p.calls.empty()) { p.calls.resize(1); j->cancel = true; more = false; }
            w.add(p.why, p.said, p.calls, r.one_call && !p.calls.empty() ? nullptr : ps.writing(), p.thought);
            if (more && now_s() - beat > 5) { beat = now_s(); w.wait(); }
            if (!alive || c.gone()) { j->cancel = true; return; }
        }
        Piece p;
        if (!ps.calling() || (j->stopped && !w.calls())) ps.finish(p.why, p.said, p.calls);        // the start of a call that never came is text
        w.add(p.why, p.said, p.calls, nullptr, 0);
        const bool by_itself = j->cancel || (j->stopped && !ps.writing());     // not in the middle of a call: nobody should run that
        const Json m = w.finish(!ps.stopped_by().empty() ? "stop_sequence" : by_itself ? (w.calls() ? "tool_use" : "end_turn") : cut && !j->stopped ? "model_context_window_exceeded" : "max_tokens", ps.stopped_by(), use());
        if (!stream) c.reply(200, m.dump());
    }
    static Json call_json(const ToolCall & x, const std::string & id, size_t i, bool index) {
        Json f = Json::object(), r = Json::object();
        f.set("name", x.name).set("arguments", x.args);
        if (index) r.set("index", (int) i);
        r.set("id", strf("call_%s_%zu", id.substr(id.find('-') + 1).c_str(), i)).set("type", "function").set("function", f);
        return r;
    }

    void handle(int fd) {
        Conn c(fd);
        struct Here { Server & s; int fd; ~Here() { std::lock_guard<std::mutex> l(s.fm); s.fds.erase(fd); } } here{*this, fd};      // before it is closed
        try {
            c.read();
            if (!o.cors.empty()) c.cors = "Access-Control-Allow-Origin: " + o.cors + "\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
            if (c.method == "OPTIONS") { c.reply(204, ""); return; }
            if (c.path == "/health" || c.path == "/v1/health") { c.reply(200, "{\"status\":\"ok\"}"); return; }
            if (!o.api_key.empty() && c.header("authorization") != "Bearer " + o.api_key && c.header("x-api-key") != o.api_key) throw HttpError{401, "missing or wrong API key"};
            auto asked = [&] {
                if (c.method != "POST") throw HttpError{405, "use POST"};
                Json q;
                try { q = Json::parse(c.body); } catch (const std::exception & x) { throw HttpError{400, x.what()}; }
                if (!q.is(Json::OBJ)) throw HttpError{400, "the body must be a JSON object"};
                return q;
            };
            if (c.path == "/v1/models" || c.path == "/models" || c.path == "/v1/models/" + o.name) {
                Json x = Json::object(), l = Json::array(), r = Json::object();      // for the clients of both APIs
                x.set("id", o.name).set("object", "model").set("created", (i64) born).set("owned_by", "local").set("context_length", e.ctx()).set("max_model_len", e.ctx());
                char when[32];
                tm g;
                strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%SZ", gmtime_r(&born, &g));
                x.set("type", "model").set("display_name", o.name).set("created_at", when).set("max_input_tokens", e.ctx()).set("max_tokens", e.ctx());
                l.add(x);
                r.set("object", "list").set("data", l).set("has_more", false).set("first_id", o.name).set("last_id", o.name);
                c.reply(200, (c.path.size() > 10 ? x : r).dump());
            } else if (c.path == "/stats") {
                std::string s;
                { std::lock_guard<std::mutex> l(m); s = stats; }
                c.reply(200, s);
            } else if (c.path == "/v1/chat/completions" || c.path == "/chat/completions" || c.path == "/v1/completions" || c.path == "/completions") {
                const Json q = asked();
                try { generate(c, q, c.path.find("chat") != std::string::npos); } catch (const std::runtime_error & x) { throw HttpError{400, x.what()}; }
            } else if (c.path == "/v1/messages" || c.path == "/v1/messages/count_tokens") {
                const Json q = asked();
                try { messages(c, q, c.path.size() > 12); } catch (const std::runtime_error & x) { throw HttpError{400, x.what()}; }
            } else throw HttpError{404, "nothing at " + c.path};
        } catch (const HttpError & x) {
            if (x.code) c.fail(x);
        } catch (const std::exception & x) { c.fail({500, x.what()}); }
    }
};
}  // namespace

int reserve_address(const ServerOptions & o) {
    addrinfo hint = {}, * res = nullptr;
    hint.ai_socktype = SOCK_STREAM;
    hint.ai_flags = AI_PASSIVE;
    KIRA_CHECK(getaddrinfo(o.host.c_str(), std::to_string(o.port).c_str(), &hint, &res) == 0 && res, "cannot resolve the address %s", o.host.c_str());
    const int s = socket(res->ai_family, SOCK_STREAM | SOCK_CLOEXEC, 0);
    const int one = 1;
    if (s >= 0) setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    const bool ok = s >= 0 && bind(s, res->ai_addr, res->ai_addrlen) == 0;
    const int err = errno;
    freeaddrinfo(res);
    KIRA_CHECK(ok, "cannot listen on %s:%d: %s", o.host.c_str(), o.port, strerror(err));
    return s;
}
int serve(Engine & e, const Tokenizer & t, const ServerOptions & o, int s) {
    KIRA_CHECK(listen(s, 64) == 0, "cannot listen on %s:%d: %s", o.host.c_str(), o.port, strerror(errno));
    Server sv{e, t, o, {}, {}, {}, {}, {}, {}, {}, {}, "{}"};
    std::thread door([&] {
        unpin_thread();                           // connections must stay away from the core that feeds the GPU
        while (!g_signal.load()) {
            pollfd p = {s, POLLIN, 0};
            if (poll(&p, 1, 200) <= 0) continue;
            const int c = accept4(s, nullptr, nullptr, SOCK_CLOEXEC);
            if (c < 0) continue;
            if (sv.conns.load() >= 256) { close(c); continue; }
            sv.conns++;
            { std::lock_guard<std::mutex> l(sv.fm); sv.fds.insert(c); }
            try { std::thread([&sv, c] { sv.handle(c); sv.conns--; }).detach(); }
            catch (const std::system_error &) {   // the system allows no more threads
                { std::lock_guard<std::mutex> l(sv.fm); sv.fds.erase(c); }
                close(c);
                sv.conns--;
            }
        }
        close(s);
    });
    KIRA_LOG("listening on http://%s:%d/v1 (model \"%s\"); for Claude Code ANTHROPIC_BASE_URL=http://%s:%d", o.host.c_str(), o.port, o.name.c_str(), o.host.c_str(), o.port);
    sv.loop();
    door.join();
    for (int i = 0; i < 100 && sv.conns.load(); i++) usleep(50000);        // let them say goodbye
    { std::lock_guard<std::mutex> l(sv.fm); for (int c : sv.fds) shutdown(c, SHUT_RDWR); }      // those who still have not: their threads use sv
    while (sv.conns.load()) usleep(10000);
    return 0;
}
