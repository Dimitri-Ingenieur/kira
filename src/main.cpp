// SPDX-License-Identifier: Apache-2.0
// kira (Kernel Inference Runtime Accelerator): runs DeepSeek V4.1 Flash GGUF files on one graphics card (AMD or NVIDIA) with VRAM, RAM and SSD together.
#include "chat.h"
#include "engine.h"
#include "sampler.h"
#include "writer.h"
#include "selftest.h"
#include "server.h"
#include "tokenizer.h"
#include <algorithm>
#include <dirent.h>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>

static const char * USAGE =
"kira - Kernel Inference Runtime Accelerator\n"
"\n"
"kira COMMAND [MODEL] [options]\n"
"\n"
"  serve MODEL            HTTP server with the APIs of OpenAI and Anthropic (default)\n"
"  chat MODEL             conversation in the terminal\n"
"  run MODEL -p TEXT      one answer; with --image FILE about a picture\n"
"  bench MODEL            measures prompt and answer speed and shows where the time goes\n"
"  selftest [PART]        compares every GPU kernel with the CPU on this machine, needs no model;\n"
"                         PART small, wide or speed runs a third of it (the first two may run at the same time)\n"
"  info MODEL             what is in the file\n"
"\n"
"MODEL is the directory with the .gguf parts, the one above it, or the first part.\n"
"\n"
"  --ctx N                context in tokens (65536)\n"
"  --ubatch N             prompt tokens per pass (4096; more = faster long prompts, less VRAM for experts)\n"
"  --vram-gb X            VRAM for experts (all that is free, less --vram-keep-gb 0.7)\n"
"  --ram-gb X             RAM for experts (all that is free, less --ram-keep-gb 8)\n"
"  --threads N            CPU threads (physical cores)\n"
"  --io-threads N         threads that read from the SSD (24)\n"
"  --usage FILE           where the statistics of the experts are kept (~/.cache/kira/...)\n"
"  --device N             graphics card (0); the cards of AMD count first, then those of NVIDIA\n"
"  --mmproj FILE          the vision encoder, for questions about pictures (mmproj*.gguf beside the model or one\n"
"                         directory above is found by itself; --no-mmproj leaves it out)\n"
"  --no-guess             compute one token at a time, even where the text repeats itself\n"
"  --no-swap, --no-stream keep experts where they are / do not send RAM experts to the GPU\n"
"  --host A, --port N     address of the server (127.0.0.1, 8081)\n"
"  --api-key KEY          required from clients\n"
"  --cors ORIGIN          allow calls from web pages of this origin\n"
"  --name NAME            model name in the API\n"
"  --no-think             answer without reasoning unless a request asks for it\n"
"  --effort N             reasoning effort 1..100 or low, high, max (75)\n"
"  --temp X --top-p X --top-k N --min-p X --seed N     sampling defaults (1, 1, off, off, random)\n"
"  -p TEXT, -f FILE       text for run and bench\n"
"  --image FILE           picture for run (JPEG, PNG, GIF, BMP); may be given several times\n"
"  -n N                   tokens to generate (run: until the end, bench: 128)\n"
"  --emulate              run the GPU kernels on the CPU (very slow, for tests)\n";

// the models in a directory: files of one part or first parts; without any, those in the directories below (models/NAME/QUANT/*.gguf)
static void models_in(const std::string & path, bool deeper, std::vector<std::string> & found, std::string & why) {
    DIR * d = opendir(path.c_str());
    if (!d) { why += "\n  cannot read " + path; return; }
    std::vector<std::string> first, single, dirs;
    std::string later;
    struct stat st;
    while (dirent * e = readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() < 6 || n.compare(n.size() - 5, 5, ".gguf")) {
            if (deeper && n[0] != '.' && stat((path + "/" + n).c_str(), &st) == 0 && S_ISDIR(st.st_mode)) dirs.push_back(n);
            continue;
        }
        if (n.compare(0, 6, "mmproj") == 0) continue;          // the vision part, not a model of its own
        if (n.find("-00001-of-") != std::string::npos) first.push_back(n);
        else if (n.find("-of-") == std::string::npos) single.push_back(n);
        else later = n;
    }
    closedir(d);
    const std::vector<std::string> & v = first.empty() ? single : first;
    for (auto & n : v) found.push_back(path + "/" + n);
    if (!v.empty()) return;
    if (!later.empty()) { why += "\n  the first part of " + path + "/" + later + " is missing (...-00001-of-...)"; return; }
    std::sort(dirs.begin(), dirs.end());
    for (auto & n : dirs) models_in(path + "/" + n, false, found, why);
}
static std::string find_model(const std::string & path) {
    struct stat st;
    KIRA_CHECK(stat(path.c_str(), &st) == 0, "there is no %s", path.c_str());
    if (!S_ISDIR(st.st_mode)) return path;
    std::vector<std::string> v;
    std::string why;
    models_in(path, true, v, why);
    KIRA_CHECK(!v.empty(), "no model in %s%s", path.c_str(), why.empty() ? ": it holds no .gguf file" : why.c_str());
    if (v.size() > 1) {
        std::sort(v.begin(), v.end());
        std::string l;
        for (auto & n : v) l += "\n  " + n;
        KIRA_FAIL("several models in %s, please name one:%s", path.c_str(), l.c_str());
    }
    return v[0];
}
// A vision file beside the model or one directory above, F16 first; empty if there is none that fits
static std::string find_vision(const std::string & model) {
    const size_t s = model.rfind('/');
    std::string dir = s == std::string::npos ? "." : model.substr(0, s);
    for (int up = 0; up < 2; up++, dir += "/..") {
        std::vector<std::string> v;
        if (DIR * d = opendir(dir.c_str())) {
            while (dirent * e = readdir(d)) {
                const std::string n = e->d_name;
                if (n.size() > 11 && n.compare(0, 6, "mmproj") == 0 && n.compare(n.size() - 5, 5, ".gguf") == 0) v.push_back(n);
            }
            closedir(d);
        }
        std::sort(v.begin(), v.end(), [](const std::string & a, const std::string & b) {
            const bool x = a.find("-F16") != std::string::npos, y = b.find("-F16") != std::string::npos;
            return x != y ? x : a < b;
        });
        for (auto & n : v) {
            try { (void) Vision::read_rules(Gguf(dir + "/" + n)); return dir + "/" + n; }
            catch (const std::exception & e) { KIRA_LOG("%s is not used: %s", n.c_str(), e.what()); }
        }
    }
    return "";
}
static std::string model_name(const std::string & file) {
    std::string n = file.substr(file.rfind('/') == std::string::npos ? 0 : file.rfind('/') + 1);
    if (n.size() > 5) n.resize(n.size() - 5);
    const size_t p = n.rfind("-00001-of-");
    return p == std::string::npos ? n : n.substr(0, p);
}
static std::string usage_file(const std::string & name) {
    const char * x = getenv("XDG_CACHE_HOME"), * h = getenv("HOME");
    std::string d = x && *x ? x : h && *h ? std::string(h) + "/.cache" : "/tmp";
    (void) mkdir(d.c_str(), 0755);
    d += "/kira";
    (void) mkdir(d.c_str(), 0755);
    return d + "/" + name + ".usage";
}
static std::string read_file(const std::string & p) {
    FILE * f = p == "-" ? stdin : fopen(p.c_str(), "rb");
    KIRA_CHECK(f, "cannot open %s", p.c_str());
    std::string s;
    char b[65536];
    for (size_t r; (r = fread(b, 1, sizeof b, f));) s.append(b, r);
    if (f != stdin) fclose(f);
    return s;
}

struct Answer { int made = 0; double t_prompt = 0, t_gen = 0; int prompt = 0, kept = 0; u64 passes = 0, right = 0, wrong = 0; std::string reasoning, content; };
static bool g_guess = true;
static Answer answer(Engine & e, const Tokenizer & t, const std::vector<int> & prompt, bool thinking, const SampleOptions & so, int most, bool show) {
    Answer r;
    const double t0 = now_s();
    r.kept = e.reuse(prompt);
    r.prompt = (int) prompt.size();
    if (show) e.on_progress = [&](int done, int all) { fprintf(stderr, "\r[prompt %d/%d]", done, all); return !g_signal.load(); };
    const float * z = e.eval(prompt.data() + r.kept, r.prompt - r.kept);
    e.on_progress = nullptr;
    if (show) fprintf(stderr, "\r                          \r");
    if (!z) return r;
    e.checkpoint(1);
    const double t1 = now_s();
    r.t_prompt = t1 - t0;
    Writer w(e, so, prompt, z, g_guess);
    ChatParser ps(thinking, false);
    const int think_end = t.find("</think>");
    const std::vector<int> & made = w.made;
    std::vector<ToolCall> none;
    bool grey = false, ended = false;
    auto put = [&](const std::string & why, const std::string & said) {
        r.reasoning += why;
        r.content += said;
        if (!show) return;
        if (!why.empty()) { if (!grey) { fputs("\033[2m", stdout); grey = true; } fputs(why.c_str(), stdout); }
        if (!said.empty()) { if (grey) { fputs("\033[0m\n\n", stdout); grey = false; } fputs(said.c_str(), stdout); }
        fflush(stdout);
    };
    while ((int) made.size() < most && !g_signal.load()) {
        const int id = w.pick();
        if (id == t.eos) { ended = true; break; }
        std::string why, said;
        if (id == think_end && ps.thinking()) { ps.end_think(); (void) ps.feed("", why, said, none); }
        else if (!t.control(id)) (void) ps.feed(t.bytes(id), why, said, none);
        put(why, said);
        if ((int) made.size() >= most || e.n_past() >= e.ctx()) break;
        w.go_on();
    }
    w.finish();
    std::string why, said;
    ps.finish(why, said, none);
    put(why, said);
    if (show) { if (grey) fputs("\033[0m", stdout); fputc('\n', stdout); fflush(stdout); }
    r.made = (int) made.size() - ended;
    r.passes = w.passes; r.right = w.right; r.wrong = w.wrong;
    r.t_gen = now_s() - t1;
    return r;
}

static PictureTokens from_files(const std::shared_ptr<Pictures> & all, std::vector<PicturePtr> & held) {      // null without a vision file
    if (!all) return {};
    return [all, &held](const Json & block) {
        const PicturePtr p = all->add(picture_file(block, true));
        held.push_back(p);
        std::vector<int> v;
        for (int i = 0; i < p->tokens(); i++) v.push_back(p->id(i));
        return v;
    };
}
static Json question(const std::string & text, const std::vector<std::string> & files) {       // the pictures come first
    Json m = Json::object(), l = Json::array();
    m.set("role", "user");
    if (files.empty()) { m.set("content", text); return m; }
    for (auto & f : files) { Json b = Json::object(); b.set("type", "image_url").set("image_url", f); l.add(b); }
    Json b = Json::object();
    b.set("type", "text").set("text", text);
    l.add(b);
    m.set("content", l);
    return m;
}

static int chat(Engine & e, const Tokenizer & t, ChatOptions co, const SampleOptions & so, const std::shared_ptr<Pictures> & pictures) {
    Json ms = Json::array();
    std::vector<std::string> files;               // pictures for the next question
    printf("/clear starts over, /think and /nothink switch the reasoning, /effort N sets its depth, %s/quit ends.\n", pictures ? "/image FILE shows a picture, " : "");
    for (std::string line; !g_signal.load();) {
        printf("\n> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        while (!line.empty() && line.back() == '\\') { line.back() = '\n'; std::string more; printf("  "); fflush(stdout); if (!std::getline(std::cin, more)) break; line += more; }
        if (line.find_first_not_of(" \t\n") == std::string::npos) continue;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/clear") { ms = Json::array(); files.clear(); continue; }
        if (line == "/think" || line == "/nothink") { co.think = line == "/think"; continue; }
        if (line.compare(0, 7, "/image ") == 0) {
            std::string f = line.substr(7);
            while (!f.empty() && f.back() == ' ') f.pop_back();
            if (!pictures) { printf("(this needs the vision file, see --mmproj)\n"); continue; }
            try {
                Json b = Json::object();
                b.set("type", "image_url").set("image_url", f);
                const PicturePtr p = pictures->add(picture_file(b, true));
                files.push_back(f);
                printf("(%d tokens; now the question)\n", p->tokens());
            } catch (const std::exception & x) { printf("(%s)\n", x.what()); }
            continue;
        }
        if (line.compare(0, 8, "/effort ") == 0) {
            const int f = effort_of(line.substr(8));
            if (f) { co.effort = f; co.think = true; } else printf("(1..100, low, high or max)\n");
            continue;
        }
        ms.add(question(line, files));
        files.clear();
        std::vector<PicturePtr> held;
        std::vector<int> p;
        try { p = chat_prompt(t, ms, nullptr, co, from_files(pictures, held)); }
        catch (const std::exception & x) { ms.a.pop_back(); printf("(%s)\n", x.what()); continue; }
        if ((int) p.size() >= e.ctx()) {
            ms.a.pop_back();
            printf("(this would be %zu tokens, the context has %d: /clear starts over, --ctx makes it larger)\n", p.size(), e.ctx());
            continue;
        }
        const Answer a = answer(e, t, p, co.think, so, 1 << 30, true);
        if (g_term.load()) break;
        g_signal = 0;                             // Ctrl-C ends the answer, not the conversation
        if (a.content.empty()) { ms.a.pop_back(); printf("(no answer, the question is forgotten)\n"); continue; }
        Json r = Json::object();
        r.set("role", "assistant").set("content", a.content);
        ms.add(r);
        printf("\033[2m[%d prompt tokens, %d reused, %.0f/s; %d generated, %.1f/s]\033[0m\n", a.prompt, a.kept, (a.prompt - a.kept) / vmax(1e-9, a.t_prompt), a.made, a.made / vmax(1e-9, a.t_gen));
    }
    return 0;
}

static const char * BENCH_TEXT =
"Der Fuchs lebt am Rand des Waldes, wo die Wiesen beginnen. In der Daemmerung laeuft er seine Runden, immer dieselben Wege, und prueft, was sich seit gestern veraendert hat. "
"A good inference engine does much the same: it keeps what it needs often close at hand, fetches the rest in time, and never walks the same path twice without a reason.\n\n"
"Zinc oxide reduces nitrogen oxides only weakly on its own, yet as a support it changes the dispersion of copper. The turnover frequency follows an Arrhenius law with an apparent activation energy near 80 kJ/mol; "
"above 600 K the exothermic equilibrium limits the conversion. Table 3 lists the BET surface, the pore volume and the crystallite size from the Scherrer equation for all samples.\n\n"
"```python\ndef moving_average(values, width):\n    total, out = 0.0, []\n    for i, v in enumerate(values):\n        total += v\n        if i >= width:\n            total -= values[i - width]\n        if i >= width - 1:\n            out.append(total / width)\n    return out\n```\n\n"
"Frage: Welche Werte sollte man protokollieren, wenn ein Versuch ueber mehrere Tage laeuft? Antwort: Zeitpunkt, Temperatur, Druck, Durchfluss und jede Abweichung vom Plan, und zwar sofort und nicht am Abend aus dem Gedaechtnis. "
"Wer spaeter die Daten auswertet, dankt es einem. Die Unsicherheit einer Messung gehoert neben den Messwert, nicht in eine Fussnote.\n\n"
"Im Jahr 1931 beschrieb ein Ingenieur aus Ulm eine Maschine, die Texte ordnen sollte, indem sie Lochkarten nach Woertern sortierte. Sie wurde nie gebaut. Der Entwurf umfasst elf Blaetter, sauber mit Tusche gezeichnet.\n\n";

static int bench(Engine & e, const Tokenizer & t, const std::string & text, int gen) {
    std::string s = text;
    std::vector<int> tok;
    for (int i = 1; (int) tok.size() < vmin(e.ctx() - gen - 8, 16384) && i < 400; i++) {
        t.encode(text.empty() ? strf("Abschnitt %d.\n", i) + BENCH_TEXT : text, false, tok);
        if (!text.empty()) break;
    }
    printf("%-34s %10s %12s\n", "", "tokens", "tokens/s");
    SampleOptions so;
    so.temp = 0.7f;
    so.seed = 1;
    for (int n : {128, 512, 2048, 8192, 16384}) {
        if (n > (int) tok.size() || g_signal.load()) break;
        e.clear();
        std::vector<int> p(1, vmax(0, t.bos));
        p.insert(p.end(), tok.begin(), tok.begin() + n - 1);
        const double t0 = now_s();
        const float * z = e.eval(p.data(), n);
        if (!z) break;
        const double t1 = now_s();
        printf("%-34s %10d %12.1f\n", "prompt", n, n / (t1 - t0));
        fflush(stdout);
        if (n != 512 && n != 8192) continue;
        Sampler sm(so, e.hp().n_vocab);
        std::vector<int> made;
        for (int round = 0; round < 2 && !g_signal.load(); round++) {
            const Profile a = e.prof;
            const StoreStats x = e.experts().st;
            const double g0 = now_s();
            int k = 0;
            for (; k < gen && !g_signal.load(); k++) {
                const int id = sm.pick(z, made);
                made.push_back(id);
                z = e.eval(&id, 1);
            }
            const double d = now_s() - g0;
            const Profile & b = e.prof;
            const StoreStats & y = e.experts().st;
            const double all = vmax(1.0, (double) (y.vram + y.ram + y.disk - x.vram - x.ram - x.disk)), f = 1e3 / vmax(1, k);
            printf("%-34s %10d %12.2f   %.1f ms: GPU until routing %.1f, CPU experts %.1f, disk %.1f, other %.1f\n", strf("answer after %d tokens%s", n, round ? ", continued" : "").c_str(), k, k / d, d * f,
                   (b.route_wait - a.route_wait) * f, (y.t_cpu - x.t_cpu) * f, (y.t_disk - x.t_disk) * f, (d - (b.route_wait - a.route_wait) - (y.t_cpu - x.t_cpu) - (y.t_disk - x.t_disk)) * f);
            printf("%-34s experts: VRAM %.1f%%, RAM %.1f%%, disk %.2f%%; %.1f streamed and %.2f swapped per token; %.0f GPU launches per token\n", "",
                   100 * (double) (y.vram - x.vram) / all, 100 * (double) (y.ram - x.ram) / all, 100 * (double) (y.disk - x.disk) / all,
                   (double) (y.streamed - x.streamed) / vmax(1, k), (double) (y.swaps - x.swaps) / vmax(1, k), (double) (b.launches - a.launches) / vmax(1, k));
            fflush(stdout);
        }
    }
    return 0;
}

static int info(const std::string & file) {
    Gguf g(file);
    printf("%s, %zu tensors in %zu files\n", g.arch.c_str(), g.tensors.size(), g.files.size());
    std::map<std::string, std::pair<double, double>> by;     // type -> bytes, count
    double exp = 0, eng = 0, rest = 0;
    for (auto & x : g.tensors) {
        by[type_name(x.type)].first += (double) x.bytes;
        by[type_name(x.type)].second++;
        (x.name.find("_exps") != std::string::npos ? exp : x.name == "per_layer_token_embd.weight" ? eng : rest) += (double) x.bytes;
    }
    printf("experts %.1f GB, engram table %.1f GB (stays on the disk), everything else %.2f GB\n", exp / 1e9, eng / 1e9, rest / 1e9);
    for (auto & p : by) printf("  %-9s %8.2f GB in %.0f tensors\n", p.first.c_str(), p.second.first / 1e9, p.second.second);
    for (auto & k : g.kv) if (k.first.compare(0, 9, "tokenizer") && k.second.size() <= 8) {
        printf("  %s =", k.first.c_str());
        for (size_t i = 0; i < k.second.size(); i++) if (!k.second.str.empty()) printf(" %s", k.second.str[i].substr(0, 100).c_str()); else printf(" %.10g", k.second.f(i));
        printf("\n");
    }
    return 0;
}

#if defined(__x86_64__)
// Built for a newer CPU, the program would only die with "illegal instruction", perhaps before main() in the initialiser of a
// static variable.  So this runs before those, uses the oldest instructions and calls nothing but the C library.
#include <cpuid.h>
#define TEXT(x) #x
#define NEED(macro, name, has) if (*TEXT(macro) == '1' && !(has)) { fputs(n++ ? ", " : "kira was built for a CPU with ", stderr); fputs(name, stderr); }
#define NEED_(macro, name) NEED(macro, name, __builtin_cpu_supports(name))
__attribute__((constructor(101), target("arch=x86-64"))) static void check_cpu() {
    unsigned a, b, c, d, n = 0, gfni = 0, vnni = 0;            // the last two: not every compiler knows their names
    __builtin_cpu_init();
    __cpuid(0, a, b, c, d);
    if (a >= 7) {
        __cpuid_count(7, 0, a, b, c, d);
        gfni = c & 1 << 8;
        if (a) { __cpuid_count(7, 1, a, b, c, d); vnni = a & 1 << 4; }
    }
    __cpuid(1, a, b, c, d);
    NEED_(__SSE3__, "sse3") NEED_(__SSSE3__, "ssse3") NEED_(__SSE4_1__, "sse4.1") NEED_(__SSE4_2__, "sse4.2") NEED_(__POPCNT__, "popcnt")
    NEED_(__AVX__, "avx") NEED(__F16C__, "f16c", c & bit_F16C) NEED_(__AVX2__, "avx2") NEED_(__FMA__, "fma") NEED_(__BMI__, "bmi") NEED_(__BMI2__, "bmi2")
    NEED_(__AVX512F__, "avx512f") NEED_(__AVX512CD__, "avx512cd") NEED_(__AVX512BW__, "avx512bw") NEED_(__AVX512DQ__, "avx512dq") NEED_(__AVX512VL__, "avx512vl")
    NEED_(__AVX512VNNI__, "avx512vnni") NEED_(__AVX512VBMI__, "avx512vbmi") NEED_(__AVX512VBMI2__, "avx512vbmi2") NEED_(__AVX512BITALG__, "avx512bitalg")
    NEED_(__AVX512VPOPCNTDQ__, "avx512vpopcntdq") NEED(__GFNI__, "gfni", gfni) NEED(__AVXVNNI__, "avx_vnni", vnni)
    if (n) { fputs(", which this one does not have. \"make\" on this machine builds a program that fits.\n", stderr); _exit(1); }
}
#endif

int main(int argc, char ** argv) {
    try {
        EngineOptions eo;
        eo.ctx = 65536;
        eo.ubatch = 4096;
        ServerOptions so;
        std::string cmd, model, text, usage;
        std::vector<std::string> images;
        bool see = true;
        int gen = -1;
        bool have_text = false;
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string { KIRA_CHECK(i + 1 < argc, "%s needs a value", a.c_str()); return argv[++i]; };
            auto num = [&] { const std::string v = val(); char * e; const double x = strtod(v.c_str(), &e); KIRA_CHECK(!v.empty() && !*e, "%s needs a number, not '%s'", a.c_str(), v.c_str()); return x; };
            if (a == "-h" || a == "--help" || (i == 1 && a == "help")) { fputs(USAGE, stdout); return 0; }
            else if (a == "--ctx" || a == "-c") eo.ctx = (int) num();
            else if (a == "--ubatch") eo.ubatch = (int) num();
            else if (a == "--vram-gb") eo.store.vram_gb = num();
            else if (a == "--ram-gb") eo.store.ram_gb = num();
            else if (a == "--vram-keep-gb") eo.store.vram_keep_gb = num();
            else if (a == "--ram-keep-gb") eo.store.ram_keep_gb = num();
            else if (a == "--threads" || a == "-t") eo.threads = (int) num();
            else if (a == "--io-threads") eo.io_threads = (int) num();
            else if (a == "--usage") usage = val();
            else if (a == "--device") eo.device = (int) num();
            else if (a == "--mmproj") { eo.vision = val(); see = true; }
            else if (a == "--no-mmproj") see = false;
            else if (a == "--image") images.push_back(val());
            else if (a == "--no-guess") so.guess = g_guess = false;
            else if (a == "--no-swap") eo.store.swap = false;
            else if (a == "--no-stream") eo.store.stream = false;
            else if (a == "--host") so.host = val();
            else if (a == "--port") so.port = (int) num();
            else if (a == "--api-key") so.api_key = val();
            else if (a == "--cors") so.cors = val();
            else if (a == "--name") so.name = val();
            else if (a == "--no-think") so.chat.think = false;
            else if (a == "--effort") { const std::string v = val(); so.chat.effort = effort_of(v); KIRA_CHECK(so.chat.effort, "--effort takes 1..100, low, high or max"); }
            else if (a == "--temp") so.sample.temp = (float) num();
            else if (a == "--top-p") so.sample.top_p = (float) num();
            else if (a == "--top-k") so.sample.top_k = (int) num();
            else if (a == "--min-p") so.sample.min_p = (float) num();
            else if (a == "--seed") so.sample.seed = (u64) num();
            else if (a == "-p") { text = val(); have_text = true; }
            else if (a == "-f") { text = read_file(val()); have_text = true; }
            else if (a == "-n") gen = (int) num();
            else if (a == "--emulate") eo.emulate = true;
            else if (a[0] == '-') KIRA_FAIL("unknown option %s (see --help)", a.c_str());
            else if (cmd.empty() && (a == "serve" || a == "chat" || a == "run" || a == "bench" || a == "selftest" || a == "info")) cmd = a;
            else if (model.empty()) model = a;
            else KIRA_FAIL("unexpected argument %s (see --help)", a.c_str());
        }
        if (cmd.empty()) cmd = "serve";
        if (cmd == "selftest") return selftest(eo.device, eo.emulate, model);
        if (model.empty()) { fputs(USAGE, stderr); return 2; }
        model = find_model(model);
        if (cmd == "info") return info(model);
        KIRA_CHECK(cmd != "run" || have_text, "run needs -p TEXT or -f FILE");
        KIRA_CHECK(eo.ctx >= 64 && eo.ubatch >= 1, "--ctx or --ubatch is too small");
        const std::string name = model_name(model);
        if (so.name.empty()) so.name = name;
        eo.model = model;
        eo.store.usage_file = usage.empty() ? usage_file(name) : usage;
        const double t0 = now_s();
        const Gguf meta(model);
        KIRA_CHECK(meta.arch == "deepseek41", "this engine runs DeepSeek V4.1 (deepseek41), but the file holds a model of the kind '%s'", meta.arch.c_str());
        const Tokenizer t(meta);                  // what can go wrong should do so now and not after minutes of loading
        if (!see) eo.vision.clear();
        else if (eo.vision.empty() && cmd != "bench") eo.vision = find_vision(model);
        if (!eo.vision.empty()) so.pictures = eo.pictures = std::make_shared<Pictures>(Vision::read_rules(Gguf(eo.vision)));
        KIRA_CHECK(images.empty() || cmd == "run", "--image belongs to run; in a chat, /image FILE shows a picture");
        KIRA_CHECK(images.empty() || so.pictures, "--image needs the vision file (--mmproj FILE)");
        std::vector<int> prompt;
        std::vector<PicturePtr> held;
        if (cmd == "run") {
            Json ms = Json::array();
            ms.add(question(text, images));
            prompt = chat_prompt(t, ms, nullptr, so.chat, from_files(so.pictures, held));
            KIRA_CHECK((int) prompt.size() < eo.ctx, "the text has %zu tokens, the context %d (raise --ctx)", prompt.size(), eo.ctx);
        }
        const int sock = cmd == "serve" ? reserve_address(so) : -1;
        if (!eo.emulate && !keep_in_place()) KIRA_LOG("Linux may move parts of the model to the swap file, which stops the GPU for seconds each time.\n"
                                                    "  This prevents it: systemd-run --user --scope -p MemorySwapMax=0 kira ...");
        Engine e(eo);
        catch_signals();                          // until here Ctrl-C ends the program at once
        KIRA_LOG("ready after %.0f s, context %d tokens", now_s() - t0, e.ctx());
        if (cmd == "serve") return serve(e, t, so, sock);
        if (cmd == "chat") return chat(e, t, so.chat, so.sample, so.pictures);
        if (cmd == "bench") return bench(e, t, text, gen > 0 ? gen : 128);
        const Answer a = answer(e, t, prompt, so.chat.think, so.sample, gen > 0 ? gen : 1 << 30, true);
        KIRA_LOG("[%d prompt tokens, %.0f/s; %d generated, %.1f/s; %s]", a.prompt, a.prompt / vmax(1e-9, a.t_prompt), a.made, a.made / vmax(1e-9, a.t_gen), e.experts().summary().c_str());
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "kira: %s\n", e.what());
        return 1;
    }
}
