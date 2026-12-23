// SPDX-License-Identifier: Apache-2.0
// Pictures: reading, sizes and scaling against values from DeepSeek's inference/image_processor.py with Pillow, prompts with
// pictures, and the engine with a small random model: t_picture small.gguf
#include "../src/chat.h"
#include "../src/engine.h"
#include "../src/tiny.h"
#include <cmath>
#include <unistd.h>

static int bad = 0;
static void check(bool ok, const char * what) { printf("  %-70s %s\n", what, ok ? "ok" : "WRONG"); bad += !ok; }
template <class F> static bool fails(F f) { try { f(); } catch (const std::runtime_error &) { return true; } return false; }

static const int SIZES[][4] = {        // picture, what the model gets
    {1, 1, 546, 546}, {640, 480, 644, 490}, {1920, 1080, 1708, 966}, {1080, 1920, 966, 1708}, {4032, 3024, 1512, 1134},
    {544, 544, 546, 546}, {543, 545, 546, 546}, {10000, 20, 12166, 28}, {30, 9000, 42, 9422}, {1300, 1300, 1302, 1302},
    {1288, 1304, 1274, 1302}, {42, 20000, 42, 20006}, {20000, 42, 20006, 42}, {2112, 2957, 1092, 1526}, {4362, 257, 4368, 266},
    {3834, 2060, 1792, 966}, {444, 1304, 448, 1316}, {947, 3065, 700, 2310}, {3862, 2039, 1750, 924}, {3139, 4474, 1078, 1540},
    {855, 4721, 546, 3010}, {2062, 127, 2198, 140}, {1795, 3363, 924, 1722}, {2309, 1511, 1596, 1050}, {3210, 1327, 2030, 840},
    {609, 1156, 616, 1162}, {3664, 1057, 2464, 714}, {1103, 34, 3108, 98}, {63, 1735, 112, 2856}, {1785, 1378, 1456, 1134},
    {1383, 2389, 966, 1666}, {2589, 1649, 1638, 1036}, {4437, 1697, 2086, 798}, {1508, 1632, 1232, 1344}, {3159, 2467, 1442, 1134},
    {196, 2978, 196, 2982}, {3418, 1379, 2058, 826}, {1213, 2181, 952, 1722}, {553, 2738, 560, 2744}, {2488, 4960, 924, 1834}
};
struct Fit { int w, h, tw, th; u64 sum; };
static const Fit FITS[] = {
    {97, 61, 42, 42, 0x4a0a13d58668d965ull},
    {97, 61, 210, 140, 0x66b638ebf1928009ull},
    {50, 300, 42, 266, 0x77ef244290ffea77ull},
    {300, 50, 126, 126, 0x831ce4beaa3f14b4ull},
    {64, 64, 64, 64, 0xb864812c9568b922ull},
};
static const char * PNG = "iVBORw0KGgoAAAANSUhEUgAAAAUAAAAECAYAAABGM/VAAAAALklEQVR42mNkYGD4b8TAwGDEwMBoBGWzMNgwMDAw8KBgJEEJOEYTVGFgYFBhAAAA3wR5glJvuwAAAABJRU5ErkJggg==";
static const char * JPEG = "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0//wAARCAAQACADASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAX/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFgEBAQEAAAAAAAAAAAAAAAAABwUG/8QAFBEBAAAAAAAAAAAAAAAAAAAAAP/aAAwDAQACEQMRAD8AggJjcpIBMHr/2Q==";       // red | blue, to be turned right

static double off(const std::vector<float> & a, const float * b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); i++) { d += (double) (a[i] - b[i]) * (a[i] - b[i]); s += (double) a[i] * a[i]; }
    return sqrt(d / s);
}

int main(int argc, char ** argv) {
    KIRA_CHECK(argc > 1, "t_picture small.gguf");
    bool ok = true;
    for (auto & s : SIZES) { const PictureSize z = picture_size(s[0], s[1], PictureRules()); ok &= z.width == s[2] && z.height == s[3]; }
    check(ok, "sizes of 40 pictures");
    ok = true;
    for (auto & f : FITS) {
        std::vector<u8> p;
        for (int i = 0; i < f.w * f.h * 3; i++) p.push_back((u8) ((i / 97) % 3 ? (i * 7919 >> 5) & 255 : i & 255));
        u64 h = 1469598103934665603ull;
        for (u8 v : fit_picture(p, f.w, f.h, {f.tw, f.th})) h = (h ^ v) * 1099511628211ull;
        ok &= h == f.sum;
    }
    check(ok, "scaling and borders, bit by bit");
    auto block = [](const std::string & url) { Json u = Json::object(), b = Json::object(); u.set("url", url); b.set("type", "image_url").set("image_url", u); return b; };
    const Json png = block(std::string("data:image/png;base64,") + PNG), jpg = block(std::string("data:image/jpeg;base64,") + JPEG);
    int w, h;
    std::vector<u8> p = decode_picture(picture_file(png, false), w, h);
    ok = w == 5 && h == 4;
    for (int i = 0; ok && i < 20; i++) { const int x = i % 5, y = i / 5; ok = p[(size_t) i * 3] == x * 50 && p[(size_t) i * 3 + 1] == y * 60 && p[(size_t) i * 3 + 2] == x * y * 12; }
    check(ok, "PNG with transparency");
    p = decode_picture(picture_file(jpg, false), w, h);
    check(w == 16 && h == 32 && p[0] > 150 && p[2] < 90 && p[p.size() - 3] < 90 && p[p.size() - 1] > 150, "JPEG that a camera held upright");
    const std::string whole = picture_file(jpg, false);
    for (size_t n = 0; n < whole.size(); n += 7) { try { (void) decode_picture(whole.substr(0, n), w, h); } catch (const std::runtime_error &) {} }
    check(fails([&] { decode_picture("no picture", w, h); }) && fails([&] { decode_picture("", w, h); }), "what is no picture is refused");
    check(fails([&] { picture_file(block("http://localhost/x.png"), false); }) && fails([&] { picture_file(block("/etc/hostname"), false); }) &&
          fails([&] { picture_file(block("data:image/png;base64,??"), false); }), "addresses, files and broken data are refused");

    PictureRules rules;
    rules.min_pixels = 0; rules.max_tokens = 40;
    auto all = std::make_shared<Pictures>(rules);
    std::vector<u8> rgb;
    for (int i = 0; i < 200 * 150 * 3; i++) rgb.push_back((u8) (i * 31 >> 4));
    const PicturePtr a = all->add(200, 150, rgb), a2 = all->add(200, 150, rgb);
    rgb[5]++;
    const PicturePtr b = all->add(200, 150, rgb);
    check(a == a2 && a->serial != b->serial && all->find(b->serial) == b && !all->find(99), "the same picture has the same number, another one has another");

    const Gguf g(argv[1]);
    const Tokenizer t(g);
    ChatOptions co;
    co.think = false;
    Json msg = Json::object(), list = Json::array(), ms = Json::array(), text = Json::object();
    text.set("type", "text").set("text", "one");
    list.add(text).add(png).add(text);
    msg.set("role", "user").set("content", list);
    ms.add(msg);
    const std::vector<int> pr = chat_prompt(t, ms, nullptr, co, [&](const Json &) { return std::vector<int>{-7, -8}; });
    std::vector<int> want = {t.bos, t.find("<\xef\xbd\x9cUser\xef\xbd\x9c>")};
    t.plain("one\n\n", want); want.push_back(-7); want.push_back(-8); t.plain("\n\none", want);
    want.push_back(t.find("<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>")); want.push_back(t.find("</think>"));
    check(pr == want, "prompt with a picture between two texts");
    check(fails([&] { chat_prompt(t, ms, nullptr, co); }), "without a vision file it is refused");

    const std::string vis = std::string(argv[1]) + ".mmproj";
    write_tiny_vision(vis, 3);
    EngineOptions o;
    o.model = argv[1]; o.vision = vis; o.pictures = all; o.ctx = 512; o.ubatch = 128; o.verbose = false; o.emulate = true; o.io_threads = 4; o.exact = 2;
    o.store.vram_gb = 1; o.store.ram_gb = 0;
    Engine e(o);
    unlink(vis.c_str());
    const size_t V = (size_t) e.hp().n_vocab;
    auto talk = [&](const Picture & x) {
        std::vector<int> v;
        for (int i = 0; i < 50; i++) v.push_back(3 + i * 37 % 250);
        for (int i = 0; i < x.tokens(); i++) v.push_back(x.id(i));
        for (int i = 0; i < 40; i++) v.push_back(3 + i * 91 % 250);
        return v;
    };
    const std::vector<int> ta = talk(*a), tb = talk(*b);
    const float * z = e.eval(ta.data(), (int) ta.size());
    const std::vector<float> ra(z, z + V);
    std::vector<int> plain = ta;
    for (int & id : plain) if (id < 0) id = 2;
    e.clear();
    z = e.eval(plain.data(), (int) plain.size());
    check(off(ra, z) > 0.05, "the picture makes a difference");
    e.clear();
    for (size_t i = 0; i < ta.size();) { const int n = vmin((int) (ta.size() - i), i < 45 ? 45 : i < 70 ? 3 : 1); z = e.eval(&ta[i], n); i += (size_t) n; }
    check(off(ra, z) < 1e-2, "the same in small steps that divide the picture");
    e.checkpoint(1);
    const double seen = e.prof.vision;
    check(e.reuse(ta) == (int) ta.size() - 1, "the same prompt is recognised");
    z = e.eval(&ta.back(), 1);
    check(off(ra, z) < 1e-2 && e.prof.vision == seen, "and goes on without a second look at the picture");
    const int kept = e.reuse(tb);
    check(kept <= 50, "another picture is not mistaken for it");
    z = e.eval(&tb[(size_t) kept], (int) tb.size() - kept);
    const std::vector<float> rb(z, z + V);
    e.clear();
    z = e.eval(tb.data(), (int) tb.size());
    check(off(rb, z) < 1e-2 && off(ra, z) > 1e-6, "its result is that of a fresh start");
    std::vector<int> gone = ta;
    for (int & id : gone) if (id < 0) id -= 50 * Picture::MOST;
    e.clear();
    check(fails([&] { e.eval(gone.data(), (int) gone.size()); }), "a picture that nobody holds is an error");
    e.clear();
    z = e.eval(ta.data(), (int) ta.size());
    check(off(ra, z) < 1e-2, "and the engine works on");
    printf(bad ? "%d WRONG\n" : "all well\n", bad);
    return bad != 0;
}
