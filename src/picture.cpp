// SPDX-License-Identifier: Apache-2.0
#include "picture.h"
#include <algorithm>
#include <cmath>

extern "C" {                                      // third_party/wuffs
int stbi_info_from_memory(const unsigned char * d, int n, int * x, int * y, int * comp);
unsigned char * stbi_load_from_memory(const unsigned char * d, int n, int * x, int * y, int * comp, int want);
void stbi_image_free(void * p);
}

// ---------------------------------------------------------------------------------------------------- files
static int upright(const std::string & f) {       // the orientation 1..8 that a camera has noted in a JPEG
    const u8 * d = (const u8 *) f.data();
    const size_t n = f.size();
    if (n < 4 || d[0] != 0xff || d[1] != 0xd8) return 1;
    for (size_t p = 2; p + 4 <= n && d[p] == 0xff && d[p + 1] != 0xda;) {
        const size_t len = (size_t) d[p + 2] << 8 | d[p + 3], e = p + 2 + len;
        if (len < 2 || e > n) return 1;
        if (d[p + 1] == 0xe1 && len >= 16 && !memcmp(d + p + 4, "Exif\0\0", 6)) {
            const u8 * t = d + p + 10;
            const size_t m = e - (p + 10);
            const bool le = t[0] == 'I';
            auto num = [&](size_t o, int b) { u32 v = 0; for (int i = 0; i < b; i++) v |= (u32) t[o + (size_t) i] << 8 * (le ? i : b - 1 - i); return v; };
            const size_t at = num(4, 4);
            if (at > m || m - at < 2) return 1;
            for (size_t i = 0, k = num(at, 2); i < k && at + 2 + 12 * (i + 1) <= m; i++)
                if (num(at + 2 + 12 * i, 2) == 0x0112) { const u32 v = num(at + 2 + 12 * i + 8, 2); return v >= 1 && v <= 8 ? (int) v : 1; }
            return 1;
        }
        p = e;
    }
    return 1;
}
std::vector<u8> decode_picture(const std::string & f, int & w, int & h) {
    int c = 0;
    w = h = 0;
    KIRA_CHECK(f.size() < ((size_t) 1 << 31) && stbi_info_from_memory((const u8 *) f.data(), (int) f.size(), &w, &h, &c) && w > 0 && h > 0,
             "this is no picture that can be read (JPEG, PNG, GIF and BMP can)");
    KIRA_CHECK((i64) w * h <= 64000000, "a picture of %d x %d pixels is too large (64 million at most)", w, h);
    struct Free { u8 * p; ~Free() { stbi_image_free(p); } } q{stbi_load_from_memory((const u8 *) f.data(), (int) f.size(), &w, &h, &c, 4)};
    KIRA_CHECK(q.p, "the picture is damaged");
    const int o = upright(f), sw = w, sh = h;
    if (o > 4) std::swap(w, h);
    std::vector<u8> r((size_t) w * (size_t) h * 3);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        int a = o > 4 ? y : x, b = o > 4 ? x : y;                       // where it lies in the file
        if (o == 2 || o == 3 || o == 7 || o == 8) a = sw - 1 - a;
        if (o == 3 || o == 4 || o == 6 || o == 7) b = sh - 1 - b;
        memcpy(&r[((size_t) y * (size_t) w + (size_t) x) * 3], q.p + ((size_t) b * (size_t) sw + (size_t) a) * 4, 3);      // transparency is ignored
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------- scaling
namespace {
struct Taps { std::vector<int> from, n, k; int most = 0; };              // k: [out][most] with 22 bits behind the point
}
static Taps taps(int in, int out) {
    auto cubic = [](double x) { x = fabs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0.0; };
    const double scale = (double) in / out, f = vmax(1.0, scale), support = 2 * f;
    Taps t;
    t.most = (int) ceil(support) * 2 + 1;
    t.k.resize((size_t) out * (size_t) t.most);
    std::vector<double> w((size_t) t.most);
    for (int i = 0; i < out; i++) {
        const double c = (i + 0.5) * scale;
        const int a = vmax(0, (int) (c - support + 0.5)), n = vmin(in, (int) (c + support + 0.5)) - a;
        double sum = 0;
        for (int x = 0; x < n; x++) sum += w[(size_t) x] = cubic((x + a - c + 0.5) * (1 / f));
        for (int x = 0; x < n; x++) {
            const double v = (sum != 0 ? w[(size_t) x] / sum : w[(size_t) x]) * (1 << 22);
            t.k[(size_t) i * (size_t) t.most + (size_t) x] = (int) (v < 0 ? v - 0.5 : v + 0.5);
        }
        t.from.push_back(a);
        t.n.push_back(n);
    }
    return t;
}
static u8 clip(int v) { v >>= 22; return (u8) (v < 0 ? 0 : v > 255 ? 255 : v); }
std::vector<u8> scale_picture(const std::vector<u8> & rgb, int w, int h, int nw, int nh) {
    std::vector<u8> a = rgb;
    if (nw != w) {
        const Taps t = taps(w, nw);
        a.resize((size_t) nw * (size_t) h * 3);
        for (int y = 0; y < h; y++) for (int x = 0; x < nw; x++) {
            const u8 * s = &rgb[((size_t) y * (size_t) w + (size_t) t.from[(size_t) x]) * 3];
            const int * k = &t.k[(size_t) x * (size_t) t.most];
            int v[3] = {1 << 21, 1 << 21, 1 << 21};
            for (int i = 0; i < t.n[(size_t) x]; i++) for (int c = 0; c < 3; c++) v[c] += s[3 * i + c] * k[i];
            for (int c = 0; c < 3; c++) a[((size_t) y * (size_t) nw + (size_t) x) * 3 + (size_t) c] = clip(v[c]);
        }
    }
    if (nh == h) return a;
    const Taps t = taps(h, nh);
    const size_t row = (size_t) nw * 3;
    std::vector<u8> b(row * (size_t) nh);
    std::vector<int> v(row);
    for (int y = 0; y < nh; y++) {
        std::fill(v.begin(), v.end(), 1 << 21);
        for (int i = 0; i < t.n[(size_t) y]; i++) {
            const u8 * s = &a[(size_t) (t.from[(size_t) y] + i) * row];
            const int k = t.k[(size_t) y * (size_t) t.most + (size_t) i];
            for (size_t x = 0; x < row; x++) v[x] += s[x] * k;
        }
        for (size_t x = 0; x < row; x++) b[(size_t) y * row + x] = clip(v[x]);
    }
    return b;
}
static int near(double x) { return (int) nearbyint(x); }                  // ties to even
std::vector<u8> fit_picture(const std::vector<u8> & rgb, int w, int h, PictureSize to) {
    int nw = to.width, nh = to.height;
    const double is = (double) w / h, want = (double) to.width / to.height;
    if (is > want) nh = vmin(to.height, vmax(1, near((double) h / w * to.width)));
    if (is < want) nw = vmin(to.width, vmax(1, near((double) w / h * to.height)));
    std::vector<u8> a = scale_picture(rgb, w, h, nw, nh);
    if (nw == to.width && nh == to.height) return a;
    std::vector<u8> r((size_t) to.width * (size_t) to.height * 3, 127);
    const int ox = near((to.width - nw) * 0.5), oy = near((to.height - nh) * 0.5);
    for (int y = 0; y < nh; y++) memcpy(&r[((size_t) (y + oy) * (size_t) to.width + (size_t) ox) * 3], &a[(size_t) y * (size_t) nw * 3], (size_t) nw * 3);
    return r;
}
PictureSize picture_size(int width, int height, const PictureRules & r) {
    const int p = r.patch, cell = p * r.merge, most = r.max_tokens;
    double w = width, h = height;
    if (w * h < (double) r.min_pixels) {
        const double f = sqrt((double) r.min_pixels / (w * h));
        w = vmax(1.0, floor(w * f));
        h = vmax(1.0, floor(h * f));
    }
    auto cells = [&](double x) { return ceil(ceil(x / p) / r.merge); };
    if (cells(h) * (cells(w) + 1) + 2 <= most) return {(int) ceil(w / p) * p, (int) ceil(h / p) * p};
    // the largest size with these proportions that has no more tokens than allowed
    const double f = h / w, mw = sqrt((most - 2) / f + 0.25) - 0.5, mh = mw * f;
    if (mw < 1) return {cell, (most - 2) / 2 * cell};
    if (mh < 1) return {(most - 3) * cell, cell};
    const double b = vmin(floor(mw) * cell / w, floor(mh) * cell / h);
    return {vmax(1, (int) floor(w * b / p)) * p, vmax(1, (int) floor(h * b / p)) * p};
}

// ---------------------------------------------------------------------------------------------------- the pictures of all prompts
static std::string key_of(const void * data, size_t n) {
    const u8 * d = (const u8 *) data;
    u64 a = 0x9e3779b97f4a7c15ull ^ n, b = 0xc2b2ae3d27d4eb4full + n;
    for (size_t i = 0; i < n; i += 8) {
        u64 v = 0;
        memcpy(&v, d + i, vmin<size_t>(8, n - i));
        a = (a ^ v) * 0xff51afd7ed558ccdull; a ^= a >> 32;
        b = (b + v) * 0x9fb21c651e98df25ull; b ^= b >> 29;
    }
    return std::string((const char *) &a, 8) + std::string((const char *) &b, 8);
}
PicturePtr Pictures::find(int serial) {
    std::lock_guard<std::mutex> l(m);
    const auto i = all.find(serial);
    return i == all.end() ? nullptr : i->second.lock();
}
PicturePtr Pictures::known(const std::string & key) {
    int s;
    { std::lock_guard<std::mutex> l(m); const auto i = serials.find(key); if (i == serials.end()) return nullptr; s = i->second; }
    return find(s);
}
PicturePtr Pictures::keep(const std::string & key, const std::vector<u8> & rgb, int width, int height) {
    const PictureSize z = picture_size(width, height, rules);
    PicturePtr p(new Picture);
    p->pw = z.width / rules.patch; p->ph = z.height / rules.patch;
    p->w = (p->pw + rules.merge - 1) / rules.merge; p->h = (p->ph + rules.merge - 1) / rules.merge;
    KIRA_ASSERT(p->tokens() <= Picture::MOST);
    p->rgb = fit_picture(rgb, width, height, z);
    std::lock_guard<std::mutex> l(m);
    const auto i = serials.emplace(key, (int) serials.size()).first;
    p->serial = i->second;
    KIRA_CHECK(p->serial < (1 << 21) - 2, "too many pictures, please start the program anew");
    all[p->serial] = p;
    recent.push_back(p);
    if (recent.size() > 16) recent.pop_front();
    return p;
}
PicturePtr Pictures::add(const std::string & file) {
    const std::string key = key_of(file.data(), file.size());
    std::lock_guard<std::mutex> l(one);
    if (PicturePtr p = known(key)) return p;
    int w, h;
    const std::vector<u8> rgb = decode_picture(file, w, h);
    return keep(key, rgb, w, h);
}
PicturePtr Pictures::add(int w, int h, std::vector<u8> rgb) {
    KIRA_CHECK(w > 0 && h > 0 && rgb.size() == (size_t) w * (size_t) h * 3, "the picture does not have the size it claims");
    const std::string key = key_of(rgb.data(), rgb.size()) + strf("%dx%d", w, h);
    std::lock_guard<std::mutex> l(one);
    if (PicturePtr p = known(key)) return p;
    return keep(key, rgb, w, h);
}

// ---------------------------------------------------------------------------------------------------- content blocks
static std::string from_base64(const std::string & s, size_t at) {
    std::string r;
    r.reserve((s.size() - at) / 4 * 3);
    u32 v = 0;
    int bits = 0;
    for (size_t i = at; i < s.size() && s[i] != '='; i++) {
        const char c = s[i];
        const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' || c == '-' ? 62 : c == '/' || c == '_' ? 63 : -1;
        if (d < 0) { KIRA_CHECK(c == '\n' || c == '\r' || c == ' ' || c == '\t', "the picture is not valid base64"); continue; }
        v = v << 6 | (u32) d;
        if ((bits += 6) >= 8) r += (char) (u8) (v >> (bits -= 8));
    }
    return r;
}
bool is_picture(const Json & b) {
    const std::string t = b.str("type");
    return t == "image_url" || t == "input_image" || t == "image";
}
std::string picture_file(const Json & b, bool local) {
    const Json * u = b.get("image_url");
    std::string url = u && u->is(Json::OBJ) ? u->str("url") : u && u->is(Json::STR) ? u->s : b.str("url");
    if (const Json * s = b.get("source")) {
        if (s->get("data")) return from_base64(s->str("data"), 0);
        url = s->str("url");
    }
    if (b.get("data")) return from_base64(b.str("data"), 0);
    if (url.compare(0, 5, "data:") == 0) {
        const size_t c = url.find(',');
        KIRA_CHECK(c != std::string::npos && c >= 7 && url.compare(c - 7, 7, ";base64") == 0, "a picture as data: URL must be base64");
        return from_base64(url, c + 1);
    }
    KIRA_CHECK(!url.empty(), "the picture is missing");
    KIRA_CHECK(local, "pictures must come within the request, as data: URL with base64; addresses are not fetched");
    FILE * f = fopen(url.c_str(), "rb");
    KIRA_CHECK(f, "cannot open %s", url.c_str());
    std::string r;
    char x[65536];
    for (size_t n; (n = fread(x, 1, sizeof x, f)) && r.size() < ((size_t) 1 << 30);) r.append(x, n);
    fclose(f);
    return r;
}
