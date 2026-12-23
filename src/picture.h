// SPDX-License-Identifier: Apache-2.0
// Pictures on their way into a prompt: decoding, scaling as the model expects it, and the token numbers that stand for them.
//
// A picture becomes a grid of patches for the vision encoder and, 3 x 3 patches at a time, a grid of tokens:
//   START (token * w, NEWLINE) * h END
// In the engine's list of tokens these positions carry numbers below zero, which name the picture and the position in it.  The
// same file always gets the same numbers, so a conversation with pictures is recognised and continued like any other.
#pragma once
#include "json.h"
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct PictureRules {                             // from the metadata of the vision file
    int patch = 14, merge = 3, max_tokens = 1024;
    i64 min_pixels = 544 * 544;
};
struct PictureSize { int width = 0, height = 0; };
PictureSize picture_size(int width, int height, const PictureRules & r);       // what the model sees of a picture of this size

struct Picture {
    static constexpr int MOST = 1024;             // tokens
    int serial = 0;
    int pw = 0, ph = 0;                           // patches
    int w = 0, h = 0;                             // tokens
    std::vector<u8> rgb;                          // [ph * patch][pw * patch][3]
    std::vector<float> rows;                      // embeddings [tokens()][D]; written and dropped by the engine's thread
    int tokens() const { return h * (w + 1) + 2; }
    int id(int i) const { return -2 - (serial * MOST + i); }        // -1 stays "no token"
    static int serial_of(int id) { return (-2 - id) / MOST; }
    static int index_of(int id) { return (-2 - id) % MOST; }
};
typedef std::shared_ptr<Picture> PicturePtr;

class Pictures {                                  // may be used by several threads
public:
    explicit Pictures(const PictureRules & r) : rules(r) {}
    PicturePtr add(const std::string & file);     // the bytes of a JPEG, PNG, GIF or BMP
    PicturePtr add(int width, int height, std::vector<u8> rgb);
    PicturePtr find(int serial);                  // null: nobody holds it any more
    const PictureRules rules;
private:
    PicturePtr known(const std::string & key);
    PicturePtr keep(const std::string & key, const std::vector<u8> & rgb, int width, int height);
    std::mutex m, one;                            // one: decoding takes memory, so one picture after the other
    std::unordered_map<std::string, int> serials;
    std::unordered_map<int, std::weak_ptr<Picture>> all;
    std::deque<PicturePtr> recent;                // the next question comes with the same pictures
};

std::vector<u8> decode_picture(const std::string & file, int & width, int & height);            // rgb, upright
std::vector<u8> scale_picture(const std::vector<u8> & rgb, int w, int h, int nw, int nh);        // bicubic, as Pillow does it
std::vector<u8> fit_picture(const std::vector<u8> & rgb, int w, int h, PictureSize to);          // as large as fits, the rest grey

// The file in a content block {"type": "image_url" | "input_image" | "image", ...}, which must hold it as a data: URL or base64
// text.  With `local`, the URL may also be the name of a file.
bool is_picture(const Json & block);
std::string picture_file(const Json & block, bool local);
