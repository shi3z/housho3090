// Image input of Muse Glimmer 1.5: host-side preprocessing and the GPU vision encoder.
//
// The encoder is the 50-layer ViT of the official projector file (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf): 14x14
// patches, 2-D RoPE, windowed attention (32x32 patches) with a global layer after every three, 2x2 pixel shuffle and
// an adapter MLP that ends in the width of the language model. One image gives (width/28)*(height/28) embeddings; the
// language model reads them between <|image_start|> and <|image_end|>.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace housho::native {

// A decoded image, resized and cut into patches, ready for the encoder.
struct VisionImage {
    int grid_w = 0, grid_h = 0;          // patches of 14x14 pixels
    int width = 0, height = 0;           // pixels after resizing (grid * 14)
    int src_width = 0, src_height = 0;   // pixels of the file
    std::vector<float> patches;          // [grid_h*grid_w][3*14*14], channel, row, column; scaled to [-1, 1]
    uint64_t hash = 0;                   // of the resized pixels and the size: the same picture gives the same value
    int n_tokens() const { return (grid_w / 2) * (grid_h / 2); }
};

constexpr int kVisionPatch = 14;
constexpr int kVisionMerge = 2;
constexpr int kVisionPatchElems = 3 * kVisionPatch * kVisionPatch;   // 588

// Decodes JPEG, PNG, BMP, GIF (first frame), TGA, PSD, HDR or PNM from memory, resizes it (Lanczos, aspect ratio kept
// up to the grid) so that it gives at most max_tokens embeddings, and cuts it into patches.
// False with a reason in *err when the file cannot be decoded.
bool prepare_vision_image(const uint8_t * bytes, size_t n, int max_tokens, VisionImage * out, std::string * err);

// "data:image/png;base64,...." -> the bytes of the file. False when it is not a base64 data URL.
bool decode_data_url(const std::string & url, std::vector<uint8_t> * bytes);

}  // namespace housho::native
