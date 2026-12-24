// The vision encoder of Muse Glimmer 1.5 on the GPU (see housho/native/vision.h).
#pragma once

#include "housho/native/vision.h"

#include <map>
#include <string>
#include <vector>

namespace housho::native::cuda {

class MuseVision {
  public:
    // Loads the projector file (mmproj-Muse-Glimmer-1.5-30B-INT4.gguf); the weights stay quantized on the GPU (about 1.6 GB).
    explicit MuseVision(const std::string & mmproj_path);
    ~MuseVision();
    MuseVision(const MuseVision &) = delete;
    MuseVision & operator=(const MuseVision &) = delete;

    int n_embd_out() const { return n_out_embd_; }   // width of the language model (6656)

    // Runs the encoder. Returns a device buffer [n_tokens][n_embd_out] of float16 that the caller releases with
    // free_embeddings(); nullptr with a reason in *err on failure. Not thread-safe: one image at a time.
    void * encode(const VisionImage & im, std::string * err);
    static void free_embeddings(void * d);

    // Largest number of patches a call can take.
    static constexpr int kMaxPatches = 16384;

  private:
    struct Impl;
    Impl * p_;
    int n_out_embd_ = 0;
};

}  // namespace housho::native::cuda
