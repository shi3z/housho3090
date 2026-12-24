# HOUSHO Web UI (RTX 3090, Muse Glimmer 1.5)

Coding-agent chat UI, ported from `macos-muse/webui.py`. The agent loop, the tools (bash, read/write/edit file,
list_dir, grep, finish) and the page are the same; the backend is this repository's `housho-serve`.

```sh
./webui/webui.py                       # reuses housho-serve on :8000, or starts it; UI on http://0.0.0.0:7860
./webui/webui.py --host 127.0.0.1 --port 8080
./webui/webui.py --housho-port 8001    # a server that is already running there
```

`HOUSHO_SERVE` (binary) and `HOUSHO_MODEL` (GGUF) override the default paths. Only one process can hold the model on a
24 GB card, so stop other `housho-serve` instances first, or point `--housho-port` at the running one.

## Over Tailscale

`./webui/webui.py --host tailnet` listens on the machine's Tailscale address only (not the LAN) and asks for a token,
because the agent can run shell commands. The token is made once and kept in `~/.config/housho-webui-token`; open
`http://<tailscale address>:7860/?token=<token>` once per browser, a cookie remembers it. As a service:
`systemctl --user enable --now housho-webui` (unit in `webui/housho-webui.service`; `loginctl enable-linger` keeps it
after logout). The service holds the GPU (18 GB) while it runs.

Differences from the Mac version

- `housho-serve` does not stream, so a round appears when it is complete (reasoning, text, tool calls together).
- Thinking counts toward `max_tokens` (8192 here).
- Python standard library only.

## Images

Muse Glimmer reads pictures. Attach them in the page (📎, drag and drop, paste) or let the agent open a file with the
`view_image` tool; the newest 4 pictures stay in the conversation, older ones are replaced by a note.

This needs the vision projector of the model next to the language model:

```sh
curl -L -o ~/models/muse/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf   # 1.7 GB
```

`housho-serve` loads `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` from the model's directory when it is there (`--mmproj FILE`
to name it, `--mmproj none` to switch it off). Without it, a request with an image gets HTTP 400.

How it works (all in this repository, no llama.cpp): `src/native/vision_image.cpp` decodes and resizes the picture
(Lanczos, the grid of 28-pixel cells of the reference preprocessor, at most `HOUSHO_IMAGE_MAX_TOKENS` = 576 embeddings);
`src/native/cuda/vision.cu` runs the 50-layer ViT of the projector (2-D RoPE, 32x32 windows, pixel shuffle, adapter) on
tensor cores; the embeddings replace the token embeddings of the placeholder positions between `<|image_start|>` and
`<|image_end|>`. Embeddings are cached by picture content (`HOUSHO_IMAGE_CACHE_MIB`, 512). VRAM: +1.7 GB for the weights.
Speed on an RTX 3090: 0.3 s for a 616x476 picture (374 embeddings).

Agreement with the llama.cpp projector (`tests/native_vision_check`, reference from `tests/tools/vision_ref_mtmd.cpp`):
the residual stream matches to cosine 0.99999 after the first layers and 0.9995 on average after the 50th; the output
embeddings have a mean cosine of 0.984 (a few tokens lower; both sides use different int8/float16 roundings in a stack
that carries activations up to 2e5). Tested on a newspaper page (headlines, small print, photo are read correctly) and on
a synthetic picture of four coloured quadrants.
