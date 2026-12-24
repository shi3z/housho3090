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

Differences from the Mac version

- `housho-serve` does not stream, so a round appears when it is complete (reasoning, text, tool calls together).
- Thinking counts toward `max_tokens` (8192 here).
- Python standard library only.

## Images

The page attaches images (📎 button, drag and drop, paste), shrinks them to 1568 px, and sends them as OpenAI
`image_url` parts. The model's chat template has the `<|patch|>` slot for them, but **this engine has no vision
encoder yet**, and the GGUF in use contains none (no mmproj file). `housho-serve` therefore answers HTTP 400
("image and video input are not supported") instead of silently dropping the image. Running images needs the
Muse Glimmer vision projector (mmproj) and a ViT implementation in the CUDA engine.
