# museagent Web UI on housho (RTX 3090, Muse Glimmer 1.5)

The agent runtime and the three-pane web UI of `macos-muse` (task list | conversation | live activity), running on this
repository's `housho-serve` instead of muse-inference. Python standard library only (Playwright is optional, for the
`browser` tool).

```sh
./webui/webui.py                  # starts housho-serve if nothing is on :8000; UI on 127.0.0.1 and the Tailscale address, :7860
./webui/agent.py -C ~/work/proj   # the same agent in the terminal
```

- **Access:** the page asks for a token (the agent runs shell commands). It is made once in
  `~/.config/housho-webui-token`; open `http://<address>:7860/?token=<token>` once per browser, a cookie remembers it
  (`--no-token` to switch it off, `--host` to choose addresses). Claude Code's own logs are listed only without
  `--no-claude`; the service runs with it.
- **Service:** `systemctl --user enable --now housho-webui` (unit: `housho-webui.service`; `loginctl enable-linger` keeps
  it after logout). It holds the GPU (about 22 GB: model, vision projector, 4 GiB KV pool).
- **Images:** the agent looks at pictures and video frames with `view_media` (ffmpeg shrinks them; the vision projector of
  the model reads them, see `docs/MUSE.md`). The projector file must be next to the model.
- **Server side:** `housho-serve` streams (`stream: true`: raw tokens for the activity pane, reasoning and content deltas,
  tool calls and usage at the end) and parks the prompt of every request as a prefix snapshot, so a round of the
  conversation only evaluates what is new.
- **Paths:** `HOUSHO_SERVE` (binary), `HOUSHO_MODEL` (GGUF), `HOUSHO_NATIVE_KV_GIB` (KV pool, default 4 here). State is
  kept in `~/.museagent/`.

Differences from the Mac version: the server holds 3 conversations at a time (`agent.SEQS`) and all of them share one KV
pool; the notification tool uses `notify-send`; the `serve` tool (apps behind `tailscale serve`) needs
`sudo tailscale set --operator=$USER` once; no UCE/search experiments.

## Attachments

The composer has 📎 (also drag and drop, and paste): images, PDFs and text files up to 40 MB. They are saved under
`~/.museagent/uploads/` and the agent gets their paths; it reads images with `view_media`, PDFs with `read_pdf` (text first;
a scanned PDF, or `as_image=true`, is shown page by page to the vision model) and text with `read_file`. Needs
`pip install --user pypdfium2 pillow`.

## Self-update

The agent can change its own source (`webui/`) and swap in the new version: it edits the files, runs
`self_update check` (syntax, import, tests, `node --check`), then `self_update apply "<what changed>"` after you approve.
That commits (as `museagent`, to the local repository only), restarts `housho-webui` through a separate transient systemd
unit, and waits for the new version to report that it is up. If it does not within 4 minutes, the previous known-good
commit (git tag `webui-good`) is restored and started again. The result is posted into the conversation that asked, and the
agent continues. `apply` also takes `build: true` to rebuild `housho-serve` first. `self_update rollback` goes back to the
known-good version by hand.

Restarting stops the other running conversations (they are marked interrupted), which is why apply always asks.
