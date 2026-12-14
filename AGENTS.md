# AGENTS.md

Notes for future coding agents working in this repo.

## Project summary

`ai3` is a small Python/`uv` PoC TUI for inspecting Blender multi-layer EXRs and staging "map-guided" image-generation inputs.

Current workflow:
1. Pick an `.exr` and optional scene manifest `.json` in the TUI.
2. Inspect passes/channels/manifests and preview pass data in-terminal.
3. Export staging assets (beauty/depth/normal PNGs, Cryptomatte region masks, `grid_reference.png`, `prompt.txt`, `stage_summary.json`).

The generation step is currently manual (e.g. ComfyUI web UI). No API submission is implemented yet.

## Key files

- `src/ai3/app.py` - Textual app/UI (`FilePickerScreen`, `InspectorScreen`, Export & AI tab)
- `src/ai3/inspect_data.py` - EXR loading, manifest checks, preview rendering
- `src/ai3/cryptomatte.py` - Cryptomatte hashing/mask extraction/stitching helpers
- `src/ai3/stage_map_guided.py` - map export, grid assembly, prompt/summary generation
- `pyproject.toml` - deps + script entrypoint (`exr-verify = ai3.app:main`)

## Run / basic checks

```bash
uv sync
uv run exr-verify .
uv run python -m py_compile src/ai3/app.py src/ai3/inspect_data.py src/ai3/cryptomatte.py src/ai3/stage_map_guided.py
```

## Implementation notes (important)

- EXR channels may be packed arrays (e.g. combined RGBA as `(H, W,
  C)`) or split channels (`.R/.G/.B/...`). Code should handle both.
- Preview rendering is dynamic (fits widget size), uses resampling,
  and uses Rich/Textual half-block output.
- Cryptomatte previews decode IDs (uint32 view of float32 bits) and
  colorize by manifest/hash mapping.
- Mask extraction uses MurmurHash3 32-bit (x86_32) logic and also uses
  EXR Cryptomatte manifest metadata when present.
- `prompt.txt` should reference grid coordinates (`Row X, Column Y`),
  not PNG filenames. The grid image is the visual input. This is part
  of the PoC early stages. Ideallythe input imags/masks will be fed to
  the image enhancement model via API in a way that doesn't require
  them to be one large image, making the steering/guiding of the
  enhancement much more explicit.
- Export runs in a Textual worker thread; UI updates must be
  marshalled via `self.app.call_from_thread(...)`.

## Known limitations / gotchas

- Cryptomatte rank-to-name mapping is not fully resolved for overflow
  ranks; rank 00 is treated as the named mapping, higher ranks may be
  ambiguous.
- There is no automated test suite yet; validation is mostly smoke
  tests against bundled EXR/manifest.
- The repo may contain local/editor artifacts (`__pycache__`, `*~`,
  `.~undo-tree~`, `.mypy_cache`); avoid committing them.
- `comfy_ui_stack/` is adjacent local stack material, not part of the
  Python package logic.

## Suggested next steps

- Add an API-based execution path (submit workflow + inputs, poll
  status, fetch outputs). ComfyUI is being used for now for simple
  local model hosting, but it is not a requirement to use this.
  Better model hosting frameworks are to be considered. IDeally the
  tool becomes agnostic to the service and just needs a URL and API
  key in future.
- Add tests for: EXR channel shape handling, cryptomatte ID matching,
  grid layout, prompt coordinate mapping.
- Make export configurable (cell size, selected regions/passes, prompt
  template).
- Improve Cryptomatte rank/name attribution if a reliable per-rank
  mapping strategy is added.
