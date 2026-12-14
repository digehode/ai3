# ai3

Small proof-of-concept tool for inspecting Blender EXR renders and staging map-guided image-generation inputs.

## Current state

PoC. It can inspect a Blender multi-layer EXR + a scene manifest, preview passes in a terminal UI, and export a reference grid + prompt for a map-guided image generation workflow. The generation step itself is not automated yet; the current flow is meant to be used with an external image-generation UI (e.g. ComfyUI web UI) manually.

## What it does

- Opens a directory and lets you pick an `.exr` and an optional `.json` manifest.
- Reads EXR channels/passes (including multi-part/layered EXR channels) and shows:
  - validation checks (EXR readable, manifest found/parsed, resolution match, expected passes, region prompt checks)
  - detected passes/channels and basic value stats
  - manifest contents
  - a terminal preview of the selected pass
- Preview rendering:
  - fits the available preview area (resizes with terminal/UI)
  - preserves aspect ratio (with terminal cell-aspect correction)
  - uses area/bilinear resampling for clearer previews
  - renders as colored half-block pixels (Rich/Textual)
  - shows special colorized previews for Cryptomatte ID passes, with a key
  - shows associated manifest prompt(s) for Cryptomatte object/material passes (rank 00 mapping)
- Exports a map-guided staging package (`Export & AI` tab):
  - `beauty.png` (from `ViewLayer.Combined`, tone-mapped for viewing)
  - `depth.png` (normalized depth, non-finite/far mapped to white)
  - `normal.png` (normals remapped from `[-1, 1]` to `[0, 1]`)
  - per-region Cryptomatte mask PNGs (`mask_01_*.png`, etc.) for manifest regions
  - `grid_reference.png` (single row/column reference grid image)
  - `prompt.txt` (map-guided prompt using grid coordinates, not PNG filenames)
  - `stage_summary.json` (paths, notes/warnings, grid/mask mapping metadata)

## Grid/prompt format

`grid_reference.png` is organized as:

- Row 1 (scene passes): `Row 1, Column 1` beauty, `Row 1, Column 2` depth, `Row 1, Column 3` normal
- Row 2 (object masks): manifest object regions in order
- Row 3 (material masks): manifest material regions in order

Unused cells are filled with solid black. `prompt.txt` refers to cells by `Row X, Column Y` coordinates and instructs the model to produce one unified image (not a collage/grid output).

## What's included

- `src/ai3/app.py` - Textual TUI (file picker, inspector tabs, export action)
- `src/ai3/inspect_data.py` - EXR loading, manifest verification, pass preview rendering
- `src/ai3/cryptomatte.py` - Cryptomatte name hashing/ID matching and mask extraction
- `src/ai3/stage_map_guided.py` - PNG map extraction, mask extraction, grid assembly, prompt/summary generation
- `src/ai3/scene_manifest.json` - example manifest
- `src/ai3/render_0001.exr` - example EXR
- `comfy_ui_stack/` - local ComfyUI stack files (separate from the Python TUI)

## Requirements

- Python 3.13+
- `uv`

Dependencies are declared in `pyproject.toml` (`numpy`, `openexr`, `pillow`, `textual`).

## Run

From the repo root:

```bash
uv sync
uv run exr-verify .
```

You can pass a directory to scan for EXRs/manifests:

```bash
uv run exr-verify /path/to/renders
```

## Export

In the `Export & AI` tab, click `Run Map-Guided Stage`.

- Default output directory: `staged_exports/` next to the selected EXR
- Override output directory with `AI3_STAGE_DIR`

Each run creates a timestamped subfolder containing the maps, masks, `grid_reference.png`, `prompt.txt`, and `stage_summary.json`.

## Next steps

- Add an API-driven generation path instead of manually using the ComfyUI web interface (send the grid/prompt to a ComfyUI/API workflow and collect results).
- Make mask-to-region mapping more explicit when multiple Cryptomatte ranks contain IDs (currently rank 00 is the main named mapping; overflow ranks are treated cautiously).
- Add small automated tests for EXR parsing/mask extraction/prompt/grid layout.
- Improve pass naming/metadata coverage for non-Blender naming conventions.
- Add export options (cell size, selected passes/regions, prompt template variants).
