from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from ai3.inspect_data import InspectionReport
from ai3.cryptomatte import extract_region_masks


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _as_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # (H,W,C) or (C,H,W)
        if arr.shape[-1] <= 4 and arr.shape[0] > 4 and arr.shape[1] > 4:
            return arr[..., 0]
        if arr.shape[0] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
            return arr[0]
        if arr.shape[-1] < arr.shape[0] and arr.shape[-1] < arr.shape[1]:
            return arr[..., 0]
        return arr[0]
    while arr.ndim > 2:
        arr = arr[0]
    return np.asarray(arr, dtype=np.float32)


def _as_multichannel(arr: np.ndarray) -> np.ndarray | None:
    """Return array as (H,W,C) when it appears to be packed RGB/RGBA."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4) and arr.shape[0] > 4 and arr.shape[1] > 4:
            return arr
        if arr.shape[0] in (3, 4) and arr.shape[1] > 4 and arr.shape[2] > 4:
            return np.moveaxis(arr, 0, -1)
    return None


def _find_channel(channels: dict[str, np.ndarray], *candidates: str) -> np.ndarray | None:
    for name in candidates:
        if name in channels:
            return np.asarray(channels[name], dtype=np.float32)
    lower_map = {k.lower(): k for k in channels}
    for name in candidates:
        key = lower_map.get(name.lower())
        if key is not None:
            return np.asarray(channels[key], dtype=np.float32)
    return None


def _find_prefixed_channel(channels: dict[str, np.ndarray], pass_name: str, suffix: str) -> np.ndarray | None:
    return _find_channel(channels, f"{pass_name}.{suffix}", f"{pass_name}{suffix}")


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0 + 0.5).astype(np.uint8)


def _pick_pass_name(report: InspectionReport, expected_key: str, *fallbacks: str, contains: str = "") -> str | None:
    manifest = report.manifest or {}
    expected = (manifest.get("passes_expected") or {}).get(expected_key)
    candidates: list[str] = []
    if expected:
        candidates.append(str(expected))
    candidates.extend(fallbacks)

    for name in candidates:
        if name in report.passes or name in report.channels or any(k.startswith(f"{name}.") for k in report.channels):
            return name
    if contains:
        needle = contains.lower()
        for name in report.passes:
            if needle in name.lower():
                return name
        for name in report.channels:
            if needle in name.lower():
                return name.rsplit(".", 1)[0] if "." in name else name
    return None


def _save_beauty(report: InspectionReport, out_dir: Path) -> tuple[str | None, str | None]:
    channels = report.channels
    pass_name = _pick_pass_name(report, "beauty", "ViewLayer.Combined", contains="combined")
    if not pass_name:
        return None, "Beauty: no Combined/beauty pass found."

    # Packed RGBA/RGB channel (common in this project).
    packed = _find_channel(channels, pass_name)
    rgba = _as_multichannel(packed) if packed is not None else None

    if rgba is None:
        r = _find_prefixed_channel(channels, pass_name, "R") or _find_channel(channels, f"{pass_name}.red")
        g = _find_prefixed_channel(channels, pass_name, "G") or _find_channel(channels, f"{pass_name}.green")
        b = _find_prefixed_channel(channels, pass_name, "B") or _find_channel(channels, f"{pass_name}.blue")
        a = _find_prefixed_channel(channels, pass_name, "A") or _find_channel(channels, f"{pass_name}.alpha")
        if r is None or g is None or b is None:
            return None, f"Beauty: missing RGB channels for pass '{pass_name}'."
        parts = [_as_2d(r), _as_2d(g), _as_2d(b)]
        if a is not None:
            parts.append(_as_2d(a))
        rgba = np.stack(parts, axis=-1)
    else:
        # If packed exists but alpha is separate, prefer packed.
        pass

    rgba = np.asarray(rgba, dtype=np.float32)
    finite = rgba[np.isfinite(rgba)]
    if finite.size == 0:
        return None, f"Beauty: pass '{pass_name}' has no finite values."

    rgb = rgba[..., :3]
    alpha = rgba[..., 3] if rgba.shape[-1] >= 4 else None

    # Gentle tone-map for HDR display: cap highlights then gamma.
    finite_rgb = rgb[np.isfinite(rgb)]
    hi = float(np.percentile(finite_rgb, 99.0)) if finite_rgb.size else 1.0
    if not np.isfinite(hi) or hi <= 0:
        hi = float(np.max(finite_rgb)) if finite_rgb.size else 1.0
    scale = 1.0 if hi <= 1.0 else hi
    rgb = np.clip(rgb / scale, 0.0, 1.0)
    rgb = np.power(rgb, 1.0 / 2.2)
    rgb_u8 = _to_uint8(rgb)

    if alpha is not None:
        a_u8 = _to_uint8(np.clip(np.nan_to_num(alpha, nan=0.0), 0.0, 1.0))
        img = Image.fromarray(np.dstack([rgb_u8, a_u8]), mode="RGBA")
    else:
        img = Image.fromarray(rgb_u8, mode="RGB")

    out_path = out_dir / "beauty.png"
    img.save(out_path)
    return out_path.name, f"Beauty: wrote {out_path.name} from '{pass_name}' (tone-map scale={scale:.4g}, gamma=1/2.2)."


def _save_depth(report: InspectionReport, out_dir: Path) -> tuple[str | None, str | None]:
    channels = report.channels
    pass_name = _pick_pass_name(report, "depth", "ViewLayer.Depth", "ViewLayer.Depth.Z", contains="depth")

    arr = None
    source = None
    if pass_name:
        arr = _find_prefixed_channel(channels, pass_name, "Z")
        if arr is None:
            arr = _find_channel(channels, pass_name, f"{pass_name}.Z")
        if arr is None:
            packed = _find_channel(channels, pass_name)
            if packed is not None:
                arr = np.asarray(packed, dtype=np.float32)
        if arr is not None:
            source = pass_name

    if arr is None:
        # direct depth channel search
        for name, value in channels.items():
            lower = name.lower()
            if "depth" in lower and (lower.endswith(".z") or lower.endswith("depth")):
                arr = np.asarray(value, dtype=np.float32)
                source = name
                break

    if arr is None:
        return None, "Depth: no depth pass found."

    d = _as_2d(arr).astype(np.float32)
    finite = np.isfinite(d)
    finite_vals = d[finite]
    if finite_vals.size == 0:
        return None, f"Depth: '{source}' has no finite values."

    # Handle large/infinite background depths cleanly.
    lo = float(np.percentile(finite_vals, 1.0))
    hi = float(np.percentile(finite_vals, 99.0))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.min(finite_vals))
        hi = float(np.max(finite_vals))
    if hi <= lo:
        hi = lo + 1e-6

    norm = np.zeros_like(d, dtype=np.float32)
    norm[finite] = np.clip((d[finite] - lo) / (hi - lo), 0.0, 1.0)
    # Non-finite (e.g. sky/background infinity) -> white/far.
    norm[~finite] = 1.0
    img = Image.fromarray(_to_uint8(norm), mode="L")
    out_path = out_dir / "depth.png"
    img.save(out_path)
    return out_path.name, f"Depth: wrote {out_path.name} from '{source}' (normalized {lo:.4g}..{hi:.4g}, inf->1)."


def _save_normals(report: InspectionReport, out_dir: Path) -> tuple[str | None, str | None]:
    channels = report.channels
    pass_name = _pick_pass_name(report, "normal", "ViewLayer.Normal", contains="normal")
    if not pass_name:
        return None, "Normals: no normal pass found."

    packed = _find_channel(channels, pass_name)
    rgb = _as_multichannel(packed) if packed is not None else None
    if rgb is None:
        x = _find_prefixed_channel(channels, pass_name, "X")
        y = _find_prefixed_channel(channels, pass_name, "Y")
        z = _find_prefixed_channel(channels, pass_name, "Z")
        if x is None or y is None or z is None:
            return None, f"Normals: missing X/Y/Z channels for pass '{pass_name}'."
        rgb = np.stack([_as_2d(x), _as_2d(y), _as_2d(z)], axis=-1)

    rgb = np.asarray(rgb[..., :3], dtype=np.float32)
    rgb = np.clip(rgb * 0.5 + 0.5, 0.0, 1.0)
    rgb = np.where(np.isfinite(rgb), rgb, 0.5).astype(np.float32)
    img = Image.fromarray(_to_uint8(rgb), mode="RGB")
    out_path = out_dir / "normal.png"
    img.save(out_path)
    return out_path.name, f"Normals: wrote {out_path.name} from '{pass_name}' (mapped [-1,1] to [0,1])."


def _default_output_dir(report: InspectionReport) -> Path:
    env = os.environ.get("AI3_STAGE_DIR")
    if env:
        return Path(env).expanduser()
    base = report.exr_path.parent if report.exr_path else Path.cwd()
    return base / "staged_exports"


def _load_grid_cell_image(path: Path | None, size: tuple[int, int]) -> Image.Image:
    w, h = size
    if path is None or not path.exists():
        return Image.new("RGB", (w, h), (0, 0, 0))
    img = Image.open(path).convert("RGB")
    if img.size != (w, h):
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    return img


def build_reference_grid(
    run_dir: Path,
    map_files: dict[str, str | None],
    mask_records: list[dict[str, object]],
    *,
    cell_width: int = 512,
) -> tuple[str, dict[str, object]]:
    """Build a row-organized reference grid image.

    Returns (filename, grid_info).
    """
    object_masks = [r for r in mask_records if r.get("scope") == "object" and r.get("filename")]
    material_masks = [r for r in mask_records if r.get("scope") == "material" and r.get("filename")]

    cols = max(3, len(object_masks), len(material_masks))
    rows = 3

    # Determine cell size from first available source image, preserving aspect ratio.
    source_path: Path | None = None
    for name in ("beauty.png", "depth.png", "normal.png"):
        fname = map_files.get(name)
        if fname:
            candidate = run_dir / str(fname)
            if candidate.exists():
                source_path = candidate
                break
    if source_path is None:
        for rec in mask_records:
            fname = rec.get("filename")
            if fname and (run_dir / str(fname)).exists():
                source_path = run_dir / str(fname)
                break

    if source_path is not None:
        with Image.open(source_path) as src:
            src_w, src_h = src.size
    else:
        src_w, src_h = 16, 9

    aspect = (src_h / src_w) if src_w > 0 else 1.0
    cell_w = max(64, int(cell_width))
    cell_h = max(64, int(round(cell_w * aspect)))
    # Cap very large grids to keep memory reasonable.
    max_dim = 4096
    if cell_w * cols > max_dim:
        cell_w = max(64, max_dim // cols)
        cell_h = max(64, int(round(cell_w * aspect)))
    if cell_h * rows > max_dim:
        cell_h = max(64, max_dim // rows)
        cell_w = max(64, int(round(cell_h / aspect)))

    grid = Image.new("RGB", (cell_w * cols, cell_h * rows), (0, 0, 0))

    def place(path: Path | None, row: int, col: int) -> None:
        img = _load_grid_cell_image(path, (cell_w, cell_h))
        grid.paste(img, ((col - 1) * cell_w, (row - 1) * cell_h))

    # Row 1: scene passes
    place(run_dir / str(map_files["beauty.png"]) if map_files.get("beauty.png") else None, 1, 1)
    place(run_dir / str(map_files["depth.png"]) if map_files.get("depth.png") else None, 1, 2)
    place(run_dir / str(map_files["normal.png"]) if map_files.get("normal.png") else None, 1, 3)

    # Row 2: object masks
    for i, rec in enumerate(object_masks, start=1):
        place(run_dir / str(rec["filename"]), 2, i)

    # Row 3: material masks
    for i, rec in enumerate(material_masks, start=1):
        place(run_dir / str(rec["filename"]), 3, i)

    filename = "grid_reference.png"
    grid.save(run_dir / filename)

    cells: list[dict[str, object]] = []
    cells.append({"row": 1, "col": 1, "kind": "scene_pass", "label": "beauty", "description": "Beauty pass (layout/composition/lighting intent).", "present": bool(map_files.get("beauty.png"))})
    cells.append({"row": 1, "col": 2, "kind": "scene_pass", "label": "depth", "description": "Depth pass (spatial depth/distance).", "present": bool(map_files.get("depth.png"))})
    cells.append({"row": 1, "col": 3, "kind": "scene_pass", "label": "normal", "description": "Normal pass (surface orientation).", "present": bool(map_files.get("normal.png"))})
    for col in range(4, cols + 1):
        cells.append({"row": 1, "col": col, "kind": "empty", "label": "empty", "description": "Empty black cell (unused).", "present": False})

    for col in range(1, cols + 1):
        if col <= len(object_masks):
            rec = object_masks[col - 1]
            cells.append({"row": 2, "col": col, "kind": "object_mask", "label": str(rec.get("name")), "scope": "object", "region_name": rec.get("name"), "description": f"Object mask for region '{rec.get('name')}' (white=target, black=outside).", "present": True})
        else:
            cells.append({"row": 2, "col": col, "kind": "empty", "label": "empty", "description": "Empty black cell (unused).", "present": False})

    for col in range(1, cols + 1):
        if col <= len(material_masks):
            rec = material_masks[col - 1]
            cells.append({"row": 3, "col": col, "kind": "material_mask", "label": str(rec.get("name")), "scope": "material", "region_name": rec.get("name"), "description": f"Material mask for region '{rec.get('name')}' (white=target, black=outside).", "present": True})
        else:
            cells.append({"row": 3, "col": col, "kind": "empty", "label": "empty", "description": "Empty black cell (unused).", "present": False})

    info: dict[str, object] = {
        "filename": filename,
        "rows": rows,
        "cols": cols,
        "cell_width": cell_w,
        "cell_height": cell_h,
        "width": cell_w * cols,
        "height": cell_h * rows,
        "cells": cells,
    }
    return filename, info


def _prompt_text(
    report: InspectionReport,
    map_files: dict[str, str | None],
    mask_records: list[dict[str, object]] | None = None,
    grid_info: dict[str, object] | None = None,
) -> str:
    manifest = report.manifest or {}
    regions = manifest.get("regions") or []
    scene = manifest.get("scene_name") or report.exr_path.stem
    mask_records = mask_records or []
    grid_info = grid_info or {}
    cells = grid_info.get("cells", []) if isinstance(grid_info.get("cells"), list) else []

    def cell_ref(row: int, col: int) -> str:
        return f"Row {row}, Column {col}"

    def find_mask_cell(name: str, scope: str) -> dict[str, object] | None:
        for c in cells:
            if c.get("kind") == f"{scope}_mask" and c.get("region_name") == name:
                return c
        return None

    lines: list[str] = []
    lines.append("TASK")
    lines.append("mode: map_guided_generation")
    lines.append(f"scene: {scene}")
    lines.append(
        "instruction: The attached input is a single reference grid image organized into rows and columns. "
        "It is a reference grid, NOT a multi-panel output template. "
        "Use the grid cells as visual guidance to generate ONE single unified scene image (not a collage, not a grid, not side-by-side panels). "
        "The output must match the framing, camera perspective, and spatial layout of Row 1, Column 1 (beauty)."
    )
    lines.append("")

    lines.append("GRID_LAYOUT")
    lines.append(
        f"reference_grid: {grid_info.get('rows', 3)} rows x {grid_info.get('cols', 3)} columns "
        f"(cell size {grid_info.get('cell_width', '?')}x{grid_info.get('cell_height', '?')} px each)."
    )
    lines.append("row_1_meaning: Scene passes (global maps).")
    lines.append("row_2_meaning: Object masks (white=target region, black=outside).")
    lines.append("row_3_meaning: Material masks (white=target region, black=outside).")
    lines.append("")

    lines.append("ATTACHED_MAPS (grid cell coordinates)")
    # Explicit mapping for every cell
    for c in cells:
        row = int(c.get("row", 0))
        col = int(c.get("col", 0))
        kind = str(c.get("kind", ""))
        present = bool(c.get("present"))
        if kind == "scene_pass":
            label = str(c.get("label"))
            desc = str(c.get("description"))
            status = "" if present else " MISSING SOURCE (cell is solid black)."
            lines.append(f"- {cell_ref(row, col)}: {label} - {desc}{status}")
        elif kind in ("object_mask", "material_mask"):
            scope = str(c.get("scope"))
            name = str(c.get("region_name"))
            status = "" if present else " MISSING (cell is solid black)."
            lines.append(f"- {cell_ref(row, col)}: {scope} mask '{name}' - white=target region, black=outside.{status}")
        elif kind == "empty":
            lines.append(f"- {cell_ref(row, col)}: empty/unused - solid black cell (#000000), ignore.")

    if not cells:
        # Fallback if grid info missing
        lines.append(f"- {cell_ref(1,1)}: beauty - layout/composition/lighting intent.")
        lines.append(f"- {cell_ref(1,2)}: depth - spatial depth/distance.")
        lines.append(f"- {cell_ref(1,3)}: normal - surface orientation.")
    lines.append("")

    lines.append("REGIONS_TO_APPLY")
    if not regions:
        lines.append("- (none found in manifest)")
    else:
        rec_lookup = {(str(r.get("name")), str(r.get("scope"))): r for r in mask_records}
        for i, region in enumerate(regions, start=1):
            name = str(region.get("name", f"region_{i}"))
            scope = str(region.get("scope", "unknown"))
            mode = str(region.get("mode", "unspecified"))
            denoise = region.get("denoise", None)
            prompt = str(region.get("prompt") or region.get("gen_prompt") or "").strip()
            rec = rec_lookup.get((name, scope), {})
            mask_cell = find_mask_cell(name, scope)
            if mask_cell:
                mask_loc = f"{cell_ref(int(mask_cell['row']), int(mask_cell['col']))} (white = target region, black = outside)"
            else:
                mask_loc = "(no mask cell; no mask extracted for this region)"
            warning = rec.get("warning")
            lines.append(f"- region: {name}")
            lines.append(f"  scope: {scope}")
            lines.append(f"  mask_location: {mask_loc}")
            if warning:
                lines.append(f"  mask_warning: {warning}")
            lines.append(f"  mode: {mode}")
            lines.append(f"  denoise_budget: {denoise}")
            lines.append("  prompt: |")
            if prompt:
                for pl in prompt.splitlines() or [prompt]:
                    lines.append(f"    {pl}")
            else:
                lines.append("    (no prompt provided)")
    lines.append("")

    lines.append("GLOBAL_CONSTRAINTS")
    lines.append("- Keep lighting direction coherent with the scene maps in Row 1.")
    lines.append(f"- Keep camera perspective, framing, and object placement coherent with {cell_ref(1,1)} (beauty), {cell_ref(1,2)} (depth), and {cell_ref(1,3)} (normal).")
    lines.append(f"- Preserve the overall spatial layout and silhouette structure from {cell_ref(1,1)} (beauty).")
    lines.append("- Apply region prompts only where the corresponding mask cell indicates white coverage.")
    lines.append("- Use masks as spatial guides only; do not copy mask colors/shapes as visible overlays.")
    lines.append("- Output a single unified image (not a collage, not a multi-panel layout, not side-by-side outputs, not a grid).")
    lines.append("- Respect denoise/change budgets per region (lower = preserve more).")
    lines.append("")
    lines.append("SOURCE")
    lines.append(f"exr: {report.exr_path}")
    lines.append(f"manifest: {report.manifest_path}")
    if manifest.get("resolution"):
        lines.append(f"manifest_resolution: {json.dumps(manifest.get('resolution'), ensure_ascii=False)}")
    return "\n".join(lines)


def stage_map_guided_test(report: InspectionReport, output_dir: Path | None = None) -> Path:
    """Extract map images from an EXR inspection report and write a map-guided prompt.

    Returns the staging directory path.
    """
    base = output_dir or _default_output_dir(report)
    _ensure_dir(base)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _ensure_dir(base / f"{report.exr_path.stem}_map_guided_{stamp}")

    notes: list[str] = []
    map_files: dict[str, str | None] = {"beauty.png": None, "depth.png": None, "normal.png": None}

    for saver, key in ((_save_beauty, "beauty.png"), (_save_depth, "depth.png"), (_save_normals, "normal.png")):
        try:
            name, note = saver(report, run_dir)
            if name:
                map_files[key] = name
            if note:
                notes.append(note)
        except Exception as exc:
            notes.append(f"{key}: ERROR while extracting ({exc})")

    # Cryptomatte region masks
    mask_records: list[dict[str, object]] = []
    grid_info: dict[str, object] = {}
    try:
        mask_records, mask_notes = extract_region_masks(report, run_dir, feather_px=2.0)
        notes.extend(mask_notes)
    except Exception as exc:
        notes.append(f"Masks: ERROR while extracting masks ({exc})")

    try:
        grid_name, grid_info = build_reference_grid(run_dir, map_files, mask_records, cell_width=512)
        notes.append(
            f"Grid: wrote {grid_name} ({grid_info.get('rows')} rows x {grid_info.get('cols')} cols, cell {grid_info.get('cell_width')}x{grid_info.get('cell_height')} px)."
        )
    except Exception as exc:
        notes.append(f"Grid: ERROR while building grid reference ({exc})")

    prompt = _prompt_text(
        report,
        map_files,
        mask_records=mask_records,
        grid_info=grid_info,
    )
    prompt_path = run_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")

    summary = {
        "exr": str(report.exr_path),
        "manifest": str(report.manifest_path) if report.manifest_path else None,
        "output_dir": str(run_dir),
        "maps": map_files,
        "masks": mask_records,
        "grid_reference": grid_info.get("filename"),
        "grid": grid_info,
        "notes": notes,
        "prompt": str(prompt_path),
    }
    (run_dir / "stage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return run_dir
