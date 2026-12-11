from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenEXR


@dataclass
class CheckResult:
    ok: bool
    name: str
    detail: str


@dataclass
class InspectionReport:
    exr_path: Path
    manifest_path: Path | None
    resolution: tuple[int, int] | None
    channels: dict[str, np.ndarray]
    passes: dict[str, list[str]]
    manifest: dict | None
    checks: list[CheckResult]

def load_exr(exr_path: Path) -> tuple[tuple[int, int] | None, dict[str, np.ndarray], dict[str, list[str]]]:
    channels: dict[str, np.ndarray] = {}
    passes: dict[str, list[str]] = {}
    res: tuple[int, int] | None = None

    with OpenEXR.File(str(exr_path)) as infile:
        parts = getattr(infile, "parts", None)
        if parts:
            part_channel_maps = [infile.channels(i) for i in range(len(parts))]
        else:
            part_channel_maps = [infile.channels()]

        for raw_channels in part_channel_maps:
            for ch_name, ch_obj in raw_channels.items():
                arr = np.asarray(ch_obj.pixels, dtype=np.float32)
                channels[ch_name] = arr
                if res is None and arr.ndim >= 2:
                    h, w = arr.shape[:2]
                    res = (w, h)

                pass_prefix = ch_name.rsplit(".", 1)[0] if "." in ch_name else "root"
                passes.setdefault(pass_prefix, []).append(ch_name)

    return res, channels, passes

def verify_pair(exr_path: Path, manifest_path: Path | None) -> InspectionReport:
    checks: list[CheckResult] = []
    manifest: dict | None = None
    resolution: tuple[int, int] | None = None
    channels: dict[str, np.ndarray] = {}
    passes: dict[str, list[str]] = {}

    try:
        resolution, channels, passes = load_exr(exr_path)
        checks.append(CheckResult(True, "EXR Readable", f"{len(channels)} channels across {len(passes)} pass(es)"))
    except Exception as exc:
        checks.append(CheckResult(False, "EXR Readable", str(exc)))
        return InspectionReport(exr_path, manifest_path, None, {}, {}, None, checks)

    if manifest_path is None or not manifest_path.exists():
        checks.append(CheckResult(False, "Manifest Found", "No matching .json manifest selected"))
        return InspectionReport(exr_path, manifest_path, resolution, channels, passes, None, checks)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks.append(CheckResult(True, "Manifest JSON", f"{len(manifest.get('regions', []))} tagged region(s)"))
    except Exception as exc:
        checks.append(CheckResult(False, "Manifest JSON", str(exc)))
        return InspectionReport(exr_path, manifest_path, resolution, channels, passes, None, checks)

    # Resolution check
    m_res = manifest.get("resolution") or {}
    scale = (m_res.get("percentage", 100)) / 100.0
    expected_w = int(round((m_res.get("x", 0)) * scale))
    expected_h = int(round((m_res.get("y", 0)) * scale))
    if resolution and expected_w and expected_h:
        matched = resolution == (expected_w, expected_h)
        checks.append(
            CheckResult(
                matched,
                "Resolution Match",
                f"EXR={resolution[0]}x{resolution[1]} vs Manifest={expected_w}x{expected_h}",
            )
        )

    # Expected passes check
    expected_passes = manifest.get("passes_expected") or {}
    for label, pass_name in expected_passes.items():
        found = any(ch == pass_name or ch.startswith(f"{pass_name}.") for ch in channels)
        checks.append(
            CheckResult(
                found,
                f"Pass: {label}",
                f"Expected '{pass_name}' -> {'present' if found else 'MISSING'}",
            )
        )

    # Regions metadata check
    regions = manifest.get("regions") or []
    empty_prompts = [r.get("name", "<unnamed>") for r in regions if not str(r.get("prompt", "")).strip()]
    checks.append(
        CheckResult(
            len(regions) > 0 and not empty_prompts,
            "Region Prompts",
            f"{len(regions)} region(s), {len(empty_prompts)} empty prompt(s)",
        )
    )

    return InspectionReport(exr_path, manifest_path, resolution, channels, passes, manifest, checks)


def render_ascii_preview(pass_channels: list[str], channels: dict[str, np.ndarray], width: int = 64, height: int = 24) -> str:
    if not pass_channels:
        return "No channels in pass."

    # Prefer RGB/R/V/Y if available, otherwise first channel
    chosen = None
    for suffix in (".R", ".V", ".Y", ".X"):
        for ch in pass_channels:
            if ch.endswith(suffix):
                chosen = ch
                break
        if chosen:
            break
    if chosen is None:
        chosen = pass_channels[0]

    arr = channels[chosen]
    # Take first 2D slice if needed
    while arr.ndim > 2:
        arr = arr[0]

    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return f"{chosen}: no finite values."

    lo, hi = np.percentile(finite, [2, 98])
    if hi <= lo:
        hi = lo + 1e-6

    norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    # Tone-map slightly for display
    norm = np.power(norm, 0.5)

    # Resample to terminal grid
    h_idx = np.linspace(0, norm.shape[0] - 1, height).astype(int)
    w_idx = np.linspace(0, norm.shape[1] - 1, width).astype(int)
    grid = norm[np.ix_(h_idx, w_idx)]

    ramp = " .:-=+*#%@"
    lines = [f"Preview ({chosen}, p2={lo:.3g}, p98={hi:.3g}):"]
    for row in grid:
        lines.append("".join(ramp[min(int(val * (len(ramp) - 1)), len(ramp) - 1)] for val in row))
    return "\n".join(lines)
