from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenEXR
from rich.text import Text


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
    cryptomatte_names: dict[str, list[str]] | None = None
    cryptomatte_manifests: dict[str, dict[str, str]] | None = None

def _collect_cryptomatte_metadata(header: dict) -> tuple[dict[str, list[str]], dict[str, dict[str, str]]]:
    """Return (layer -> names, layer -> manifest{name: id_hex}) from EXR metadata."""
    names_by_layer: dict[str, list[str]] = {}
    manifests_by_layer: dict[str, dict[str, str]] = {}
    for key, value in (header or {}).items():
        key_s = str(key)
        if not key_s.endswith("/manifest"):
            continue
        prefix = key_s[: -len("/manifest")]
        name_key = f"{prefix}/name"
        layer_name = str(header.get(name_key, ""))
        if not layer_name:
            continue
        try:
            manifest = json.loads(value) if isinstance(value, str) else value
        except Exception:
            continue
        if isinstance(manifest, dict):
            clean = {str(k): str(v) for k, v in manifest.items() if str(k).strip()}
            if clean:
                names_by_layer[layer_name] = list(clean.keys())
                manifests_by_layer[layer_name] = clean
    return names_by_layer, manifests_by_layer


def load_exr(
    exr_path: Path,
) -> tuple[
    tuple[int, int] | None,
    dict[str, np.ndarray],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, dict[str, str]],
]:
    channels: dict[str, np.ndarray] = {}
    passes: dict[str, list[str]] = {}
    crypto_names: dict[str, list[str]] = {}
    crypto_manifests: dict[str, dict[str, str]] = {}
    res: tuple[int, int] | None = None

    with OpenEXR.File(str(exr_path)) as infile:
        parts = getattr(infile, "parts", None)
        if parts:
            part_channel_maps = [infile.channels(i) for i in range(len(parts))]
            part_headers = []
            for part in parts:
                try:
                    part_headers.append(part.header)
                except Exception:
                    part_headers.append({})
        else:
            part_channel_maps = [infile.channels()]
            try:
                part_headers = [infile.header()]
            except Exception:
                part_headers = [{}]

        for header in part_headers:
            if not isinstance(header, dict):
                continue
            names_by_layer, manifests_by_layer = _collect_cryptomatte_metadata(header)
            for layer, names in names_by_layer.items():
                existing = crypto_names.setdefault(layer, [])
                for name in names:
                    if name not in existing:
                        existing.append(name)
            for layer, manifest in manifests_by_layer.items():
                crypto_manifests.setdefault(layer, {}).update(manifest)

        for raw_channels in part_channel_maps:
            for ch_name, ch_obj in raw_channels.items():
                arr = np.asarray(ch_obj.pixels, dtype=np.float32)
                channels[ch_name] = arr
                if res is None and arr.ndim >= 2:
                    h, w = arr.shape[:2]
                    res = (w, h)

                pass_prefix = ch_name.rsplit(".", 1)[0] if "." in ch_name else "root"
                passes.setdefault(pass_prefix, []).append(ch_name)

    return res, channels, passes, crypto_names, crypto_manifests

def verify_pair(exr_path: Path, manifest_path: Path | None) -> InspectionReport:
    checks: list[CheckResult] = []
    manifest: dict | None = None
    resolution: tuple[int, int] | None = None
    channels: dict[str, np.ndarray] = {}
    passes: dict[str, list[str]] = {}
    cryptomatte_names: dict[str, list[str]] = {}
    cryptomatte_manifests: dict[str, dict[str, str]] = {}

    try:
        resolution, channels, passes, cryptomatte_names, cryptomatte_manifests = load_exr(exr_path)
        checks.append(CheckResult(True, "EXR Readable", f"{len(channels)} channels across {len(passes)} pass(es)"))
    except Exception as exc:
        checks.append(CheckResult(False, "EXR Readable", str(exc)))
        return InspectionReport(exr_path, manifest_path, None, {}, {}, None, checks, {}, {})

    if manifest_path is None or not manifest_path.exists():
        checks.append(CheckResult(False, "Manifest Found", "No matching .json manifest selected"))
        return InspectionReport(exr_path, manifest_path, resolution, channels, passes, None, checks, cryptomatte_names, cryptomatte_manifests)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        checks.append(CheckResult(True, "Manifest JSON", f"{len(manifest.get('regions', []))} tagged region(s)"))
    except Exception as exc:
        checks.append(CheckResult(False, "Manifest JSON", str(exc)))
        return InspectionReport(exr_path, manifest_path, resolution, channels, passes, None, checks, cryptomatte_names, cryptomatte_manifests)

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

    return InspectionReport(exr_path, manifest_path, resolution, channels, passes, manifest, checks, cryptomatte_names, cryptomatte_manifests)


_ASCII_RAMP = " .:-=+*#%@"


def _as_2d(arr: np.ndarray, component: int = 0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # EXR channel data may be (H, W, C) (e.g. RGBA/RGB) or occasionally (C, H, W).
        if arr.shape[-1] <= 4 and arr.shape[0] > 4 and arr.shape[1] > 4:
            idx = min(component, arr.shape[-1] - 1)
            return arr[..., idx]
        if arr.shape[0] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
            idx = min(component, arr.shape[0] - 1)
            return arr[idx]
        # Fallback: treat last axis as components when small.
        if arr.shape[-1] < arr.shape[0] and arr.shape[-1] < arr.shape[1]:
            idx = min(component, arr.shape[-1] - 1)
            return arr[..., idx]
        return arr[0]
    while arr.ndim > 2:
        arr = arr[0]
    return np.asarray(arr, dtype=np.float32)


def _normalize(arr: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return None
    lo, hi = np.percentile(finite, [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return np.power(norm, 0.5), float(lo), float(hi)


def _fit_size(src_w: int, src_h: int, max_w: int, max_h: int, cell_aspect: float = 2.0) -> tuple[int, int]:
    max_w = max(8, int(max_w))
    max_h = max(4, int(max_h))
    if src_w <= 0 or src_h <= 0:
        return max_w, max_h

    # Terminal cells are roughly cell_aspect times taller than wide.
    src_aspect = src_h / src_w
    width = max_w
    height = max(1, int(round(width * src_aspect / cell_aspect)))
    if height > max_h:
        height = max_h
        width = max(1, int(round(height * cell_aspect / src_aspect)))
    return max(1, width), max(1, height)


def _resample_2d(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    src_h, src_w = arr.shape[:2]
    if src_h == height and src_w == width:
        return arr
    if height <= 0 or width <= 0:
        return np.zeros((max(0, height), max(0, width)), dtype=np.float32)

    # Area-averaging for downscaling, bilinear for upscaling/mixed cases.
    if height <= src_h and width <= src_w:
        row_edges = np.linspace(0, src_h, height + 1, dtype=int)
        col_edges = np.linspace(0, src_w, width + 1, dtype=int)
        out = np.empty((height, width), dtype=np.float32)
        for i in range(height):
            r0, r1 = row_edges[i], row_edges[i + 1]
            r1 = max(r1, r0 + 1)
            row_block = arr[r0:r1]
            for j in range(width):
                c0, c1 = col_edges[j], col_edges[j + 1]
                c1 = max(c1, c0 + 1)
                out[i, j] = float(np.mean(row_block[:, c0:c1]))
        return out

    ys = np.linspace(0, src_h - 1, height)
    xs = np.linspace(0, src_w - 1, width)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.clip(y0 + 1, 0, src_h - 1)
    x1 = np.clip(x0 + 1, 0, src_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]

    top = (1 - wx) * arr[y0][:, x0] + wx * arr[y0][:, x1]
    bottom = (1 - wx) * arr[y1][:, x0] + wx * arr[y1][:, x1]
    return ((1 - wy) * top + wy * bottom).astype(np.float32)


def _pick_channels(pass_channels: list[str]) -> tuple[str, list[str] | None]:
    by_suffix: dict[str, str] = {}
    for ch in pass_channels:
        if "." in ch:
            by_suffix[ch.rsplit(".", 1)[1]] = ch

    rgb_sets = [("R", "G", "B"), ("X", "Y", "Z")]
    for suffixes in rgb_sets:
        if all(s in by_suffix for s in suffixes):
            return by_suffix[suffixes[0]], [by_suffix[s] for s in suffixes]

    for suffix in (".R", ".V", ".Y", ".Z", ".X"):
        for ch in pass_channels:
            if ch.endswith(suffix):
                return ch, None
    return pass_channels[0], None


def _rgb_color(value: float) -> str:
    level = max(0, min(255, int(round(value * 255))))
    return f"rgb({level},{level},{level})"


def _rgb_triplet(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r * 255))))
    gi = max(0, min(255, int(round(g * 255))))
    bi = max(0, min(255, int(round(b * 255))))
    return f"rgb({ri},{gi},{bi})"


_CRYPTO_PALETTE = [
    (230, 90, 90),
    (90, 180, 255),
    (120, 220, 120),
    (255, 200, 90),
    (200, 130, 255),
    (90, 230, 210),
]


def _parse_crypto_hash(value: str) -> int | None:
    try:
        s = str(value).strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        if s.startswith("<") and s.endswith(">"):
            s = s[1:-1]
        return int(s, 16)
    except Exception:
        return None


def _crypto_layer_for_pass(pass_name: str, cryptomatte_manifests: dict[str, dict[str, str]] | None) -> tuple[str, dict[str, str]] | None:
    manifests = cryptomatte_manifests or {}
    for layer, manifest in manifests.items():
        if pass_name == layer or pass_name.startswith(f"{layer}"):
            return layer, manifest
    # Fallback by base name (CryptoObject00 -> CryptoObject)
    base = pass_name.rsplit(".", 1)[-1]
    prefix = "".join(ch for ch in base if not ch.isdigit())
    for layer, manifest in manifests.items():
        if layer.rsplit(".", 1)[-1] == prefix or layer.endswith(prefix):
            return layer, manifest
    return None


def _render_cryptomatte_preview(
    pass_name: str,
    pass_channels: list[str],
    channels: dict[str, np.ndarray],
    width: int,
    height: int,
    *,
    cell_aspect: float,
    cryptomatte_manifests: dict[str, dict[str, str]] | None,
) -> Text | None:
    found = _crypto_layer_for_pass(pass_name, cryptomatte_manifests)
    if not found:
        return None
    layer_name, manifest = found
    # pick rank-0 ID channel
    id_channel_name = None
    for suf in (".R", ".r", ".red"):
        for ch in pass_channels:
            if ch.endswith(suf):
                id_channel_name = ch
                break
        if id_channel_name:
            break
    if id_channel_name is None:
        id_channel_name = pass_channels[0]

    id_arr = _as_2d(channels[id_channel_name])
    src_h, src_w = id_arr.shape
    target_w, target_h = _fit_size(src_w, src_h, width, height, cell_aspect=cell_aspect)
    pixel_h = target_h * 2
    # nearest-neighbor for IDs (no interpolation)
    ys = np.linspace(0, src_h - 1, pixel_h).astype(int)
    xs = np.linspace(0, src_w - 1, target_w).astype(int)
    sampled = id_arr[np.ix_(ys, xs)]
    ids = np.asarray(sampled, dtype=np.float32).view(np.uint32)

    name_to_id: dict[str, int] = {}
    for name, raw in manifest.items():
        hid = _parse_crypto_hash(raw)
        if hid is not None:
            name_to_id[name] = hid

    # assign colors to names in manifest order
    color_map: dict[int, tuple[int, int, int]] = {}
    legend: list[tuple[str, tuple[int, int, int]]] = []
    for i, (name, hid) in enumerate(name_to_id.items()):
        color = _CRYPTO_PALETTE[i % len(_CRYPTO_PALETTE)]
        color_map[hid] = color
        legend.append((name, color))

    # include unknown ids present in this rank (show count-limited)
    present_ids = [int(v) for v in np.unique(ids) if int(v) != 0]
    unknown = [v for v in present_ids if v not in color_map]
    for i, hid in enumerate(unknown[: max(0, 4 - len(legend))]):
        color = _CRYPTO_PALETTE[(len(legend) + i) % len(_CRYPTO_PALETTE)]
        color_map[hid] = color
        legend.append((f"ID 0x{hid:08x}", color))

    out = Text()
    out.append(f"{pass_name}  ", style="bold")
    out.append(f"{src_w}x{src_h}px  {id_arr.dtype}  cryptomatte IDs  preview {target_w}x{target_h} chars\n", style="dim")
    if legend:
        out.append("Key: ")
        for idx, (name, color) in enumerate(legend):
            out.append("■ ", style=_rgb_triplet(color[0] / 255, color[1] / 255, color[2] / 255))
            out.append(name)
            if idx != len(legend) - 1:
                out.append("  ")
        out.append("\n")
    else:
        out.append("Key: (no IDs in this rank)\n", style="dim")

    def color_for(v: int) -> tuple[int, int, int]:
        if v == 0:
            return (20, 20, 20)
        return color_map.get(v, (110, 110, 110))

    if ids.shape[0] % 2 == 1:
        ids = np.vstack([ids, ids[-1:]])
    for y in range(0, ids.shape[0], 2):
        top = ids[y]
        bot = ids[y + 1]
        for x in range(target_w):
            tr, tg, tb = color_for(int(top[x]))
            br, bg, bb = color_for(int(bot[x]))
            out.append("▀", style=f"{_rgb_triplet(tr/255, tg/255, tb/255)} on {_rgb_triplet(br/255, bg/255, bb/255)}")
        out.append("\n")
    return out


def render_ascii_preview(
    pass_channels: list[str],
    channels: dict[str, np.ndarray],
    width: int = 64,
    height: int = 24,
    *,
    cell_aspect: float = 2.0,
    pass_name: str | None = None,
    cryptomatte_manifests: dict[str, dict[str, str]] | None = None,
) -> Text:
    if not pass_channels:
        return Text("No channels in pass.")

    # Special rendering for cryptomatte ID passes: show colored matte regions + key.
    if pass_name and "crypto" in pass_name.lower():
        crypto = _render_cryptomatte_preview(
            pass_name,
            pass_channels,
            channels,
            width,
            height,
            cell_aspect=cell_aspect,
            cryptomatte_manifests=cryptomatte_manifests,
        )
        if crypto is not None:
            return crypto

    primary, rgb_names = _pick_channels(pass_channels)
    primary_arr = _as_2d(channels[primary])
    norm_primary = _normalize(primary_arr)
    if norm_primary is None:
        return Text(f"{primary}: no finite values.")
    norm, lo, hi = norm_primary

    src_h, src_w = norm.shape
    target_w, target_h = _fit_size(src_w, src_h, width, height, cell_aspect=cell_aspect)
    pixel_h = target_h * 2  # half-block: two vertical samples per character cell

    kind = "RGB" if rgb_names else "Luma"
    out = Text()
    out.append(f"{pass_name or primary}  ", style="bold")
    out.append(f"{src_w}x{src_h}px  {primary_arr.dtype}  {kind}  p2={lo:.3g} p98={hi:.3g}  preview {target_w}x{target_h} chars\n", style="dim")
    out.append("Key: (n/a)\n", style="dim")

    if rgb_names:
        rgb_norms: list[np.ndarray] = []
        for name in rgb_names:
            n = _normalize(_as_2d(channels[name]))
            rgb_norms.append(n[0] if n is not None else np.zeros_like(norm))
        grids = [_resample_2d(g, pixel_h, target_w) for g in rgb_norms]
        if grids[0].shape[0] % 2 == 1:
            grids = [np.vstack([g, g[-1:]]) for g in grids]
        for y in range(0, grids[0].shape[0], 2):
            top = grids[0][y]
            bot = grids[0][y + 1]
            top_g = grids[1][y]
            bot_g = grids[1][y + 1]
            top_b = grids[2][y]
            bot_b = grids[2][y + 1]
            for x in range(target_w):
                out.append(
                    "▀",
                    style=f"{_rgb_triplet(float(top[x]), float(top_g[x]), float(top_b[x]))} on {_rgb_triplet(float(bot[x]), float(bot_g[x]), float(bot_b[x]))}",
                )
            out.append("\n")
        return out

    grid = _resample_2d(norm, pixel_h, target_w)
    if grid.shape[0] % 2 == 1:
        grid = np.vstack([grid, grid[-1:]])

    # Render as colored half-blocks for better use of space; keep luminance readable.
    for y in range(0, grid.shape[0], 2):
        top_row = grid[y]
        bot_row = grid[y + 1]
        for x in range(target_w):
            out.append("▀", style=f"{_rgb_color(float(top_row[x]))} on {_rgb_color(float(bot_row[x]))}")
        out.append("\n")
    return out
