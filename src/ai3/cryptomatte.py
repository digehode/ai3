from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ai3.inspect_data import InspectionReport


def mm3hash_float32(name: str) -> float:
    """Blender/Cryptomatte MurmurHash3 32-bit name -> float32 ID."""
    # mmh3.hash(name, signed=False) equivalent for 32-bit MurmurHash3 x86_32.
    # Minimal implementation to avoid extra dependency.
    data = name.encode("utf-8")
    length = len(data)
    h1 = 0
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    nblocks = length // 4

    for block_start in range(0, nblocks * 4, 4):
        k1 = struct.unpack("<I", data[block_start : block_start + 4])[0]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF

    tail_index = nblocks * 4
    k1 = 0
    rem = length & 3
    if rem == 3:
        k1 ^= data[tail_index + 2] << 16
    if rem >= 2:
        k1 ^= data[tail_index + 1] << 8
    if rem >= 1:
        k1 ^= data[tail_index]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1

    h1 ^= length
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & 0xFFFFFFFF
    h1 ^= h1 >> 16
    # Convert uint32 bits to float32 (Cryptomatte stores this float bit pattern).
    return struct.unpack("<f", struct.pack("<I", h1))[0]


def mm3hash_uint32(name: str) -> int:
    # same as above but return uint32
    data = name.encode("utf-8")
    length = len(data)
    h1 = 0
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    nblocks = length // 4
    for block_start in range(0, nblocks * 4, 4):
        k1 = struct.unpack("<I", data[block_start : block_start + 4])[0]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail_index = nblocks * 4
    k1 = 0
    rem = length & 3
    if rem == 3:
        k1 ^= data[tail_index + 2] << 16
    if rem >= 2:
        k1 ^= data[tail_index + 1] << 8
    if rem >= 1:
        k1 ^= data[tail_index]
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
    h1 ^= length
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & 0xFFFFFFFF
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & 0xFFFFFFFF
    h1 ^= h1 >> 16
    return h1


def _as_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[-1] <= 4 and arr.shape[0] > 4 and arr.shape[1] > 4:
            return arr[..., 0]
        if arr.shape[0] <= 4 and arr.shape[-1] > 4:
            return arr[0]
    while arr.ndim > 2:
        arr = arr[0]
    return np.asarray(arr, dtype=np.float32)


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    s = s.strip("._")
    return s[:60] or "region"


def _find_crypto_layers(channels: dict[str, np.ndarray], scope: str) -> list[str]:
    prefix = "CryptoObject" if scope == "object" else "CryptoMaterial"
    layers: dict[str, None] = {}
    for ch_name in channels:
        base = ch_name.rsplit(".", 1)[0] if "." in ch_name else ch_name
        leaf = base.rsplit(".", 1)[-1]
        if leaf.lower().startswith(prefix.lower()):
            layers[base] = None
    # sort by numeric rank
    def rank(key: str) -> tuple[str, int]:
        leaf = key.rsplit(".", 1)[-1]
        digits = "".join(ch for ch in leaf if ch.isdigit())
        return (key, int(digits) if digits else 0)

    return sorted(layers.keys(), key=rank)


def _get_channel(channels: dict[str, np.ndarray], layer: str, suffix: str) -> np.ndarray | None:
    for name in (f"{layer}.{suffix}", f"{layer}.{suffix.lower()}", f"{layer}.{suffix.upper()}"):
        if name in channels:
            return _as_2d(channels[name])
    # case-insensitive search
    want = f"{layer}.{suffix}".lower()
    for name, arr in channels.items():
        if name.lower() == want:
            return _as_2d(arr)
    return None


def _feather_mask(mask: np.ndarray, feather_px: float) -> np.ndarray:
    if feather_px <= 0:
        return mask
    try:
        from scipy.ndimage import gaussian_filter  # type: ignore

        return np.clip(gaussian_filter(mask.astype(np.float32), sigma=float(feather_px)), 0.0, 1.0)
    except Exception:
        # simple box blur fallback
        k = max(1, int(round(feather_px)))
        if k <= 0:
            return mask
        out = mask.astype(np.float32)
        # separable box blur
        for axis in (0, 1):
            pad = k
            padded = np.pad(out, ((pad, pad), (pad, pad)), mode="edge")
            csum = np.cumsum(padded, axis=axis)
            # moving average
            if axis == 0:
                out = (csum[2 * pad :, pad:-pad] - csum[:-2 * pad, pad:-pad]) / (2 * pad)
            else:
                out = (csum[pad:-pad, 2 * pad :] - csum[pad:-pad, :-2 * pad]) / (2 * pad)
        return np.clip(out, 0.0, 1.0)


def _mask_for_targets(
    report: InspectionReport,
    scope: str,
    target_names: list[str],
    feather_px: float = 0.0,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    channels = report.channels
    layers = _find_crypto_layers(channels, scope)
    info: dict[str, Any] = {
        "scope": scope,
        "targets": target_names,
        "layers_scanned": layers,
        "matched_layers": [],
        "total_coverage_pixels": 0,
    }
    if not layers or not target_names:
        return None, info

    # Build target id set (uint32) from manifest metadata and hash fallback.
    target_ids: set[int] = set()
    for target in target_names:
        # hash fallback
        target_ids.add(mm3hash_uint32(target))
        # manifest-provided ids
        for layer, manifest in (report.cryptomatte_manifests or {}).items():
            leaf = layer.rsplit(".", 1)[-1]
            prefix = "CryptoObject" if scope == "object" else "CryptoMaterial"
            if not leaf.lower().startswith(prefix.lower()):
                continue
            for m_name, raw_id in manifest.items():
                if m_name == target:
                    try:
                        s = str(raw_id).strip().lower().replace("0x", "").strip("<>")
                        target_ids.add(int(s, 16))
                    except Exception:
                        pass

    mask: np.ndarray | None = None
    for layer in layers:
        r = _get_channel(channels, layer, "R")
        g = _get_channel(channels, layer, "G")
        b = _get_channel(channels, layer, "B")
        a = _get_channel(channels, layer, "A")
        if r is None or g is None:
            continue
        if mask is None:
            mask = np.zeros(r.shape[:2], dtype=np.float32)

        r_ids = np.asarray(r, dtype=np.float32).view(np.uint32)
        g_cov = np.asarray(g, dtype=np.float32)
        # r/g pair
        for tid in target_ids:
            match = r_ids == np.uint32(tid)
            if np.any(match):
                mask[match] += g_cov[match]
                info["matched_layers"].append(layer)

        if b is not None and a is not None:
            b_ids = np.asarray(b, dtype=np.float32).view(np.uint32)
            a_cov = np.asarray(a, dtype=np.float32)
            for tid in target_ids:
                match = b_ids == np.uint32(tid)
                if np.any(match):
                    mask[match] += a_cov[match]
                    info["matched_layers"].append(layer)

    if mask is None:
        return None, info

    mask = np.clip(mask, 0.0, 1.0)
    info["total_coverage_pixels"] = int(np.count_nonzero(mask > 1e-6))
    if feather_px > 0:
        mask = _feather_mask(mask, feather_px)
        mask = np.clip(mask, 0.0, 1.0)
    info["matched_layers"] = sorted(set(info["matched_layers"]))
    return mask, info


def extract_region_masks(
    report: InspectionReport,
    out_dir: Path,
    *,
    feather_px: float = 2.0,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract per-region cryptomatte masks and save PNGs.

    Returns (mask_records, notes).
    """
    manifest = report.manifest or {}
    regions = manifest.get("regions") or []
    notes: list[str] = []
    records: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, region in enumerate(regions, start=1):
        name = str(region.get("name", f"region_{i}"))
        scope = str(region.get("scope", "object"))
        if scope not in ("object", "material"):
            notes.append(f"Mask: skipped region '{name}' with unsupported scope '{scope}'.")
            continue

        targets: list[str] = []
        # Primary target is region name.
        targets.append(name)
        # Allow explicit targets/material lists when sensible.
        for key in ("targets", "target_names"):
            val = region.get(key)
            if isinstance(val, list):
                targets.extend(str(v) for v in val if str(v).strip())
        # For object regions, materials are not cryptomatte object IDs; don't add as object targets.
        # For material regions, region name is the material name.
        # Deduplicate while preserving order.
        seen: set[str] = set()
        uniq_targets: list[str] = []
        for t in targets:
            t = str(t).strip()
            if t and t not in seen:
                seen.add(t)
                uniq_targets.append(t)

        mask, info = _mask_for_targets(report, scope, uniq_targets, feather_px=feather_px)
        filename = f"mask_{i:02d}_{_slug(name)}.png"
        if mask is None:
            notes.append(f"Mask: no {scope} cryptomatte channels found for region '{name}'.")
            records.append(
                {
                    "index": i,
                    "name": name,
                    "scope": scope,
                    "targets": uniq_targets,
                    "filename": None,
                    "coverage_pixels": 0,
                    "warning": "missing_cryptomatte_channels",
                }
            )
            continue

        coverage = int(np.count_nonzero(mask > 1e-6))
        if coverage == 0:
            notes.append(
                f"Mask WARNING: region '{name}' ({scope}, targets={uniq_targets}) matched zero pixels in Cryptomatte channels."
            )
        else:
            notes.append(f"Mask: wrote {filename} for region '{name}' ({scope}, coverage_pixels={coverage}).")

        img = Image.fromarray((np.clip(mask, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), mode="L")
        img.save(out_dir / filename)
        records.append(
            {
                "index": i,
                "name": name,
                "scope": scope,
                "targets": uniq_targets,
                "filename": filename,
                "coverage_pixels": coverage,
                "warning": "zero_coverage" if coverage == 0 else None,
                "matched_layers": info.get("matched_layers", []),
            }
        )

    return records, notes


def stitch_masks(records: list[dict[str, Any]], out_dir: Path) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """Stitch saved mask PNGs side-by-side. Returns (filename, note, layout)."""
    usable = [r for r in records if r.get("filename")]
    if not usable:
        return None, "Masks: no mask images to stitch (skipped masks_stitched.png).", []

    images: list[tuple[dict[str, Any], Image.Image]] = []
    for rec in usable:
        path = out_dir / str(rec["filename"])
        if path.exists():
            images.append((rec, Image.open(path).convert("L")))
    if not images:
        return None, "Masks: no mask files found on disk to stitch (skipped masks_stitched.png).", []

    # Normalize to same height, side-by-side in region order.
    max_h = max(img.height for _, img in images)
    padded: list[tuple[dict[str, Any], Image.Image]] = []
    for rec, img in images:
        if img.height != max_h:
            canvas = Image.new("L", (img.width, max_h), 0)
            canvas.paste(img, (0, 0))
            padded.append((rec, canvas))
        else:
            padded.append((rec, img))

    label_h = 28
    total_w = sum(img.width for _, img in padded)
    sheet = Image.new("RGB", (total_w, max_h + label_h), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    layout: list[dict[str, Any]] = []
    x = 0
    for panel_idx, (rec, img) in enumerate(padded, start=1):
        # paste mask as grayscale RGB
        sheet.paste(Image.merge("RGB", (img, img, img)), (x, 0))
        label = f"{panel_idx}:{rec.get('name','')} ({rec.get('scope','')})"
        draw.rectangle([x, max_h, x + img.width, max_h + label_h], fill=(35, 35, 35))
        draw.text((x + 4, max_h + 6), label[: max(8, img.width // 7)], fill=(235, 235, 235), font=font)
        # separator
        if panel_idx < len(padded):
            draw.line([(x + img.width - 1, 0), (x + img.width - 1, max_h + label_h)], fill=(255, 255, 255), width=1)
        layout.append(
            {
                "panel_index": panel_idx,
                "region_name": rec.get("name"),
                "scope": rec.get("scope"),
                "filename": rec.get("filename"),
                "x": x,
                "y": 0,
                "width": img.width,
                "height": img.height,
            }
        )
        x += img.width

    out_name = "masks_stitched.png"
    sheet.save(out_dir / out_name)
    note = f"Masks: wrote {out_name} ({len(layout)} panel(s), side-by-side in region order)."
    return out_name, note, layout
