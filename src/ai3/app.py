from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import (Button, DataTable, Footer, Header, Label, ListItem,
                             ListView, RichLog, Static, TabbedContent, TabPane)

from ai3.inspect_data import (InspectionReport, render_ascii_preview,
                              verify_pair)
from ai3.stage_map_guided import stage_map_guided_test


def _pass_display_name(pass_name: str, manifest: dict | None, cryptomatte_names: dict[str, list[str]] | None = None) -> str:
    expected = (manifest or {}).get("passes_expected") or {}
    regions = (manifest or {}).get("regions") or []
    object_names = [str(r.get("name", "")) for r in regions if r.get("scope") == "object" and r.get("name")]
    material_names = [str(r.get("name", "")) for r in regions if r.get("scope") == "material" and r.get("name")]
    crypto = cryptomatte_names or {}

    base = pass_name.rsplit(".", 1)[-1]
    lower = base.lower()

    def crypto_label(prefix: str, names: list[str], icon: str) -> str | None:
        if not lower.startswith(prefix.lower()):
            return None
        suffix = base[len(prefix):]
        digits = "".join(ch for ch in suffix if ch.isdigit())
        manifest_names: list[str] = []
        # Prefer real names from EXR cryptomatte manifest metadata.
        for layer_key, layer_names in crypto.items():
            layer_base = layer_key.rsplit(".", 1)[-1]
            if layer_base.lower().startswith(prefix.lower()):
                manifest_names = layer_names
                break
        if manifest_names:
            names = manifest_names
        if digits:
            idx = int(digits)
            # Crypto manifests list all names for the layer type; they aren't split per rank.
            # Show known names on rank 00, and mark later ranks as overflow mattes.
            if idx == 0 and names:
                joined = ", ".join(names[:3])
                if len(names) > 3:
                    joined += f" +{len(names) - 3}"
                return f"{icon}: {joined} [{pass_name}]"
            if idx == 0:
                return f"{icon}: Crypto {prefix.removeprefix('Crypto')} [{pass_name}]"
            return f"{icon}: Crypto {prefix.removeprefix('Crypto')} (layer {idx}) [{pass_name}]"
        if names:
            joined = ", ".join(names[:3])
            if len(names) > 3:
                joined += f" +{len(names) - 3}"
            return f"{icon}: {joined} [{pass_name}]"
        return f"{icon}: {base} [{pass_name}]"

    for prefix, names, icon in (
        ("CryptoObject", object_names, "O"),
        ("CryptoMaterial", material_names, "M"),
        ("CryptoAsset", [], "A"),
    ):
        named = crypto_label(prefix, names, icon)
        if named:
            return named

    # Manifest-named passes (beauty/depth/normal/etc.)
    labels = {
        "beauty": "Beauty",
        "depth": "Depth",
        "normal": "Normal",
        "diffuse": "Diffuse",
        "crypto_object": "O: Crypto Object",
        "crypto_material": "M: Crypto Material",
    }
    for key, expected_name in expected.items():
        if pass_name == expected_name or pass_name.startswith(f"{expected_name}."):
            label = labels.get(key, key.replace("_", " ").title())
            return f"{label} [{pass_name}]"

    # Common Blender/EXR pass names.
    pretty = {
        "Combined": "Beauty (Combined)",
        "Depth": "Depth",
        "Normal": "Normal",
        "DiffCol": "Diffuse Color",
        "DiffDir": "Diffuse Direct",
        "DiffInd": "Diffuse Indirect",
        "GlossCol": "Glossy Color",
        "GlossDir": "Glossy Direct",
        "GlossInd": "Glossy Indirect",
        "Emit": "Emission",
        "Env": "Environment",
        "Shadow": "Shadow",
        "AO": "Ambient Occlusion",
        "Mist": "Mist",
        "Vector": "Vector",
        "UV": "UV",
        "Position": "Position",
    }
    if base in pretty:
        return f"{pretty[base]} [{pass_name}]"
    if base.startswith("Crypto"):
        return f"Crypto: {base} [{pass_name}]"
    return f"Pass: {base} [{pass_name}]"


def _pass_prompts(pass_name: str, manifest: dict | None, cryptomatte_names: dict[str, list[str]] | None = None) -> list[tuple[str, str]]:
    """Return (label, prompt) pairs associated with a pass, when available."""
    regions = (manifest or {}).get("regions") or []
    crypto = cryptomatte_names or {}
    base = pass_name.rsplit(".", 1)[-1]
    lower = base.lower()

    def names_for_prefix(prefix: str, scope: str) -> list[str]:
        manifest_names: list[str] = []
        for layer_key, layer_names in crypto.items():
            layer_base = layer_key.rsplit(".", 1)[-1]
            if layer_base.lower().startswith(prefix.lower()):
                manifest_names = layer_names
                break
        if manifest_names:
            return manifest_names
        return [str(r.get("name", "")) for r in regions if r.get("scope") == scope and r.get("name")]

    scope = None
    prefix = None
    if lower.startswith("cryptoobject"):
        scope = "object"
        prefix = "CryptoObject"
    elif lower.startswith("cryptomaterial"):
        scope = "material"
        prefix = "CryptoMaterial"
    else:
        return []

    digits = "".join(ch for ch in base[len(prefix):] if ch.isdigit())
    rank = int(digits) if digits else 0
    names = names_for_prefix(prefix, scope)

    # Crypto manifests don't map names to a specific rank layer; only rank 00 gets prompts.
    # Rank > 0 is shown as overflow to avoid implying a wrong name->layer mapping.
    if rank > 0:
        return []

    prompts_by_name: dict[str, str] = {}
    for region in regions:
        if region.get("scope") != scope:
            continue
        name = str(region.get("name", "")).strip()
        prompt = str(region.get("gen_prompt") or region.get("prompt") or "").strip()
        if name and prompt:
            prompts_by_name[name] = prompt

    # Preserve cryptomatte manifest order so key colors match the preview.
    prompts: list[tuple[str, str]] = []
    for name in names:
        prompt = prompts_by_name.get(name)
        if prompt:
            prompts.append((name, prompt))
    return prompts


class FilePickerScreen(Screen):
    BINDINGS = [
        Binding("enter", "inspect_selected", "Inspect Pair", priority=True),
        Binding("r", "refresh_files", "Rescan Dir"),
    ]

    def __init__(self, root_dir: Path) -> None:
        super().__init__()
        self.root_dir = root_dir
        self.selected_exr: Path | None = None
        self.selected_json: Path | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="picker-layout"):
            with Vertical(classes="picker-col"):
                yield Label(f"EXR Files ({self.root_dir})", classes="col-title")
                yield ListView(id="exr-list")
            with Vertical(classes="picker-col"):
                yield Label("Manifest JSON Files", classes="col-title")
                yield ListView(id="json-list")
        yield Static("Select an .exr (and optional .json), then press Enter to inspect.", id="status-bar")
        yield Footer()

    def on_mount(self) -> None:
        self.action_refresh_files()

    def action_refresh_files(self) -> None:
        exr_view = self.query_one("#exr-list", ListView)
        json_view = self.query_one("#json-list", ListView)
        exr_view.clear()
        json_view.clear()

        exr_files = sorted(self.root_dir.rglob("*.exr"))
        json_files = sorted(self.root_dir.rglob("*.json"))

        for p in exr_files:
            exr_view.append(ListItem(Label(str(p.relative_to(self.root_dir))), name=str(p)))
        for p in json_files:
            json_view.append(ListItem(Label(str(p.relative_to(self.root_dir))), name=str(p)))

        if exr_files:
            self.selected_exr = exr_files[0]
            default_manifest = self.root_dir / "scene_manifest.json"
            if default_manifest.exists():
                self.selected_json = default_manifest
            elif json_files:
                self.selected_json = json_files[0]
        self._update_status()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.item is None or event.item.name is None:
            return
        path = Path(event.item.name)
        if event.list_view.id == "exr-list":
            self.selected_exr = path
            sibling_manifest = path.parent / "scene_manifest.json"
            if sibling_manifest.exists():
                self.selected_json = sibling_manifest
        elif event.list_view.id == "json-list":
            self.selected_json = path
        self._update_status()

    def _update_status(self) -> None:
        exr_label = self.selected_exr.name if self.selected_exr else "None"
        json_label = self.selected_json.name if self.selected_json else "None"
        self.query_one("#status-bar", Static).update(
            f"EXR: [bold]{exr_label}[/bold]  |  Manifest: [bold]{json_label}[/bold]  |  Press [Enter] to verify"
        )

    def action_inspect_selected(self) -> None:
        if not self.selected_exr:
            return
        report = verify_pair(self.selected_exr, self.selected_json)
        self.app.push_screen(InspectorScreen(report))


class InspectorScreen(Screen):
    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back to Files"),
        Binding("b", "app.pop_screen", "Back"),
    ]

    def __init__(self, report: InspectionReport) -> None:
        super().__init__()
        self.report = report
        self._current_pass: str | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(id="inspector-tabs"):
            with TabPane("Validation & Passes", id="tab-overview"):
                yield Label("Validation Checks", classes="section-title")
                yield DataTable(id="checks-table")
                yield Label("Detected Passes & Channels", classes="section-title")
                yield DataTable(id="passes-table")
            with TabPane("Manifest & Regions", id="tab-manifest"):
                yield Static(id="manifest-view")
            with TabPane("Pass Preview", id="tab-preview"):
                with Horizontal(id="preview-layout"):
                    yield ListView(id="pass-select-list")
                    with Vertical(id="preview-pane"):
                        yield Static(id="preview-meta")
                        yield Static(id="preview-box")
            with TabPane("Export & AI", id="tab-export-ai"):
                yield Label("Map-Guided Stage Export", classes="section-title")
                yield Static(id="stage-output-dir")
                yield Button("Run Map-Guided Stage", id="run-map-guided-stage", variant="primary")
                yield RichLog(id="stage-log", wrap=True, highlight=False, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        checks_tbl = self.query_one("#checks-table", DataTable)
        checks_tbl.add_columns("Status", "Check", "Details")
        for chk in self.report.checks:
            status = "PASS" if chk.ok else "FAIL"
            checks_tbl.add_row(status, chk.name, chk.detail)

        passes_tbl = self.query_one("#passes-table", DataTable)
        passes_tbl.add_columns("Pass", "Channels", "Min / Max (first ch)")
        pass_list = self.query_one("#pass-select-list", ListView)

        for pass_name, ch_names in sorted(self.report.passes.items()):
            first_arr = self.report.channels[ch_names[0]]
            finite = first_arr[np.isfinite(first_arr)]
            stats = f"{finite.min():.3g} / {finite.max():.3g}" if finite.size else "n/a"
            display = _pass_display_name(pass_name, self.report.manifest, self.report.cryptomatte_names)
            passes_tbl.add_row(display, ", ".join(ch_names), stats)
            pass_list.append(ListItem(Label(display), name=pass_name))

        manifest_text = (
            json_pretty(self.report.manifest)
            if self.report.manifest is not None
            else "No manifest loaded."
        )
        self.query_one("#manifest-view", Static).update(manifest_text)

        self._configure_export_tab()

        if self.report.passes:
            self._current_pass = sorted(self.report.passes.keys())[0]
            self.call_after_refresh(self._refresh_preview)

    def _default_stage_output_dir(self) -> Path:
        env = os.environ.get("AI3_STAGE_DIR")
        if env:
            return Path(env).expanduser()
        return self.report.exr_path.parent / "staged_exports"

    def _configure_export_tab(self) -> None:
        out_dir = self._default_stage_output_dir()
        self.query_one("#stage-output-dir", Static).update(
            f"Output dir: {out_dir}\nEXR: {self.report.exr_path}\nManifest: {self.report.manifest_path}"
        )
        log = self.query_one("#stage-log", RichLog)
        log.clear()
        log.write("Ready. Click 'Run Map-Guided Stage' to extract maps and generate prompt.txt.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run-map-guided-stage":
            self.run_worker(self._run_map_guided_stage, exclusive=True, thread=True)

    def _run_map_guided_stage(self) -> None:
        import json

        log = self.query_one("#stage-log", RichLog)
        out_dir = self._default_stage_output_dir()
        self.app.call_from_thread(log.write, f"Starting map-guided stage export to: {out_dir}")
        try:
            run_dir = stage_map_guided_test(self.report, output_dir=out_dir)
            summary_path = run_dir / "stage_summary.json"
            prompt_path = run_dir / "prompt.txt"
            self.app.call_from_thread(log.write, f"Done. Staging dir: {run_dir}")
            self.app.call_from_thread(log.write, f"Prompt: {prompt_path}")
            if summary_path.exists():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                for note in summary.get("notes", []):
                    self.app.call_from_thread(log.write, f"- {note}")

                grid = summary.get("grid", {}) or {}
                grid_file = summary.get("grid_reference")
                if grid_file:
                    self.app.call_from_thread(log.write, f"- grid reference: {run_dir / grid_file}")
                else:
                    self.app.call_from_thread(log.write, "- grid reference: (not generated)")
                if grid:
                    self.app.call_from_thread(
                        log.write,
                        f"- grid dimensions: {grid.get('rows')} rows x {grid.get('cols')} cols (cell {grid.get('cell_width')}x{grid.get('cell_height')} px)",
                    )
                    for cell in grid.get("cells", []):
                        row = cell.get("row")
                        col = cell.get("col")
                        kind = cell.get("kind")
                        label = cell.get("region_name") or cell.get("label")
                        present = cell.get("present")
                        status = "ok" if present else "empty/missing"
                        self.app.call_from_thread(log.write, f"  - Row {row}, Column {col}: {kind} '{label}' [{status}]")

                maps = summary.get("maps", {})
                for key in ("beauty.png", "depth.png", "normal.png"):
                    val = maps.get(key)
                    if val:
                        self.app.call_from_thread(log.write, f"- map: {key} -> {run_dir / val}")
                    else:
                        self.app.call_from_thread(log.write, f"- map missing: {key}")

                masks = summary.get("masks", [])
                for rec in masks:
                    fname = rec.get("filename")
                    name = rec.get("name")
                    scope = rec.get("scope")
                    cov = rec.get("coverage_pixels", 0)
                    if fname:
                        self.app.call_from_thread(log.write, f"- mask: {name} ({scope}) -> {run_dir / fname} (coverage_pixels={cov})")
                    else:
                        self.app.call_from_thread(log.write, f"- mask missing: {name} ({scope})")
                    if rec.get("warning") == "zero_coverage":
                        self.app.call_from_thread(log.write, f"  WARNING: zero coverage for '{name}' ({scope})")
            else:
                self.app.call_from_thread(log.write, "Warning: stage_summary.json was not created.")
        except Exception as exc:
            self.app.call_from_thread(log.write, f"ERROR: {exc}")

    def on_resize(self) -> None:
        if self._current_pass:
            self._refresh_preview()

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if event.pane.id == "tab-preview" and self._current_pass:
            self.call_after_refresh(self._refresh_preview)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "pass-select-list" and event.item and event.item.name:
            self._show_preview(event.item.name)

    def _show_preview(self, pass_name: str) -> None:
        self._current_pass = pass_name
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        if not self._current_pass:
            return
        preview = self.query_one("#preview-box", Static)
        meta = self.query_one("#preview-meta", Static)
        width = max(8, preview.content_size.width or preview.size.width - 2)
        # Reserve lines for preview header/key rendered by the renderer.
        height = max(4, (preview.content_size.height or preview.size.height - 2) - 2)
        ch_list = self.report.passes.get(self._current_pass, [])
        art = render_ascii_preview(
            ch_list,
            self.report.channels,
            width=width,
            height=height,
            pass_name=self._current_pass,
            cryptomatte_manifests=self.report.cryptomatte_manifests,
        )
        preview.update(art)

        meta.update(self._prompt_lines(self._current_pass))

    def _prompt_lines(self, pass_name: str):
        from rich.text import Text

        prompts = _pass_prompts(pass_name, self.report.manifest, self.report.cryptomatte_names)
        # Match palette used by inspect_data cryptomatte preview.
        palette = [
            (230, 90, 90),
            (90, 180, 255),
            (120, 220, 120),
            (255, 200, 90),
            (200, 130, 255),
            (90, 230, 210),
        ]
        out = Text()
        out.append("Prompts", style="bold")
        out.append("  (gen_prompt / prompt from manifest)\n", style="dim")
        if not prompts:
            out.append("No prompts for this pass.", style="dim")
            return out

        for i, (name, prompt) in enumerate(prompts):
            text = " ".join(prompt.split())
            max_len = 180
            if len(text) > max_len:
                text = text[: max_len - 3].rstrip() + "..."
            r, g, b = palette[i % len(palette)]
            out.append("■ ", style=f"rgb({r},{g},{b})")
            out.append(f"{name}: ", style="bold")
            out.append(text)
            if i != len(prompts) - 1:
                out.append("\n")
        return out


def json_pretty(data: dict) -> str:
    import json
    return json.dumps(data, indent=2)


class VerifierApp(App):
    CSS = """
    #picker-layout {
        height: 1fr;
    }
    .picker-col {
        width: 1fr;
        border: round $accent;
        margin: 1;
        padding: 0 1;
    }
    .col-title, .section-title {
        text-style: bold;
        margin-top: 1;
    }
    #status-bar {
        height: 3;
        padding: 1 2;
        background: $panel;
    }
    #preview-layout {
        height: 1fr;
    }
    #pass-select-list {
        width: 32;
        min-width: 24;
        height: 1fr;
        margin-top: 1;
        border: round $accent;
    }
    #preview-pane {
        width: 1fr;
        height: 1fr;
    }
    #preview-meta {
        margin-top: 1;
        padding: 0 1;
        border: round $secondary;
        color: $text-muted;
        height: 6;
        min-height: 6;
        max-height: 6;
        overflow: auto;
    }
    #preview-box {
        width: 1fr;
        height: 1fr;
        margin-top: 1;
        padding: 0 1;
        border: round $primary;
        overflow: hidden;
    }
    #stage-output-dir {
        margin: 1 0;
        padding: 1;
        border: round $secondary;
    }
    #run-map-guided-stage {
        margin: 0 0 1 0;
        width: 32;
    }
    #stage-log {
        height: 1fr;
        min-height: 10;
        border: round $primary;
        padding: 0 1;
    }
    """

    def __init__(self, root_dir: Path) -> None:
        super().__init__()
        self.root_dir = root_dir

    def on_mount(self) -> None:
        self.push_screen(FilePickerScreen(self.root_dir))


def main() -> None:
    import sys
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    VerifierApp(target.resolve()).run()


if __name__ == "__main__":
    main()
