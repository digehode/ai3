from __future__ import annotations

from pathlib import Path

import numpy as np
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import (DataTable, Footer, Header, Label, ListItem,
                             ListView, Static, TabbedContent, TabPane)

from ai3.inspect_data import (InspectionReport, render_ascii_preview,
                              verify_pair)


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

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent():
            with TabPane("Validation & Passes", id="tab-overview"):
                yield Label("Validation Checks", classes="section-title")
                yield DataTable(id="checks-table")
                yield Label("Detected Passes & Channels", classes="section-title")
                yield DataTable(id="passes-table")
            with TabPane("Manifest & Regions", id="tab-manifest"):
                yield Static(id="manifest-view")
            with TabPane("Pass Preview", id="tab-preview"):
                yield ListView(id="pass-select-list")
                yield Static(id="preview-box")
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
            passes_tbl.add_row(pass_name, ", ".join(ch_names), stats)
            pass_list.append(ListItem(Label(f"{pass_name} ({len(ch_names)} ch)"), name=pass_name))

        manifest_text = (
            json_pretty(self.report.manifest)
            if self.report.manifest is not None
            else "No manifest loaded."
        )
        self.query_one("#manifest-view", Static).update(manifest_text)

        if self.report.passes:
            first_pass = sorted(self.report.passes.keys())[0]
            self._show_preview(first_pass)

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        if event.list_view.id == "pass-select-list" and event.item and event.item.name:
            self._show_preview(event.item.name)

    def _show_preview(self, pass_name: str) -> None:
        ch_list = self.report.passes.get(pass_name, [])
        art = render_ascii_preview(ch_list, self.report.channels)
        self.query_one("#preview-box", Static).update(art)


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
    #preview-box {
        margin-top: 1;
        padding: 1;
        border: round $primary;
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
