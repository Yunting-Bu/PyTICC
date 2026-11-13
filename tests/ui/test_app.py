"""Headless terminal interactions using the same mouse events as an SSH TUI."""

import asyncio
import json

import numpy as np
import pytest
from pyticc_ui.app import PyTICCApp
from pyticc_ui.dialogs import PathPicker
from pyticc_ui.energy import generate_values
from pyticc_ui.energy_editor import EnergyEditor
from textual.widgets import Button, DirectoryTree, Input, Select, Static, TextArea


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_editing_retains_focus_scroll_and_other_inputs(project, tmp_path, size):
    app = PyTICCApp(project)
    async with app.run_test(size=size) as pilot:
        prefix = "small-step" if size[0] < 90 else "step"
        await pilot.click(f"#{prefix}-1")
        await pilot.pause()
        form = app.workspace_screen.query_one("#form")
        radial = app.workspace_screen.query_one("#field-monomer_X-n_dvr", Input)
        radial.value, radial.cursor_position = "1234", 2
        first = app.workspace_screen.query_one("#element-X-0", Select)
        second = app.workspace_screen.query_one("#element-X-1", Select)
        side = app.workspace_screen.query_one("#monomer-side", Select)
        first.focus()
        await pilot.pause()
        offset = form.scroll_y
        first.value = "N"
        await pilot.pause()
        assert app.workspace_screen.query_one("#element-X-0") is first and app.focused is first
        assert app.workspace_screen.query_one("#monomer-side") is side
        assert app.workspace_screen.query_one("#field-monomer_X-n_dvr") is radial
        assert radial.cursor_position == 2 and form.scroll_y == offset
        second.value = "O"
        await pilot.pause()
        assert app.project.get("monomer_X", "elements") == "['N', 'O']"
        assert "NO" in str(app.workspace_screen.query_one("#form-notes", Static).render())
        radial.focus()
        await pilot.pause()
        radial.cursor_position = 2
        await pilot.pause()
        offset = form.scroll_y
        app.project.source = tmp_path / "saved.toml"
        await pilot.press("ctrl+s")
        await pilot.pause()
        assert app.focused is radial and radial.cursor_position == 2
        assert form.scroll_y == offset
        await pilot.click(f"#{prefix}-2")
        await pilot.pause()
        total_j = app.workspace_screen.query_one("#field-channels-J", Input)
        approximation = app.workspace_screen.query_one("#field-channels-approx", Select)
        approximation.focus()
        await pilot.pause()
        offset = form.scroll_y
        approximation.value = "nncc"
        await pilot.pause()
        assert app.workspace_screen.query_one("#field-channels-J") is total_j
        assert app.workspace_screen.query_one("#field-channels-approx") is approximation and app.focused is approximation
        assert app.workspace_screen.query("#field-channels-K_delta")
        assert form.scroll_y == offset
        approximation.value = "exact"
        await pilot.pause()
        assert not app.workspace_screen.query("#field-channels-K_delta")
        assert app.focused is approximation
        await pilot.click(f"#{prefix}-4")
        await pilot.pause()
        source = app.workspace_screen.query_one("#field-energy-source", Select)
        source.focus()
        await pilot.pause()
        source.value = "file"
        await pilot.pause()
        assert app.focused is source and app.workspace_screen.query_one("#field-energy-source") is source
        assert app.workspace_screen.query("#field-energy-file")
        assert not app.workspace_screen.query("#field-energy-values")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_smatrix_export_preserves_arrays_and_handles_folders_and_existing_metadata(project, completed_job, tmp_path, monkeypatch, size):
    app = PyTICCApp(project)
    app.job = completed_job
    notifications = []
    monkeypatch.setattr(app, "notify", lambda message, **kwargs: notifications.append((message, kwargs)))
    archive = completed_job.directory / "smatrix.npz"
    metadata = completed_job.directory / "result.json"
    original_archive, original_metadata = archive.read_bytes(), metadata.read_bytes()
    folder = tmp_path / "exported"
    folder.mkdir()
    async with app.run_test(size=size) as pilot:
        await pilot.click("#small-step-5" if size[0] < 90 else "#step-5")
        await pilot.pause()
        for chosen, destination in (
            (folder, folder / "smatrix.npz"),
            (tmp_path / "custom", tmp_path / "custom.npz"),
            (completed_job.directory / "result.npz", completed_job.directory / "result.npz"),
            (archive, archive),
        ):
            await pilot.pause(0.25)
            assert await pilot.click("#export-matrices")
            await pilot.pause()
            assert isinstance(app.screen, PathPicker)
            if chosen == folder:
                tree = app.screen.query_one(DirectoryTree)
                node = next(node for node in tree.root.children if node.data.path == folder)
                tree.scroll_to_node(node, animate=False)
                await pilot.pause()
                assert await pilot.click(tree, offset=(12, node.line - int(tree.scroll_y)))
                await pilot.pause()
                assert app.screen.query_one("#picked-path", Input).value == str(folder)
            else:
                app.screen.query_one("#picked-path", Input).value = str(chosen)
            assert await pilot.click("#path-select")
            await pilot.pause()
            assert app.screen is app.workspace_screen
            assert destination.read_bytes() == original_archive
            assert destination.with_suffix(".json").read_bytes() == original_metadata
            assert str(destination) in notifications[-1][0]
            assert notifications[-1][1].get("severity") != "error"
        with np.load(folder / "smatrix.npz", allow_pickle=False) as data:
            for matrix in json.loads(original_metadata)["matrices"]:
                assert data[matrix["key"]].shape == tuple(matrix["shape"])
                assert data[matrix["key"]].dtype.kind == "c"
        await pilot.pause(0.25)
        await pilot.click("#export-matrices")
        await pilot.pause()
        app.screen.query_one("#picked-path", Input).value = str(tmp_path / "mislabelled.txt")
        await pilot.click("#path-select")
        await pilot.pause()
        assert isinstance(app.screen, PathPicker)
        assert ".npz" in str(app.screen.query_one("#path-error", Static).render())
        assert app.screen.query_one("#path-error", Static).display
        assert not (tmp_path / "mislabelled.txt").exists()
        await pilot.press("escape")
        await pilot.click("#export-report")
        await pilot.pause()
        app.screen.query_one("#picked-path", Input).value = str(folder)
        await pilot.click("#path-select")
        await pilot.pause()
        assert (folder / "smatrix.txt").read_bytes() == (completed_job.directory / "smatrix.txt").read_bytes()


@pytest.mark.asyncio
async def test_incomplete_smatrix_export_reports_missing_metadata(project, completed_job, monkeypatch):
    (completed_job.directory / "result.json").unlink()
    app = PyTICCApp(project)
    app.job = completed_job
    notifications = []
    monkeypatch.setattr(app, "notify", lambda message, **kwargs: notifications.append(message))
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.click("#step-5")
        await pilot.pause()
        await pilot.click("#export-matrices")
        await pilot.pause()
        assert app.screen is app.workspace_screen
        assert "metadata is missing: result.json" in notifications[-1]


@pytest.mark.asyncio
async def test_mouse_monomers_file_picker_and_python_preview(project, tmp_path):
    app = PyTICCApp(project)
    async with app.run_test(size=(120, 40)) as pilot:
        results = tmp_path / "selected-results"
        app.query_one("#field-output-directory", Input).value = str(results)
        await pilot.pause()
        assert await pilot.click("#step-1")
        await pilot.pause()
        app.query_one("#field-monomer_X-n_dvr", Input).value = "16"
        app.query_one("#monomer-side", Select).value = "Y"
        await pilot.pause()
        assert app.side == "Y"
        assert app.query_one("#field-monomer_Y-n_dvr", Input).value == "12"
        app.query_one("#monomer-side", Select).value = "X"
        await pilot.pause()
        assert app.query_one("#field-monomer_X-n_dvr", Input).value == "16"
        await pilot.click("#step-0")
        await pilot.click("#browse-project-workspace")
        await pilot.pause()
        assert isinstance(app.screen, PathPicker)
        app.screen.query_one("#picked-path", Input).value = str(tmp_path)
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.project.workspace == tmp_path
        await pilot.click("#step-4")
        await pilot.click("#edit-energies")
        await pilot.pause()
        editor = app.screen
        assert isinstance(editor, EnergyEditor)
        editor.query_one("#energy-code", TextArea).load_text("energies = np.geomspace(1e-4, 10, 30)")
        assert await pilot.click("#energy-preview")
        for _ in range(100):
            await asyncio.sleep(0.05)
            if editor.preview_code:
                break
        assert editor.preview_data["count"] == 30
        assert await pilot.click("#energy-apply")
        await pilot.pause()
        np.testing.assert_array_equal(generate_values(app.project), np.geomspace(1e-4, 10, 30))
        assert app.project.path(app.project.get("energy", "frozen_file")).is_relative_to(results / ".energy-grids")
        assert not app.workspace_screen.query("#field-output-directory")
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert app.query_one("#small-navigation").display
        assert await pilot.click("#small-step-2")
        assert app.step == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("system", ["AB+CD", "A+BC"])
async def test_setup_then_monomers_runs_without_visiting_later_pages(project, tmp_path, visible_inputs, system):
    from pyticc_ui.schema import monomer_defaults

    project.system = system
    if system == "A+BC":
        project.sections["monomer_X"] = monomer_defaults("Atom", "X")
        project.sections["quadrature"] = {"n_theta": "3"}
    project.set("output", "directory", "")
    for section in ("channels", "quadrature", "grid", "energy", "propagation"):
        project.sections[section] = dict.fromkeys(project.sections[section], "")
    project = visible_inputs(project)
    project.set("pes", "kwargs", "")
    project.sections["monomer_Y"].update(reuse_X="", extra="")
    results = tmp_path / "results"
    results.mkdir()
    app = PyTICCApp(project)
    async with app.run_test(size=(120, 40)) as pilot:
        assert app.workspace_screen.query_one("#run-stage", Button).label.plain == "Next: Monomers"
        await pilot.click("#run-stage")
        await pilot.pause(0.25)
        assert app.step == 0 and app.job is None
        await pilot.click("#browse-output-directory")
        await pilot.pause()
        assert isinstance(app.screen, PathPicker)
        app.screen.query_one("#picked-path", Input).value = "results"
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.project.get("output", "directory") == str(results)
        await pilot.click("#run-stage")
        await pilot.pause(0.25)
        assert app.step == 1 and app.job is None
        await pilot.click("#run-stage")
        for _ in range(200):
            await asyncio.sleep(0.05)
            if app.job and app.job.status().get("status") in ("complete", "failed"):
                break
        assert app.job.status()["status"] == "complete", (app.job.directory / "run.log").read_text()
        assert app.job.directory.parent == results
        assert (app.job.directory / "levels_X.txt").is_file()
        assert (app.job.directory / "levels_Y.txt").is_file()


@pytest.mark.asyncio
async def test_terminal_run_displays_real_reports(project):
    app = PyTICCApp(project)
    async with app.run_test(size=(140, 42)) as pilot:
        await pilot.click("#step-4")
        await pilot.click("#run-stage")
        for _ in range(200):
            await asyncio.sleep(0.05)
            if app.job and app.job.status().get("status") in ("complete", "failed"):
                break
        assert app.job.status()["status"] == "complete", (app.job.directory / "run.log").read_text()
        await pilot.click("#step-5")
        await pilot.pause()
        text = app.query_one("#report", TextArea).text
        assert "v_X'" in text and "j_Y'" in text and "Im(S)" in text
        await pilot.click("#step-1")
        app.query_one("#monomer-view", Select).value = "levels"
        await pilot.pause()
        app.query_one("#monomer-side", Select).value = "Y"
        await pilot.pause()
        assert "Monomer Y: HF (CD)" in app.query_one("#report", TextArea).text
        await pilot.click("#step-4")
        await pilot.click("#edit-energies")
        await asyncio.sleep(0.8)
        assert isinstance(app.screen, EnergyEditor)
        await pilot.press("escape")
