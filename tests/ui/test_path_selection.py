"""Regressions for workspace-relative selection and retaining chosen PES paths."""

from pathlib import Path

import pytest
from pyticc_ui.app import PyTICCApp
from pyticc_ui.config import literal, load_project
from pyticc_ui.dialogs import PathPicker
from textual.widgets import DirectoryTree, Input, Select, Static


async def _browse(app, pilot, key):
    """Bring a field and its help into view before clicking the picker."""
    app.workspace_screen.query_one(f"#field-pes-{key}", Input).focus()
    await pilot.pause()
    assert await pilot.click(f"#browse-pes-{key}")


@pytest.mark.asyncio
async def test_pes_picker_resolves_workspace_paths_and_keeps_selection(project, tmp_path, monkeypatch):
    pes = tmp_path / "ArNO" / "pes"
    pes.mkdir(parents=True)
    manifest = pes / "pes.toml"
    manifest.write_text('sources = ["arnopes.f"]\nwrapper = "pyticc_lambda_wrapper.f90"\n')
    wrapper = pes / "pyticc_lambda_wrapper.f90"
    wrapper.touch()
    launch_directory = tmp_path / "launcher"
    launch_directory.mkdir()
    monkeypatch.chdir(launch_directory)
    project.sections["pes"].update(loader="manifest", directory="missing-old-directory")
    app = PyTICCApp(project)
    async with app.run_test(size=(120, 40)) as pilot:
        await _browse(app, pilot, "directory")
        await pilot.pause()
        assert isinstance(app.screen, PathPicker)
        assert app.screen.base == project.workspace
        entries = [node.data.path for node in app.screen.query_one(DirectoryTree).root.children]
        assert pes.parent in entries
        assert all(path.is_dir() for path in entries)
        app.screen.query_one("#picked-path", Input).value = str(wrapper)
        await pilot.click("#path-select")
        await pilot.pause(0.25)
        assert isinstance(app.screen, PathPicker)
        assert "This path is a file" in str(app.screen.query_one("#path-error", Static).render())
        assert app.screen.query_one("#path-error", Static).display
        assert app.project.get("pes", "directory") == "missing-old-directory"
        app.screen.query_one("#picked-path", Input).value = "ArNO/pes"
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.project.get("pes", "directory") == str(pes)
        assert app.workspace_screen.query_one("#field-pes-directory", Input).value == str(pes)
        await _browse(app, pilot, "manifest")
        await pilot.pause()
        assert app.screen.base == pes
        entries = [node.data.path for node in app.screen.query_one(DirectoryTree).root.children]
        assert manifest in entries
        assert wrapper in entries
        app.screen.query_one("#picked-path", Input).value = "pes.toml"
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.project.get("pes", "manifest") == str(manifest)
        app.project.source = tmp_path / "saved.toml"
        app.action_save()
        await pilot.pause()
        saved = load_project(app.project.source)
        assert saved.get("pes", "directory") == str(pes)
        assert saved.get("pes", "manifest") == str(manifest)


def test_arno_project_paths_are_independent_of_launch_directory(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(tmp_path)
    project = load_project(root / "ui/examples/ArNO.toml")
    assert project.workspace == root / "example/ArNO_3D_2Pi"
    directory = project.path(project.get("pes", "directory"))
    assert (directory / project.get("pes", "manifest")).is_file()
    assert (directory / project.get("pes", "workdir") / "parm-3d.in").is_file()
    assert project.path(project.get("monomer_Y", "constants")).is_file()


@pytest.mark.asyncio
async def test_add_sources_and_wrapper_to_blank_project(tmp_path):
    pes = tmp_path / "pes"
    pes.mkdir()
    sources = [pes / "arnopes.f", pes / "additional.f90"]
    wrapper = pes / "pyticc_lambda_wrapper.f90"
    for path in [*sources, wrapper]:
        path.touch()
    app = PyTICCApp()
    async with app.run_test(size=(120, 40)) as pilot:
        app.workspace_screen.query_one("#field-project-system", Select).value = "A+BC_fine_structure"
        await pilot.pause()
        app.workspace_screen.query_one("#field-pes-loader", Select).value = "sources"
        await pilot.pause()
        app.workspace_screen.query_one("#field-project-workspace", Input).value = str(tmp_path)
        app.workspace_screen.query_one("#field-pes-directory", Input).value = "pes"
        await pilot.pause()
        assert app.project.get("pes", "sources") == ""
        for index, path in enumerate(sources, 1):
            await _browse(app, pilot, "sources")
            await pilot.pause()
            assert isinstance(app.screen, PathPicker)
            assert app.screen.base == pes
            app.screen.query_one("#picked-path", Input).value = path.name
            await pilot.click("#path-select")
            await pilot.pause()
            assert app.screen is app.workspace_screen
            assert literal(app.project.get("pes", "sources")) == [str(source) for source in sources[:index]]
            assert app.workspace_screen.query_one("#field-pes-sources", Input).value == app.project.get("pes", "sources")
        await _browse(app, pilot, "wrapper")
        await pilot.pause()
        app.screen.query_one("#picked-path", Input).value = wrapper.name
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.project.get("pes", "wrapper") == str(wrapper)
        assert literal(app.project.get("pes", "sources")) == [str(source) for source in sources]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["['arnopes.f'", "'arnopes.f'", "[42]"])
async def test_invalid_source_list_shows_error_without_crashing(project, tmp_path, invalid, monkeypatch):
    source = tmp_path / "arnopes.f"
    source.touch()
    project.sections["pes"].update(loader="sources", directory=str(tmp_path), sources=invalid)
    app = PyTICCApp(project)
    notifications = []
    monkeypatch.setattr(app, "notify", lambda message, **kwargs: notifications.append((message, kwargs)))
    async with app.run_test(size=(120, 40)) as pilot:
        await _browse(app, pilot, "sources")
        await pilot.pause()
        app.screen.query_one("#picked-path", Input).value = source.name
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.screen is app.workspace_screen
        assert app.project.get("pes", "sources") == invalid
        assert app.workspace_screen.query_one("#field-pes-sources", Input).value == invalid
        assert notifications[-1][1]["severity"] == "error"
        assert notifications[-1][1]["title"] == "Fortran source files"
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert app.project.system == ""
