"""Empty startup, explicit loading and clearing previous calculation state."""

from pathlib import Path

import pytest
from pyticc_ui.app import PyTICCApp
from pyticc_ui.config import load_project, save_project
from pyticc_ui.schema import SYSTEMS, fields, new_project
from textual.widgets import Button, Input, ProgressBar, RichLog, Select, Static, TextArea


def test_empty_project_roundtrip(tmp_path):
    project = new_project()
    assert project.name == project.system == ""
    assert project.workspace is None
    assert all(value == "" for section in project.sections.values() for value in section.values())
    path = tmp_path / "empty.toml"
    save_project(project, path)
    restored = load_project(path)
    assert restored.to_dict() == project.to_dict()
    assert restored.workspace is None


@pytest.mark.parametrize("system", list(SYSTEMS))
def test_every_input_has_a_format_and_explanation_without_assigning_values(system):
    project = new_project(system)

    def check(step, side="X"):
        for field in fields(project, step, side):
            assert field.placeholder.strip(), (system, field.section, field.key, "format")
            assert field.hint.strip(), (system, field.section, field.key, "explanation")

    for loader in ("", "sources", "manifest", "python"):
        project.set("pes", "loader", loader)
        for representation in ("scalar", "diabatic", "lambda", "total"):
            project.set("pes", "representation", representation)
            check(0)
    for side, kind in zip(("X", "Y"), SYSTEMS[system].kinds, strict=True):
        if kind:
            check(1, side)
            assert project.get(f"monomer_{side}", "n_dvr") == ""
            assert project.get(f"monomer_{side}", "elements") == ""
    for approximation in ("", "exact", "cs", "nncc"):
        project.set("channels", "approx", approximation)
        check(2)
    check(3)
    for kind in ("", "total", "collision"):
        project.set("energy", "kind", kind)
        for source in ("", "values", "python", "file"):
            project.set("energy", "source", source)
            check(4)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_focusing_a_field_scrolls_its_explanation_into_view(size):
    app = PyTICCApp(new_project("A+BC_fine_structure"))
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        control = app.workspace_screen.query_one("#field-pes-workdir", Input)
        control.focus()
        await pilot.pause()
        assert control.value == ""
        assert control.placeholder == "Automatic: PES directory"
        hint = app.workspace_screen.query_one("#hint-pes-workdir", Static)
        assert "parm-3d.in" in str(hint.render())
        viewport = app.workspace_screen.query_one("#form").scrollable_content_region
        assert hint.region.y >= viewport.y
        assert hint.region.bottom <= viewport.bottom


@pytest.mark.asyncio
async def test_startup_does_not_prefill_or_launch_work(monkeypatch, tmp_path):
    import pyticc_ui.app as app_module

    monkeypatch.chdir(tmp_path)
    old_job = tmp_path / "old-task"
    old_job.mkdir()
    (old_job / "status.json").write_text('{"status": "complete"}')

    def unexpected_start(*args, **kwargs):
        raise AssertionError("Empty inputs must not launch a calculation")

    monkeypatch.setattr(app_module, "start_job", unexpected_start)
    app = PyTICCApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        assert all(control.value == "" for control in app.workspace_screen.query(Input))
        assert all(control.value is Select.NULL for control in app.workspace_screen.query(Select))
        assert app.job is None
        assert app.workspace_screen.query_one("#log", RichLog).lines == []
        assert app.workspace_screen.query_one("#report", TextArea).text == ""
        assert app.workspace_screen.query_one("#run-stage", Button).disabled
        await pilot.press("f5")
        await pilot.pause()
        assert app.job is None
        app.workspace_screen.query_one("#field-project-system", Select).value = "AB+CD"
        await pilot.pause()
        await pilot.click("#step-1")
        await pilot.pause()
        assert app.project.get("monomer_X", "elements") == ""
        assert app.project.get("monomer_X", "n_dvr") == ""
        assert app.workspace_screen.query_one("#field-monomer_X-masses_amu", Input).placeholder == "Automatic from selected elements"
        assert "same order as Ordered elements" in str(app.workspace_screen.query_one("#hint-monomer_X-masses_amu", Static).render())
        assert app.workspace_screen.query_one("#field-monomer_X-potential", Input).placeholder == "Automatic from PES"
        assert "isolated potential" in str(app.workspace_screen.query_one("#hint-monomer_X-potential", Static).render())
        assert app.workspace_screen.query_one("#field-monomer_X-energy_zero", Input).value == ""
        assert app.workspace_screen.query_one("#field-monomer_X-energy_zero", Input).placeholder == "Automatic (see below)"
        assert "v=0, j=0" in str(app.workspace_screen.query_one("#hint-monomer_X-energy_zero", Static).render())
        assert app.workspace_screen.query_one("#element-X-0", Select).value is Select.NULL
        assert app.workspace_screen.query_one("#element-X-1", Select).value is Select.NULL
        app.workspace_screen.query_one("#element-X-0", Select).value = "N"
        await pilot.pause()
        app.workspace_screen.query_one("#element-X-1", Select).value = "O"
        await pilot.pause()
        assert app.project.get("monomer_X", "elements") == "['N', 'O']"
        assert app.project.get("monomer_X", "masses_amu") == app.project.get("monomer_X", "potential") == ""
        await pilot.click("#step-2")
        await pilot.pause()
        for side in ("X", "Y"):
            assert app.workspace_screen.query_one(f"#field-channels-E_{side}_cut", Input).value == ""
            assert app.workspace_screen.query_one(f"#field-channels-E_{side}_cut", Input).placeholder == "Unlimited"
            assert "relative to this monomer's zero" in str(app.workspace_screen.query_one(f"#hint-channels-E_{side}_cut", Static).render())
        assert app.workspace_screen.query_one("#field-channels-K_cut", Input).placeholder == "All allowed K"
        await pilot.click("#step-4")
        await pilot.pause()
        assert app.project.get("energy", "values") == app.project.get("energy", "code") == ""


@pytest.mark.asyncio
async def test_open_then_new_clears_all_inputs_and_task_views():
    root = Path(__file__).resolve().parents[2]
    app = PyTICCApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.click("#open-project")
        await pilot.pause()
        app.screen.query_one("#picked-path", Input).value = str(root / "ui/examples/ArNO.toml")
        await pilot.click("#path-select")
        await pilot.pause()
        assert app.project.name == "Ar + NO (2Pi)"
        assert app.project.get("monomer_Y", "n_dvr") == "80"
        assert app.project.get("monomer_Y", "two_jmax") == "5"
        assert app.project.get("monomer_Y", "two_j_values") == ""
        assert app.project.get("monomer_Y", "energy_zero") == app.project.get("channels", "E_Y_cut") == ""
        assert app.project.get("energy", "values") == "[10.0, 14.0, 18.0, 22.0, 26.0, 30.0]"
        app.workspace_screen.query_one("#log", RichLog).write("Previous task output")
        app.workspace_screen.query_one("#report", TextArea).load_text("Previous S matrix")
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert app.project.source is None and app.project.workspace is None
        assert app.project.name == app.project.system == ""
        assert app.job is None
        assert all(value == "" for section in app.project.sections.values() for value in section.values())
        assert all(control.value == "" for control in app.workspace_screen.query(Input))
        assert all(control.value is Select.NULL for control in app.workspace_screen.query(Select))
        assert app.workspace_screen.query_one("#log", RichLog).lines == []
        assert app.workspace_screen.query_one("#report", TextArea).text == ""
        assert app.workspace_screen.query_one("#progress", ProgressBar).progress == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("system", list(SYSTEMS))
async def test_every_system_can_be_configured_from_blank_ui(system):
    app = PyTICCApp()
    async with app.run_test(size=(120, 40)) as pilot:
        app.workspace_screen.query_one("#field-project-system", Select).value = system
        await pilot.pause()
        assert app.project.system == system
        assert app.workspace_screen.query_one("#field-output-directory", Input).value == ""
        assert await pilot.click("#step-1")
        await pilot.pause()
        for side, kind in zip(("X", "Y"), SYSTEMS[system].kinds, strict=True):
            if kind is None:
                continue
            app.workspace_screen.query_one("#monomer-side", Select).value = side
            await pilot.pause()
            assert app.side == side
            assert app.project.get(f"monomer_{side}", "kind") == kind
            if kind in ("FS diatom", "HFS diatom"):
                assert app.workspace_screen.query_one(f"#field-monomer_{side}-two_jmax", Input).value == ""
                assert not app.workspace_screen.query(f"#field-monomer_{side}-two_j_values")
            elements = app.workspace_screen.query(".element-select")
            expected_count = 1 if kind in ("Atom", "FS atom") else 3 if kind in ("Triatom", "Delves") else 2
            assert len(elements) == expected_count
            assert all(control.value is Select.NULL for control in elements)
            app.workspace_screen.query_one(f"#element-{side}-0", Select).value = "H"
            await pilot.pause()
            app.workspace_screen.query_one("#monomer-view", Select).value = "levels"
            await pilot.pause()
            assert f"{side}:" in app.workspace_screen.query_one("#report", TextArea).text
            app.workspace_screen.query_one("#monomer-view", Select).value = "parameters"
            await pilot.pause()
            assert app.workspace_screen.query_one(f"#element-{side}-0", Select).value == "H"
        for step in (2, 3, 4, 5):
            assert await pilot.click(f"#step-{step}")
            await pilot.pause()
            assert app.step == step
            assert not app.workspace_screen.query("#field-output-directory")
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert await pilot.click("#small-step-0")
        await pilot.pause()
        assert app.step == 0
        await pilot.press("ctrl+n")
        await pilot.pause()
        assert app.project.system == ""
        assert all(control.value == "" for control in app.workspace_screen.query(Input))
