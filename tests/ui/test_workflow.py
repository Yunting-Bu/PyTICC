"""Regression tests for native input, job artifacts and offline analysis."""

import asyncio
import csv
import tomllib
from pathlib import Path

import numpy as np
import pytest
from pyticc_ui.analysis import analysis_fields, analyze, state_options
from pyticc_ui.app import PyTICCApp
from pyticc_ui.config import load_project, read_toml, save_project
from pyticc_ui.jobs import recent_jobs, start_job
from pyticc_ui.native import edited_input, examples
from pyticc_ui.schema import fields
from textual.widgets import Input, Select, TextArea

import pyticc as ticc


@pytest.mark.parametrize("name", examples())
def test_example_roundtrip(name: str, tmp_path: Path) -> None:
    """Every editable example retains its full input and relative-path base."""
    path = examples()[name]
    original = read_toml(path)
    project = load_project(path.parents[1])
    for step in range(5):
        fields(project, step)
    assert edited_input(project) == original
    save_project(project, tmp_path / "copy.toml")
    copy = load_project(tmp_path / "copy.toml")
    assert copy.base_dir == path.parent
    assert edited_input(copy) == original


def test_plugin_edit() -> None:
    """An edit nested in a plugin table is isolated from the rest of the input."""
    project = load_project(examples()["custom_tensor"])
    item = next(f for f in fields(project, 1) if f.label == "p_D")
    project.set(item.section, item.key, "1.25")
    expected = read_toml(examples()["custom_tensor"])
    expected["spin"]["diatom"]["plugins"][0]["parameters"]["p_D"] = 1.25
    assert edited_input(project) == expected
    project.set(item.section, item.key, "oops")
    with pytest.raises(ValueError, match="p_D"):
        edited_input(project)


def test_staged(project, completed_job) -> None:
    """Grid cache and matrix archive are interoperable with the current core."""
    archive = completed_job.directory / "smatrix.ptsm"
    data = ticc.postprocess.load_smatrix(archive)
    assert data[0].Smat[0].size
    assert completed_job.artifacts()["channels"]
    grid = next(project.path(project.get("grid", "directory")).glob("*.ptg"))
    assert len(ticc.load_potential_grid(grid).radial_points) > 1


def test_observables(completed_job, tmp_path: Path) -> None:
    """Check state labels, coordinates and values across all supported observables."""
    path = completed_job.directory / "smatrix.ptsm"
    project = load_project(path)
    initial = state_options(path)[0][1]
    project.set("analysis", "initial", initial)
    data = ticc.postprocess.load_smatrix(path)
    pp = ticc.postprocess
    selected = tomllib.loads(f"state = {{ {initial} }}")["state"]
    ics = pp.ics(data, initial=selected, unit="A2")
    for name, reference in (
        ("Probability", pp.probability(data, initial=selected)),
        ("ICS", ics),
        ("DCS", pp.dcs(data, initial=selected, theta=np.linspace(0, np.pi, 181), unit="A2/sr")),
        ("Collision rate", pp.collision_rate(ics)),
        ("Thermal rate", pp.rate(ics, temperatures=[1, 10, 100, 300])),
    ):
        project.set("analysis", "quantity", name)
        analysis_fields(project)
        out = tmp_path / name
        out.mkdir()
        analyze(project, out)
        with (out / "observable.csv").open() as stream:
            headers, *rows = csv.reader(stream)
        assert headers[0] == "initial"
        np.testing.assert_array_equal([float(row[-1]) for row in rows], reference.values.ravel())


def test_native_worker(tmp_path: Path) -> None:
    """Compare archived S matrices with a direct calculation of the same input."""
    source = examples()["CaHe_3P"]
    project = load_project(source)
    project.set("output", "directory", str(tmp_path))
    job = start_job(project)
    assert job.process.wait(timeout=60) == 0, (job.directory / "run.log").read_text()
    assert job.status()["status"] == "complete"
    assert job.events() and not job.events()
    assert recent_jobs(project)[0].directory == job.directory
    archive = job.directory / "smatrix.ptsm"
    reference = ticc.run(source)
    np.testing.assert_allclose(ticc.postprocess.load_smatrix(archive)[0].Smat, reference.Smat, rtol=1e-12, atol=1e-14)
    project.set("analysis", "archive", str(archive))
    project.set("analysis", "initial", state_options(archive)[0][1])
    analysis_fields(project)
    job = start_job(project, "analysis")
    assert job.process.wait(timeout=60) == 0, (job.directory / "run.log").read_text()
    assert job.artifacts()["reports"]["Probability"] == "observable.csv"


def test_terminal(completed_job) -> None:
    """Navigate native forms, switch to an offline archive, and pick a state."""

    async def exercise() -> None:
        app = PyTICCApp(load_project(examples()["H2HF_electric"]))
        async with app.run_test(size=(80, 26)) as pilot:
            await pilot.press("alt+3")
            await pilot.pause()
            assert app.step == 2
            identifier = next(k for k, f in app._fields.items() if f.label == "strength_kv_cm")
            app.query_one(f"#{identifier}", Input).value = "13.25"
            await pilot.click("#edit-input")
            await pilot.pause()
            assert tomllib.loads(app.screen.query_one("#input-code", TextArea).text)["electric"]["strength_kv_cm"] == 13.25
            await pilot.click("#apply-input")
            await pilot.pause()
            await app.replace_project(load_project(completed_job.directory / "smatrix.ptsm"))
            await pilot.pause()
            await pilot.click("#states")
            await pilot.pause()
            select = app.screen.query_one("#state-initial", Select)
            select.value = state_options(completed_job.directory / "smatrix.ptsm")[0][1]
            await pilot.click("#use-states")
            await pilot.pause()
            assert app.project.get("analysis", "initial") == select.value
            app.query_one("#field-analysis-quantity", Select).value = "Thermal rate"
            await pilot.pause()
            assert app.query_one("#field-analysis-temperatures", Input).value
            await pilot.click("#analyze")
            await pilot.pause()
            assert app.job is not None
            assert await asyncio.to_thread(app.job.process.wait, timeout=30) == 0
            await app.poll_job()
            await pilot.pause()
            assert app.step == 5
            assert "temperature_K" in app.query_one("#report", TextArea).text

    asyncio.run(exercise())


def test_field_scan(project, tmp_path: Path) -> None:
    """A two-field calculation preserves field labels through filtering and CSV export."""
    from pyticc_ui.config import write_toml
    from pyticc_ui.pipeline import run_project

    path = examples()["ArHF_electric"]
    data = read_toml(path)
    model = tmp_path / "model.py"
    with model.open("a") as stream:
        stream.write("\npes = make_pes()\n")
    data["pes"] = {"loader": "python", "path": "model.py"}
    data["electric"] = {"strength_kv_cm": 0.0, "response_csv": str(path.parent / "HF_ele.csv")}
    data["basis"].update(r=[1.2, 2.4], n_dvr=12, n_podvr=2)
    data["spin"]["diatom"]["two_jmax"] = 2
    data["quadrature"]["n_theta"] = 4
    data["potential_grid"].update(radial_boundaries=[4.0, 4.4], radial_half_steps=[0.1])
    data["propagation"]["device"] = "cpu"
    data["lmax"] = 1
    source = tmp_path / "input.toml"
    write_toml(source, data)
    out = tmp_path / "scan"
    out.mkdir()
    scan = load_project(source)
    strength = next(field for field in fields(scan, 2) if field.label == "strength_kv_cm")
    scan.set(strength.section, strength.key, "[0.0, 5.0]")
    artifacts = run_project(scan, "all", out, lambda *_: None)
    assert "Field scan" in artifacts["reports"]
    archive = out / "smatrix.ptsm"
    selected = load_project(archive)
    analysis_fields(selected)
    selected.set("analysis", "initial", state_options(archive)[0][1])
    selected.set("analysis", "field_range", "[4, 6]")
    analyze(selected, tmp_path)
    with (tmp_path / "observable.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    np.testing.assert_allclose([float(row["field_kV_cm"]) for row in rows], 5.0)


@pytest.mark.parametrize("approx", ["cs", "nncc"])
def test_coupled_states(project, tmp_path: Path, approx: str) -> None:
    """K blocks remain individually viewable and archived."""
    from pyticc_ui.pipeline import run_project

    project.set("channels", "approx", approx)
    project.set("channels", "J", "1")
    project.set("channels", "system_parity", "-1")
    artifacts = run_project(project, "all", tmp_path, lambda *_: None)
    assert "K blocks" in artifacts["reports"]
    data = ticc.postprocess.load_smatrix(tmp_path / "smatrix.ptsm")
    assert len(data[0].k_blocks) == len([label for label in artifacts["reports"] if label.startswith("S matrix")])


@pytest.mark.parametrize("system", ["hyperfine", "A+BC_electric"])
def test_staged_spin_propagation(system: str, project, tmp_path: Path) -> None:
    """Exercise the staged spin and field adapters with a tiny model."""
    from pyticc_ui.pipeline import run_project
    from pyticc_ui.schema import default_project

    model = default_project(system, tmp_path)
    for section in ("pes", "grid", "energy"):
        model.sections[section] = project.sections[section]
    model.sections["quadrature"] = dict.fromkeys(model.sections["quadrature"], "3")
    if system == "hyperfine":
        constants = Path(__file__).resolve().parents[1] / "data/hyperfine"
        for side in ("X", "Y"):
            model.sections[f"monomer_{side}"].update(
                n_dvr="12",
                n_podvr="2",
                two_jmax="1",
                two_f_values="[1]",
                constants=str(constants / "no_fine_structure.csv"),
                hfs_constants=str(constants / "no_hyperfine.csv"),
            )
    else:
        response = examples()["ArHF_electric"].parent / "HF_ele.csv"
        model.sections["monomer_Y"].update(
            n_dvr="12", n_podvr="2", two_jmax="2", r="(1.2,2.4)", constants="{'B': 20.559}", response=str(response), electric_strength="1e-5"
        )
        model.set("channels", "lmax", "1")
    run_project(model, "all", tmp_path, lambda *_: None)
    assert ticc.postprocess.load_smatrix(tmp_path / "smatrix.ptsm")[0].Smat[0].size


def test_native_energy_preview(tmp_path: Path) -> None:
    """Freeze generated collision energies in the native input without rewriting its source."""

    async def exercise() -> None:
        project = load_project(examples()["ArHD_approx"])
        app = PyTICCApp(project)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.click("#step-4")
            await pilot.pause()
            await pilot.click("#edit-energies")
            await pilot.pause()
            editor = app.screen
            editor.query_one("#energy-code", TextArea).load_text("np.linspace(1, 3, 3)")
            await editor.apply_grid()
            await pilot.pause()
            save_project(project, tmp_path / "edited.toml")
            saved = load_project(tmp_path / "edited.toml")
            assert saved.native["collision_energies_cm"] == [1, 2, 3]
            assert saved.get("generator", "collision_energies_cm") == "np.linspace(1, 3, 3)"

    asyncio.run(exercise())
