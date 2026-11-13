"""Small real PES fixtures for the optional frontend."""

import importlib.util
from pathlib import Path

import pytest

collect_ignore_glob = [] if importlib.util.find_spec("pyticc_ui") else ["test_*.py"]


@pytest.fixture
def visible_inputs():
    """Recreate a blank project using only controls exposed by the UI."""
    from pyticc_ui.schema import SYSTEMS, fields, new_project

    def copy_controls(configured):
        result = new_project(configured.system, configured.workspace)
        for step in range(5):
            for side in ("X", "Y") if step == 1 else ("X",):
                if step == 1 and SYSTEMS[configured.system].kinds[0 if side == "X" else 1] is None:
                    continue
                for definition in fields(configured, step, side):
                    result.set(definition.section, definition.key, configured.get(definition.section, definition.key))
        return result

    return copy_controls


@pytest.fixture
def completed_job(project, tmp_path):
    """Produce a real small scattering result for UI report/export interactions."""
    from pyticc_ui.config import write_json
    from pyticc_ui.jobs import Job
    from pyticc_ui.pipeline import run_project

    directory = tmp_path / "calculation"
    directory.mkdir()
    run_project(project, "all", directory, lambda *_: None)
    write_json(directory / "status.json", {"status": "complete"})
    return Job(directory)


@pytest.fixture
def project(tmp_path: Path):
    """Use a harmonic monomer and a finite anisotropic interaction."""
    from pyticc_ui.schema import default_project

    provider = tmp_path / "model.py"
    provider.write_text("""import numpy as np
from pyticc import PESWrapper

def make_pes():
    return PESWrapper(
        interaction=lambda R, q: 1e-5 * np.exp(-R) * (1 + 0.2 * np.cos(q[-1])),
        monomer_X=lambda r: 0.1 * (r - 1.4)**2,
        monomer_Y=lambda r: 0.12 * (r - 1.7)**2,
    )
""")
    value = default_project("AB+CD", tmp_path)
    value.sections["pes"].update(loader="python", factory="model.py:make_pes")
    for side in ("X", "Y"):
        value.sections[f"monomer_{side}"].update(r="(0.5, 3.0)", n_dvr="12", n_podvr="2", jmax="1")
    value.sections["channels"].update(exchange_parity_X="0", E_X_cut="1000", E_Y_cut="1000")
    value.sections["quadrature"] = {key: "3" for key in value.sections["quadrature"]}
    value.sections["grid"].update(boundaries="(3.0, 3.4)", half_steps="(0.1,)")
    value.sections["energy"].update(values="[300.0, 500.0]")
    value.sections["propagation"].update(device="cpu")
    return value
