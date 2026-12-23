"""The notebooks are valid, readable, and run from top to bottom."""

import ast
import json
import re
import subprocess
import sys

import nbformat
import pytest
import torch
from conftest import ROOT

NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_is_clean(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        # A lost backslash turns "\approx" into a control character plus "pprox".
        assert not re.search(r"[\x00-\x08\x0b-\x1f]", cell.source), f"broken escape in {cell.id}"
        if cell.cell_type == "code":
            ast.parse(cell.source)
            assert not cell.outputs, f"{cell.id} has saved outputs; clear them before committing"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_setup_forgets_code_that_was_loaded_before(path):
    """A Colab session that is still open must not go on with an older version of the code."""
    setup = next(cell.source for cell in nbformat.read(path, as_version=4).cells if cell.id == "setup")
    before = "import sys, types\nsys.modules['src.old_code'] = types.ModuleType('src.old_code')\n"
    after = "\nassert 'src.old_code' not in sys.modules\nimport src.part_data"
    done = subprocess.run(
        [sys.executable, "-c", before + setup + after], cwd=ROOT, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


@pytest.fixture(scope="module")
def model_folder(tiny_qwen, tokenizer, tmp_path_factory):
    """A tiny Qwen3.5 on disk, with a lens file in the format of the Hugging Face Hub."""
    folder = tmp_path_factory.mktemp("model")
    tiny_qwen.hf_model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    layers = range(tiny_qwen.n_layers - 1)
    torch.save(
        {
            "J": {layer: torch.eye(tiny_qwen.d_model).half() for layer in layers},
            "source_layers": list(layers),
            "d_model": tiny_qwen.d_model,
            "n_prompts": 1,
            "provenance": {"capture_point": "block_output"},
        },
        folder / "lens.pt",
    )
    return folder


def run_notebook(name, changes, results):
    """Execute a notebook with a few settings changed, from the repository folder."""
    from nbclient import NotebookClient

    notebook = nbformat.read(ROOT / "notebooks" / f"{name}.ipynb", as_version=4)
    place = next(i for i, cell in enumerate(notebook.cells) if cell.id == "settings")
    changes = {**changes, "results_dir": str(results)}
    override = f"import json\nCONFIG.update(json.loads({json.dumps(changes)!r}))"
    notebook.cells.insert(place + 1, nbformat.v4.new_code_cell(override))
    NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(ROOT)}}).execute()
    return notebook


@pytest.mark.slow
def test_notebook_01_runs(model_folder, tmp_path):
    changes = {
        "model_id": str(model_folder),
        "sample": {
            "n_chains_per_depth": 2,
            "chain_depths": [4, 5, 6, 7],
            "n_stars_per_bin_label": 2,
            "max_star_depth": 8,
        },
        "n_check_puzzles": 2,
        "tuned_lens_ranks": {"bias_only": 0, "tuned": 4},
        "tuned_lens": {"n_calib": 4, "n_val": 2, "tokens_per_prompt": 8, "epochs": 1},
    }
    run_notebook("01_logit_lens", changes, tmp_path)
    saved = {path.name for path in (tmp_path / "01_logit_lens" / "pilot").iterdir()}
    assert {"per_layer_plain.csv", "summary.csv", "run_info.json", "tuned_lens_rank_0.pt"} <= saved
    assert sum(name.endswith(".png") for name in saved) == 11


def test_the_full_run_uses_other_families_than_the_pilot():
    """The pilot suggested what to test, so it must not be part of the test."""
    notebook = nbformat.read(ROOT / "notebooks" / "02_depth_sweep.ipynb", as_version=4)
    settings = next(cell.source for cell in notebook.cells if cell.id == "settings")
    seeds = []
    for mode in ("pilot", "full"):
        values = {}
        exec(settings.replace('RUN_MODE = "pilot"', f'RUN_MODE = "{mode}"'), values)
        seeds.append(values["CONFIG"]["seed"])
    assert seeds[0] != seeds[1]


@pytest.mark.slow
def test_notebook_02_runs(model_folder, tmp_path):
    lens = str(model_folder / "lens.pt")
    changes = {
        "model_id": str(model_folder),
        "n_families": 4,
        "lens_files": {"J": lens, "J++": lens},
        "free_families": 1,
        "free_max_new_tokens": 3,
    }
    notebook = run_notebook("02_depth_sweep", changes, tmp_path)
    folder = tmp_path / "02_depth_sweep" / "pilot"
    saved = {path.name for path in folder.iterdir()}
    assert {"families.csv", "answers.csv", "readings.npz", "readings_answer.npz"} <= saved
    assert {
        "story_weight.csv",
        "remark_control.csv",
        "control_by_position.csv",
        "position_checks.csv",
        "accusation_by_layer.csv",
        "steps_by_layer.csv",
    } <= saved
    assert {"free_answers.csv", "run_info.json"} <= saved
    assert sum(name.endswith(".png") for name in saved) == 8
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    assert info["result"] in {"habit", "mention", "discount", "counting", "one hop", "multi-step"}
    assert "NEXT" in info["verdict"]
    printed = "".join(
        o.get("text", "") for cell in notebook.cells if cell.cell_type == "code" for o in cell.outputs
    )
    assert "This is a PILOT run with 12 families" in printed and "This was only the PILOT" in printed
