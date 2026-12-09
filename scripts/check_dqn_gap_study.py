"""Execute training, audits and saved-only analysis in fresh notebook kernels."""

import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from tbtrl.experiments.config import load_config
from tbtrl.experiments.dqn_gap_study import GAP_CASES, configure_gap_study
from tbtrl.experiments.runner import run_experiment

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="tbtrl-gap-notebook-") as directory:
    work = Path(directory)
    source = work / "previous/basis-k4"
    base = load_config(root / "configs/tbtrl_gridworldmaze_dqn_followup.json")
    config = configure_gap_study(base, smoke=True)[GAP_CASES[0]]
    run_experiment(config, source, device="cpu", modes=("sequential",), verbose=False)
    originals = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    kernel = work / "kernels/tbtrl-gap"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(
        json.dumps(
            dict(
                argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                display_name="Gap study validation",
                language="python",
                env=dict(
                    PYTHONPATH=str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
                    MPLBACKEND="Agg",
                    MPLCONFIGDIR=str(work / "mpl"),
                    IPYTHONDIR=str(work / "ipython"),
                ),
            )
        )
    )
    os.environ["JUPYTER_PATH"] = str(work) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(work / "runtime")
    path = root / "experiments/working/TBTRL_GridworldMaze_DQN_GapRegularisation.ipynb"
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if "parameters" in cell.metadata.get("tags", []):
            cell.source += (
                f"\nSOURCE_ROOT = Path({str(work / 'previous')!r})"
                f"\nOUTPUT_ROOT = Path({str(work / 'runs')!r})"
                '\nSMOKE = True\nDEVICE = "cpu"\nAUDIT_DEVICE = "cpu"'
                '\nAUDIT_CASES = ("basis-k4",)'
            )
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="tbtrl-gap",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    output = work / "runs/maze-dqn-gap-sigreg-v1/smoke"
    summaries = list(output.glob("acquisition/*/summary.json"))
    assert len(summaries) == 4
    assert all(len(json.loads(p.read_text())) == 3 for p in summaries)
    assert len(list((output / "figures").rglob("*.png"))) == 3
    assert len(list((output / "audit-factorial").glob("*/seed_*/*.json"))) == 12
    assert (output / "figures/factorial/paired-contrasts.csv").exists()
    assert all(p.read_bytes() == content for p, content in originals.items())
    saved = {
        p: p.read_bytes() for p in output.rglob("*") if p.is_file() and "figures" not in p.parts
    }
    for cell in notebook.cells:
        if "parameters" in cell.metadata.get("tags", []):
            cell.source += (
                "\nRUN_EXPERIMENTS = False\nRUN_AUDIT = False"
                '\nSEEDS = [999]\nSOURCE_ROOT = Path("missing")\nGAP_ALPHA = -1'
            )
    client.execute()
    assert all(p.read_bytes() == content for p, content in saved.items())
    # Optional developer preview: executed validation notebook and exported figures.
    preview = os.environ.get("TBTRL_GAP_PREVIEW")
    if preview:
        import shutil

        target = Path(preview)
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(output / "figures", target / "figures", dirs_exist_ok=True)
        nbformat.write(notebook, target / "executed.ipynb")
    print(
        "Gap notebook passed: training, audits, figures, fresh saved-only kernel and source isolation."
    )
