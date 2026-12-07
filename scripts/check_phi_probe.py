"""Execute the phi notebook and its saved-only path in separate fresh kernels."""

import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import nbformat
import torch
from nbclient import NotebookClient

from tbtrl.experiments.config import load_config
from tbtrl.models.dqn import FactorisedQNetwork

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix="tbtrl-phi-notebook-") as directory:
    work = Path(directory)
    source = work / "acquisition/basis-k4"
    source.mkdir(parents=True)
    config = load_config(root / "configs/tbtrl_gridworldmaze_dqn_followup.json")
    config.goals = config.goals[:2]
    config.seeds = [42]
    config.model.update(hidden_dim=8, rep_dim=4)
    (source / "manifest.json").write_text(json.dumps(dict(config=asdict(config))))
    model = FactorisedQNetwork(2, 4, **config.model)
    for task in range(2):
        checkpoint = source / f"seed_42/sequential/task_{task}/checkpoint.pt"
        checkpoint.parent.mkdir(parents=True)
        torch.save(
            dict(
                format_version=1,
                config=asdict(config),
                network=model.state_dict(),
                seed=42,
                task_id=task,
                mode="sequential",
            ),
            checkpoint,
        )
    kernel = work / "kernels/tbtrl-phi"
    kernel.mkdir(parents=True)
    (kernel / "kernel.json").write_text(
        json.dumps(
            dict(
                argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                display_name="Phi probe validation",
                language="python",
                env=dict(
                    PYTHONPATH=os.environ.get("PYTHONPATH", ""),
                    MPLBACKEND="Agg",
                    MPLCONFIGDIR=str(work / "mpl"),
                    IPYTHONDIR=str(work / "ipython"),
                ),
            )
        )
    )
    os.environ["JUPYTER_PATH"] = str(work) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(work / "runtime")
    path = root / "experiments/working/TBTRL_GridworldMaze_DQN_PhiProbe.ipynb"
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if "parameters" in cell.metadata.get("tags", []):
            cell.source += (
                f"\nSOURCE_ROOT = Path({str(work / 'acquisition')!r})"
                f"\nOUTPUT_ROOT = Path({str(work / 'runs')!r})\nSMOKE = True"
            )
    client = NotebookClient(
        notebook,
        timeout=180,
        kernel_name="tbtrl-phi",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    output = work / "runs/maze-dqn-phi-probe-v1/smoke"
    trials = list(output.glob("*/seed_*/after_*/goal_*.json"))
    assert len(trials) == 2
    assert len(list((output / "figures").glob("*.png"))) == 3
    assert (output / "figures/outcomes.csv").exists()
    original = {p: p.read_bytes() for p in trials + [output / "summary.json"]}
    for cell in notebook.cells:
        if "parameters" in cell.metadata.get("tags", []):
            # Deliberately invalid training inputs must not affect saved-only analysis.
            cell.source += (
                '\nRUN_EXPERIMENTS = False\nSEEDS = (999,)\nSOURCE_ROOT = Path("missing")'
            )
    client.execute()
    assert all(p.read_bytes() == value for p, value in original.items())
    print("Phi notebook passed: fresh-kernel fits, plots, saved-only reload and source isolation.")
