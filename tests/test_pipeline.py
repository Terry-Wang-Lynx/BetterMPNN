"""Integration & regression tests for Trainer, Sampler, structure parsing, plotting, CLI, and scripts."""

import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from bettermpnn.config import Config
from bettermpnn.environment.alphafold3 import SeedResult
from bettermpnn.environment.base import Environment, EvalResult
from bettermpnn.mpnn.wrapper import SampleResult
from bettermpnn.rl.sampler import Sampler
from bettermpnn.rl.trainer import Trainer
from bettermpnn.utils.plotting import plot_training_curves
from bettermpnn.utils.structure import extract_ca_from_cif, extract_ca_from_pdb


class _TinyDummyMPNN:
    """Lightweight differentiable stand-in for MPNNModel (no weights file needed)."""

    def __init__(self, seq_len: int = 4):
        self.device = "cpu"
        self.seq_len = seq_len
        self.model = torch.nn.Linear(21, 21)

    def copy_frozen(self):
        ref = _TinyDummyMPNN(self.seq_len)
        ref.model.load_state_dict(self.model.state_dict())
        for p in ref.model.parameters():
            p.requires_grad = False
        return ref

    def sample(self, pdb_path, chain, n, temperature=0.3, design_positions=None):
        seqs = [f"AAA{chr(65 + (i % 20))}" for i in range(n)]
        zeros = torch.zeros(n, self.seq_len)
        return SampleResult(
            sequences=seqs,
            X=zeros,
            S=torch.zeros(n, self.seq_len, dtype=torch.long),
            S_sample=torch.zeros(n, self.seq_len, dtype=torch.long),
            mask=torch.ones(n, self.seq_len),
            chain_M=torch.ones(n, self.seq_len),
            chain_M_pos=torch.ones(n, self.seq_len),
            residue_idx=torch.arange(self.seq_len).unsqueeze(0).repeat(n, 1),
            chain_encoding_all=torch.ones(n, self.seq_len),
            randn=torch.zeros(n, self.seq_len),
            decoding_order=torch.arange(self.seq_len).unsqueeze(0).repeat(n, 1),
        )

    def compute_log_probs(self, sr: SampleResult) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(sr.S_sample, num_classes=21).float()
        logits = self.model(one_hot)
        logps = torch.nn.functional.log_softmax(logits, dim=-1)
        return torch.gather(logps, 2, sr.S_sample.unsqueeze(-1)).squeeze(-1)

    def loss_mask(self, sr: SampleResult) -> torch.Tensor:
        return sr.mask

    def save(self, path, extra=None):
        torch.save({"state": self.model.state_dict()}, path)


def test_trainer_skips_failed_variants_for_best_and_cleans_up_predictions(tmp_path):
    """When variant 0 fails with score 0.0 and variant 1 succeeds with score 0.0,
    Trainer must not pick failed variant 0 as best, and must honor cleanup_predictions."""
    pred_root = tmp_path / "af3_predictions"
    in_root = tmp_path / "af3_inputs"

    class _FakeEnv(Environment):
        def __init__(self):
            self.prediction_dir = str(pred_root)
            self.input_dir = str(in_root)
            self.cleaned = []

        def evaluate(self, sequence, step=0, variant=0):
            job = f"step_{step}_variant_{variant}"
            pdir = pred_root / job
            idir = in_root / job
            pdir.mkdir(parents=True, exist_ok=True)
            idir.mkdir(parents=True, exist_ok=True)
            cif = pdir / "model.cif"
            cif.write_text(f"# variant {variant}\n")
            if variant == 0:
                return EvalResult(score=0.0, structure_path=str(cif), metrics={"error": "rmsd_failed"})
            return EvalResult(score=0.0, structure_path=str(cif), metrics={"iptm": 0.5, "ptm": 0.6})

        def cleanup_prediction_dir(self, path):
            self.cleaned.append(path)

    cfg = Config(pdb="dummy.pdb", chain="A", steps=1, variants=3, seed=0, output_dir=str(tmp_path / "out"),
                 cleanup_predictions=True, save_every=0)
    env = _FakeEnv()
    trainer = Trainer(_TinyDummyMPNN(), env, cfg)
    trainer.train()

    # Best folder must NOT be var0 (which failed)
    out_dirs = [d.name for d in (tmp_path / "out").iterdir() if d.is_dir()]
    assert "step1_best_var1" in out_dirs
    assert "step1_best_var0" not in out_dirs
    # Target prediction dirs must have been scheduled for cleanup
    assert any("step_0_variant_0" in p for p in env.cleaned)
    assert any("step_0_variant_1" in p for p in env.cleaned)


def test_sampler_multi_sample_preserves_folders_and_summary_has_closed_rmsd_max(tmp_path):
    """Multi-sample passing structures for the same seed must not overwrite each other,
    and screening_summary.json must include closed_rmsd_max."""
    cif0 = tmp_path / "s1_m0.cif"
    cif1 = tmp_path / "s1_m1.cif"
    cif0.write_text("# sample 0\n")
    cif1.write_text("# sample 1\n")

    class _FakeSamplingEnv:
        def __init__(self):
            self.prediction_dir = str(tmp_path / "pred")
            self.input_dir = str(tmp_path / "in")

        def evaluate_all_seeds(self, sequence, step, variant, num_seeds, **kwargs):
            return [
                SeedResult(seed=1, sample=0, metrics={"iptm": 0.95, "ptm": 0.9}, structure_path=str(cif0), passed=True),
                SeedResult(seed=1, sample=1, metrics={"iptm": 0.92, "ptm": 0.9}, structure_path=str(cif1), passed=True),
            ]

        def evaluate_apo(self, *args, **kwargs):
            return None

        def cleanup_prediction_dir(self, path):
            pass

    cfg = Config(mode="sample", pdb="dummy.pdb", chain="A", steps=1, variants=1, num_seeds=1,
                 seed=0, output_dir=str(tmp_path / "out"))
    sampler = Sampler(_TinyDummyMPNN(), _FakeSamplingEnv(), cfg)
    summary = sampler.run()

    passed_dirs = sorted(d.name for d in (tmp_path / "out" / "passed").iterdir() if d.is_dir())
    assert passed_dirs == ["step1_var0_seed1_sample0", "step1_var0_seed1_sample1"]
    assert (tmp_path / "out" / "passed" / "step1_var0_seed1_sample0" / "bound_target.cif").read_text() == "# sample 0\n"
    assert (tmp_path / "out" / "passed" / "step1_var0_seed1_sample1" / "bound_target.cif").read_text() == "# sample 1\n"
    assert "closed_rmsd_max" in summary["filter_config"]


def test_structure_extract_ca_skips_calcium_altloc_and_second_model(tmp_path):
    pdb_file = tmp_path / "edge.pdb"
    pdb_file.write_text(
        "MODEL        1\n"
        "ATOM      1  CA AALA A   1       1.000   2.000   3.000  0.50 20.00           C\n"
        "ATOM      2  CA BALA A   1       9.000   9.000   9.000  0.50 20.00           C\n"
        "HETATM    3  CA  MSE A   2       4.000   5.000   6.000  1.00 20.00           C\n"
        "HETATM    4 CA    CA A 101      99.000  99.000  99.000  1.00 20.00          CA\n"
        "ENDMDL\n"
        "MODEL        2\n"
        "ATOM      5  CA  ALA A   1      50.000  50.000  50.000  1.00 20.00           C\n"
        "ENDMDL\n"
    )
    ca_pdb = extract_ca_from_pdb(str(pdb_file), "A")
    assert ca_pdb.shape == (2, 3)
    assert np.allclose(ca_pdb, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    cif_file = tmp_path / "edge.cif"
    cif_file.write_text(
        "data_edge\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM CA A 1.0 2.0 3.0 A 1\n"
        "ATOM CA B 9.0 9.0 9.0 A 1\n"
        "ATOM CA . 4.0 5.0 6.0 A 1\n"
        "HETATM CA . 99.0 99.0 99.0 A 1\n"
        "ATOM CA . 50.0 50.0 50.0 A 2\n"
        "#\n"
    )
    ca_cif = extract_ca_from_cif(str(cif_file), "A")
    assert ca_cif.shape == (2, 3)
    assert np.allclose(ca_cif, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_plotting_handles_failed_first_step(tmp_path):
    """If step 1 failed and lacked structural metrics, step 2 metrics must still plot."""
    results = [
        {"step": 1, "mean_reward": 0.0, "max_reward": 0.0, "min_reward": 0.0, "loss": 0.0, "kl": 0.0},
        {"step": 2, "mean_reward": 0.8, "max_reward": 0.9, "min_reward": 0.7, "loss": 0.01, "kl": 0.02,
         "iptm": 0.85, "ptm": 0.9, "mean_pae": 3.5, "has_clash": 0.0},
    ]
    plot_training_curves(results, str(tmp_path))
    assert (tmp_path / "training_plot.png").stat().st_size > 0


def test_cli_validates_bad_arguments_before_loading_weights(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "pdb: examples/scaffold.pdb\n"
        "chain: A\n"
        "mpnn_weights: /nonexistent/weights.pt\n"
    )
    # Invalid --step-range must fail fast with argparse exit code 2, NOT FileNotFoundError
    proc = subprocess.run(
        [sys.executable, "-m", "bettermpnn.cli", "--config", str(cfg_path), "--mode", "sample", "--step-range", "5-2"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
    assert "--step-range" in proc.stderr

    # variants=0 in sample mode must also fail fast
    proc2 = subprocess.run(
        [sys.executable, "-m", "bettermpnn.cli", "--config", str(cfg_path), "--mode", "sample", "--variants", "0"],
        capture_output=True, text=True,
    )
    assert proc2.returncode == 2
    assert "variants must be >= 1" in proc2.stderr

    # --chain override syncs design_chain_id when YAML had matching chain/design_chain_id
    proc3 = subprocess.run(
        [sys.executable, "-m", "bettermpnn.cli", "--config", str(cfg_path), "--mode", "sample",
         "--chain", "B", "--variants", "0"],
        capture_output=True, text=True,
    )
    assert proc3.returncode == 2
    assert "variants must be >= 1" in proc3.stderr

    # Explicit YAML mismatch between chain and design_chain_id is still rejected fast
    bad_chain_cfg = tmp_path / "bad_chain.yaml"
    bad_chain_cfg.write_text(
        "pdb: examples/scaffold.pdb\n"
        "chain: A\n"
        "design_chain_id: B\n"
        "mpnn_weights: /nonexistent/weights.pt\n"
    )
    proc4 = subprocess.run(
        [sys.executable, "-m", "bettermpnn.cli", "--config", str(bad_chain_cfg)],
        capture_output=True, text=True,
    )
    assert proc4.returncode == 2
    assert "they must match" in proc4.stderr


def test_extract_results_handles_single_and_multi_sample(tmp_path):
    import importlib.util
    script_path = os.path.join(os.path.dirname(__file__), "..", "scripts", "extract_results.py")
    spec = importlib.util.spec_from_file_location("extract_results", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src = tmp_path / "passed"
    (src / "step1_var0_seed1").mkdir(parents=True)
    (src / "step1_var0_seed1" / "bound_target.cif").write_text("single")
    (src / "step2_var1_seed3_sample0").mkdir(parents=True)
    (src / "step2_var1_seed3_sample0" / "bound_target.cif").write_text("multi0")
    (src / "step2_var1_seed3_sample1").mkdir(parents=True)
    (src / "step2_var1_seed3_sample1" / "bound_target.cif").write_text("multi1")

    dst = tmp_path / "flat"
    mod.extract_cifs(str(src), str(dst))
    names = sorted(os.listdir(dst))
    assert names == ["1_0_1-target.cif", "2_1_3_s0-target.cif", "2_1_3_s1-target.cif"]


def test_merge_results_shell_script_sorts_numerically_and_handles_crlf(tmp_path):
    out_dir = tmp_path / "output_sampling_99"
    out_dir.mkdir()
    header = ["step", "variant", "seed", "sequence", "final_pass"]
    # Write step10-19 and step0-9 with Python csv.writer default CRLF endings
    for suffix, rows in [
        ("step10-19", [[11, 0, 1, "AAAA", "PASS"]]),
        ("step0-9", [[1, 0, 1, "CCCC", "FAIL"], [2, 0, 1, "GGGG", "PASS"]]),
    ]:
        with open(out_dir / f"screening_log_{suffix}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        with open(out_dir / f"screening_summary_{suffix}.json", "w") as f:
            json.dump({
                "total_seeds_evaluated": len(rows),
                "passed_seeds": sum(1 for r in rows if r[-1] == "PASS"),
                "passed_unique_variants": 1,
                "decoy_tested": 0,
                "passed_with_specificity": 1,
                "specific_unique_variants": 1,
            }, f)

    script = os.path.join(os.path.dirname(__file__), "..", "scripts", "merge_results.sh")
    proc = subprocess.run(["bash", script, str(out_dir)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "Merged 3 seed records" in proc.stdout
    assert "Passed (final_pass): 2" in proc.stdout

    with open(out_dir / "screening_log.csv", newline="") as f:
        merged_rows = list(csv.DictReader(f))
    # Numerically sorted: step 1, 2 first, then step 11
    assert [int(r["step"]) for r in merged_rows] == [1, 2, 11]

    summary = json.loads((out_dir / "screening_summary.json").read_text())
    assert summary["total_seeds_evaluated"] == 3
    assert summary["passed_seeds"] == 2
    assert summary["num_workers"] == 2
