"""Tests for AlphaFold3 environment parsing/filtering and example consistency."""

import json

from bettermpnn.config import EnvironmentConfig, FilterConfig
from bettermpnn.environment.alphafold3 import AlphaFold3Environment, PAE_MAX


def _make_env(tmp_path, design_chain_index=0):
    import pathlib
    tmp_path = pathlib.Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    template = {
        "name": "t",
        "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": ["A"], "sequence": "AAAA",
                         "unpairedMsa": ">A\nAAAA", "pairedMsa": ">A\nAAAA"}},
            {"protein": {"id": ["B"], "sequence": "CCCC"}},
        ],
    }
    tpl = tmp_path / "template.json"
    tpl.write_text(json.dumps(template))
    cfg = EnvironmentConfig(template_json=str(tpl), design_chain_index=design_chain_index)
    return AlphaFold3Environment(cfg, output_dir=str(tmp_path / "out"))


def test_check_filter_hard_thresholds():
    fc = FilterConfig(iptm_min=0.8, ptm_min=0.0, pae_max=31.75)
    passing = {"iptm": 0.9, "ptm": 0.5, "mean_pae": 5.0}
    failing = {"iptm": 0.5, "ptm": 0.5, "mean_pae": 5.0}
    assert AlphaFold3Environment._check_filter(passing, None, None, None, fc) is True
    assert AlphaFold3Environment._check_filter(failing, None, None, None, fc) is False


def test_check_filter_conformational_and_fold():
    fc = FilterConfig(iptm_min=0.0, open_rmsd_min=2.0, closed_rmsd_max=2.5, local_drmsd_max=3.0)
    m = {"iptm": 0.95, "ptm": 0.9, "mean_pae": 5.0}
    # open_rmsd below the minimum required conformational change -> reject
    assert AlphaFold3Environment._check_filter(m, 1.0, 1.0, 1.0, fc) is False
    # closed_rmsd above max -> reject
    assert AlphaFold3Environment._check_filter(m, 3.0, 5.0, 1.0, fc) is False
    # local_drmsd above max (fold broken) -> reject
    assert AlphaFold3Environment._check_filter(m, 3.0, 1.0, 9.0, fc) is False
    # all within bounds -> pass
    assert AlphaFold3Environment._check_filter(m, 3.0, 1.0, 1.0, fc) is True


def test_check_filter_none_config_passes():
    assert AlphaFold3Environment._check_filter({"iptm": 0.0}, None, None, None, None) is True


def test_extract_mean_pae_is_chain_aware(tmp_path):
    data = {"chain_pair_pae_min": [[0, 10, 20], [12, 0, 30], [22, 32, 0]]}
    env0 = _make_env(tmp_path / "a", design_chain_index=0)
    env1 = _make_env(tmp_path / "b", design_chain_index=1)
    # design chain 0 vs {1,2}: mean(10,12,20,22) = 16
    assert abs(env0._extract_mean_pae(data) - 16.0) < 1e-9
    # design chain 1 vs {0,2}: mean(12,10,30,32) = 21
    assert abs(env1._extract_mean_pae(data) - 21.0) < 1e-9


def test_extract_mean_pae_fallback(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)
    assert env._extract_mean_pae({}) == PAE_MAX


def test_calculate_reward_clamped_and_weighted(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)
    # has_clash applies the clash penalty; reward stays within [0, 1]
    clean = env._calculate_reward({"iptm": 0.9, "ptm": 0.9, "mean_pae": 0.0, "has_clash": 0.0})
    clashed = env._calculate_reward({"iptm": 0.9, "ptm": 0.9, "mean_pae": 0.0, "has_clash": 1.0})
    assert 0.0 <= clashed <= clean <= 1.0


def test_parse_summary_requires_core_fields(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"iptm": 0.7, "ptm": 0.8, "chain_pair_pae_min": [[0, 5], [5, 0]]}))
    bad = tmp_path / "bad.json"  # missing iptm/ptm -> parse failure, not a fake low score
    bad.write_text(json.dumps({"ranking_score": 0.1}))
    parsed = env._parse_summary_file(str(good))
    assert parsed is not None and parsed["iptm"] == 0.7 and parsed["ptm"] == 0.8
    assert env._parse_summary_file(str(bad)) is None


def test_evaluate_apo_noop_without_ligand(tmp_path):
    # No ligand in the template -> apo would just repeat the complex, so skip it.
    env = _make_env(tmp_path, design_chain_index=0)  # protein-only template
    assert env.evaluate_apo("AAAA", step=0, variant=0) is None


def test_parse_summary_null_iptm(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)
    p = tmp_path / "apo.json"
    p.write_text('{"iptm": null, "ptm": 0.9, "chain_pair_pae_min": [[0]]}')
    # Strict (multi-chain) parse rejects null iptm...
    assert env._parse_summary_file(str(p)) is None
    # ...but apo parse (require_iptm=False) succeeds on ptm alone.
    m = env._parse_summary_file(str(p), require_iptm=False)
    assert m is not None and m["ptm"] == 0.9 and m["iptm"] == 0.0


def test_parse_summary_rejects_non_finite(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)
    bad = tmp_path / "nan.json"
    bad.write_text('{"iptm": NaN, "ptm": 0.8}')  # NaN is valid in Python's json
    assert env._parse_summary_file(str(bad)) is None


def test_validate_design_chain(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)  # sequences[0].protein.id == ["A"]
    env.validate_design_chain("A")  # ok
    for bad in ("B",):  # chain not in template
        try:
            env.validate_design_chain(bad)
            assert False, "expected ValueError for chain not in template"
        except ValueError:
            pass
    # Out-of-range / negative index must also be rejected.
    env.config.design_chain_index = -1
    try:
        env.validate_design_chain("A")
        assert False, "expected ValueError for out-of-range design_chain_index"
    except ValueError:
        pass


def test_ligand_override_without_ligand_block_raises(tmp_path):
    import pathlib
    tp = pathlib.Path(tmp_path); tp.mkdir(parents=True, exist_ok=True)
    template = {"name": "t", "modelSeeds": [1],
                "sequences": [{"protein": {"id": ["A"], "sequence": "AAAA"}}]}  # no ligand
    tpl = tp / "t.json"; tpl.write_text(json.dumps(template))
    try:
        AlphaFold3Environment(EnvironmentConfig(template_json=str(tpl), design_chain_index=0),
                              output_dir=str(tp / "out"), target_smiles="CCO")
        assert False, "expected ValueError: ligand SMILES set but no ligand block"
    except ValueError:
        pass


def test_multi_record_designed_msa_rejected(tmp_path):
    import pathlib
    tp = pathlib.Path(tmp_path)
    tp.mkdir(parents=True, exist_ok=True)
    template = {
        "name": "t", "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": ["A"], "sequence": "AAAA",
                         "unpairedMsa": ">A\nAAAA\n>hom1\nAAAC", "pairedMsa": ">A\nAAAA"}},
        ],
    }
    tpl = tp / "template.json"
    tpl.write_text(json.dumps(template))
    cfg = EnvironmentConfig(template_json=str(tpl), design_chain_index=0)
    env = AlphaFold3Environment(cfg, output_dir=str(tp / "out"))
    try:
        env._create_input_json("AAAA", "job")
        assert False, "expected ValueError for multi-record designed-chain MSA"
    except ValueError:
        pass


def test_decoy_builder_substitutes_sequence_and_ligand(tmp_path):
    import pathlib
    tp = pathlib.Path(tmp_path); tp.mkdir(parents=True, exist_ok=True)
    template = {
        "name": "t", "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": ["A"], "sequence": "AAAA", "unpairedMsa": ">A\nAAAA"}},
            {"ligand": {"id": ["L"], "smiles": "CCO"}},
        ],
    }
    tpl = tp / "template.json"; tpl.write_text(json.dumps(template))
    env = AlphaFold3Environment(EnvironmentConfig(template_json=str(tpl), design_chain_index=0),
                                output_dir=str(tp / "out"))
    path = env._create_decoy_input_json("WWWW", "c1ccccc1", "job", num_seeds=1)
    out = json.loads(open(path).read())
    assert out["sequences"][0]["protein"]["sequence"] == "WWWW"          # not silently dropped
    assert out["sequences"][0]["protein"]["unpairedMsa"].splitlines()[1] == "WWWW"
    assert out["sequences"][1]["ligand"]["smiles"] == "c1ccccc1"         # decoy substituted


def test_design_chain_index_out_of_range_raises(tmp_path):
    env = _make_env(tmp_path, design_chain_index=5)
    try:
        env._create_input_json("AAAA", "job")
        assert False, "expected ValueError for out-of-range design_chain_index"
    except ValueError:
        pass


def test_example_scaffold_matches_template():
    """The bundled GZMK example must stay self-consistent: the redesigned
    chain length in the scaffold PDB must equal the template sequence length."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    pdb = root / "examples" / "scaffold.pdb"
    tpl = root / "configs" / "af3_template.json"
    if not (pdb.exists() and tpl.exists()):
        return  # example assets not present; skip
    ca_a = 0
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM") and line[12:16].strip() == "CA" and line[21] == "A":
            ca_a += 1
    template = json.loads(tpl.read_text())
    seq0 = template["sequences"][0]["protein"]["sequence"]
    assert ca_a == len(seq0), f"scaffold chain A has {ca_a} residues but template[0] has {len(seq0)}"


def test_find_all_seed_outputs_supports_unprefixed_and_excludes_toplevel_duplicate(tmp_path):
    """AF3 writes a top-level ranked summary plus seed-N_sample-M subdirectories
    containing `summary_confidences.json` (v3.0.1+) or `*_summary_confidences.json`.
    The top-level duplicate must not be counted alongside per-seed subdirectories."""
    env = _make_env(tmp_path, design_chain_index=0)
    out = tmp_path / "pred" / "job"
    out.mkdir(parents=True)
    # Top-level duplicate (must be ignored when seed-* dirs exist)
    (out / "job_summary_confidences.json").write_text('{"iptm": 0.9, "ptm": 0.9}')
    # Official AF3 v3.0.1+ unprefixed per-seed summaries
    for s in (2, 1):
        for m in (1, 0):
            sd = out / f"seed-{s}_sample-{m}"
            sd.mkdir()
            (sd / "summary_confidences.json").write_text('{"iptm": 0.85, "ptm": 0.9}')
    found = env._find_all_seed_outputs(str(tmp_path / "pred"))
    assert len(found) == 4
    assert [seed for seed, _, _ in found] == [1, 1, 2, 2]
    assert all("seed-" in d for _, d, _ in found)


def test_evaluate_all_seeds_counts_distinct_seeds_for_missing(tmp_path, monkeypatch):
    """5 samples from 1 seed must not mask 1 missing seed when num_seeds=2."""
    env = _make_env(tmp_path, design_chain_index=0)

    def fake_run(json_path, output_dir, job_name):
        job_dir = tmp_path / "out" / "af3_predictions" / job_name / "job"
        for m in range(3):
            sd = job_dir / f"seed-1_sample-{m}"
            sd.mkdir(parents=True, exist_ok=True)
            (sd / "summary_confidences.json").write_text(
                json.dumps({"iptm": 0.95, "ptm": 0.9, "has_clash": 0.0, "chain_pair_pae_min": [[0, 2], [2, 0]]})
            )
            (sd / "model.cif").write_text("# empty cif\n")
        return True

    monkeypatch.setattr(env, "_run_af3", fake_run)
    res = env.evaluate_all_seeds("AAAA", step=0, variant=0, num_seeds=2, filter_config=FilterConfig(iptm_min=0.9))
    # 3 samples from seed 1 (all pass) + 1 synthetic missing-seed failure
    assert sum(1 for r in res if r.passed) == 3
    assert sum(1 for r in res if r.seed == -1 and not r.passed) == 1


def test_evaluate_decoys_fails_closed_when_closed_rmsd_uncomputable(tmp_path, monkeypatch):
    """If closed_ref_ca is provided, missing decoy CIF must fail specificity closed."""
    import numpy as np
    tp = tmp_path / "decoy_test"
    tp.mkdir(parents=True)
    template = {
        "name": "t",
        "modelSeeds": [1],
        "sequences": [
            {"protein": {"id": ["A"], "sequence": "AAAA", "unpairedMsa": ">A\nAAAA"}},
            {"ligand": {"id": ["L"], "smiles": "CCO"}},
        ],
    }
    tpl = tp / "template.json"
    tpl.write_text(json.dumps(template))
    env = AlphaFold3Environment(EnvironmentConfig(template_json=str(tpl), design_chain_index=0),
                                output_dir=str(tp / "out"))

    def fake_run(json_path, output_dir, job_name):
        sd = tp / "out" / "af3_predictions" / job_name / "job" / "seed-1_sample-0"
        sd.mkdir(parents=True, exist_ok=True)
        # Low decoy iPTM, but NO model.cif written -> closed_rmsd uncomputable
        (sd / "summary_confidences.json").write_text(
            json.dumps({"iptm": 0.1, "ptm": 0.8, "has_clash": 0.0, "chain_pair_pae_min": [[0, 10], [10, 0]]})
        )
        return True

    monkeypatch.setattr(env, "_run_af3", fake_run)
    closed_ref = np.zeros((4, 3))
    drs = env.evaluate_decoys(
        "AAAA", ["c1ccccc1"], step=0, variant=0, num_seeds=1,
        closed_ref_ca=closed_ref, design_chain_id="A", filter_config=FilterConfig(),
    )
    assert len(drs) == 1
    assert drs[0].passed_specificity is False


def test_parse_summary_handles_null_pae_and_null_clash(tmp_path):
    env = _make_env(tmp_path, design_chain_index=0)
    p = tmp_path / "ligand_summary.json"
    p.write_text(json.dumps({
        "iptm": 0.82,
        "ptm": 0.91,
        "has_clash": None,
        "ranking_score": None,
        "chain_pair_pae_min": [[0.0, None], [4.0, 0.0]],
    }))
    m = env._parse_summary_file(str(p))
    assert m is not None
    assert abs(m["mean_pae"] - 4.0) < 1e-9
    assert m["has_clash"] == 1.0
    assert m["ranking_score"] == 0.0


def test_negative_design_chain_index_rejected_in_builder(tmp_path):
    env = _make_env(tmp_path, design_chain_index=-1)
    try:
        env._create_input_json("AAAA", "job")
        assert False, "expected ValueError for negative design_chain_index"
    except ValueError:
        pass


def test_find_summary_and_structure_ignore_parent_seed_name(tmp_path):
    """A parent directory containing 'seed-' must not break top-level preference."""
    base = tmp_path / "run_seed-0" / "pred"
    top = base / "job"
    sub = top / "seed-1_sample-0"
    sub.mkdir(parents=True)
    top_sum = top / "job_summary_confidences.json"
    sub_sum = sub / "summary_confidences.json"
    top_cif = top / "job_model.cif"
    sub_cif = sub / "model.cif"
    for p in (top_sum, sub_sum, top_cif, sub_cif):
        p.write_text("{}")
    assert AlphaFold3Environment._find_summary_file(str(base)) == str(top_sum)
    assert AlphaFold3Environment._find_structure_path(str(base)) == str(top_cif)
