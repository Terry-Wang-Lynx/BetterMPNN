"""Unit tests for config loading and design-scope logic (pure Python)."""

import textwrap

from bettermpnn.config import Config, DesignConfig


def _write(tmp_path, text):
    p = tmp_path / "cfg.yaml"
    p.write_text(textwrap.dedent(text))
    return str(p)


def test_minimal_config_loads_with_defaults(tmp_path):
    path = _write(tmp_path, """
        pdb: "examples/scaffold.pdb"
        chain: "A"
    """)
    cfg = Config.from_yaml(path)
    assert cfg.pdb.endswith("scaffold.pdb")
    assert cfg.chain == "A"
    assert cfg.mode == "train"
    assert cfg.environment.type == "alphafold3"


def test_scientific_notation_coerced_to_float(tmp_path):
    path = _write(tmp_path, """
        pdb: "x.pdb"
        lr: 1e-4
        beta: 1e-2
    """)
    cfg = Config.from_yaml(path)
    assert isinstance(cfg.lr, float) and abs(cfg.lr - 1e-4) < 1e-12
    assert isinstance(cfg.beta, float) and abs(cfg.beta - 1e-2) < 1e-12


def test_seed_is_parsed_as_int(tmp_path):
    path = _write(tmp_path, """
        pdb: "x.pdb"
        seed: 42
    """)
    cfg = Config.from_yaml(path)
    assert cfg.seed == 42 and isinstance(cfg.seed, int)


def test_nested_environment_and_filter(tmp_path):
    path = _write(tmp_path, """
        pdb: "x.pdb"
        mode: sample
        num_seeds: 3
        decoy_smiles: ["CCO", "c1ccccc1"]
        filter:
          iptm_min: 0.85
        environment:
          design_chain_index: 0
          reward_weights:
            iptm: 0.6
    """)
    cfg = Config.from_yaml(path)
    assert cfg.mode == "sample"
    assert cfg.num_seeds == 3
    assert cfg.decoy_smiles == ["CCO", "c1ccccc1"]
    assert cfg.filter.iptm_min == 0.85
    assert cfg.environment.design_chain_index == 0
    assert cfg.environment.reward_weights.iptm == 0.6


def test_filter_legacy_keys_are_remapped(tmp_path):
    path = _write(tmp_path, """
        pdb: "x.pdb"
        filter:
          conf_rmsd_min: 1.5
          decoy_conf_rmsd_max: 2.0
    """)
    cfg = Config.from_yaml(path)
    # Legacy keys map onto the current field names.
    assert cfg.filter.open_rmsd_min == 1.5
    assert cfg.filter.decoy_closed_rmsd_min == 2.0


def test_effective_target_smiles_prefers_ligand(tmp_path):
    path = _write(tmp_path, """
        pdb: "x.pdb"
        target_smiles: "CCO"
        ligand:
          smiles: "c1ccccc1"
    """)
    cfg = Config.from_yaml(path)
    assert cfg.effective_target_smiles == "c1ccccc1"


def test_design_redesign_and_fixed_positions():
    d = DesignConfig(redesign_residues=["A10", "A11", "B5"])
    assert d.get_redesign_positions("A") == [10, 11]
    # Fixing is the inverse of redesign within the chain length.
    assert d.get_fixed_positions("A", 5) == [1, 2, 3, 4, 5]
    assert d.get_fixed_positions("A", 12) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 12]


def test_empty_design_means_design_everything():
    d = DesignConfig(redesign_residues=[])
    assert d.get_redesign_positions("A") == []
    assert d.get_fixed_positions("A", 10) == []


def test_malformed_redesign_residue_raises():
    import pytest
    with pytest.raises(ValueError):
        DesignConfig(redesign_residues=["A10", "oops"])


def test_redesign_residues_no_chain_match_designs_whole_chain():
    d = DesignConfig(redesign_residues=["B10", "B11"])
    # None match chain A: get_redesign_positions returns [] (and warns), which the
    # trainer/sampler treat as None -> whole-chain redesign.
    assert d.get_redesign_positions("A") == []
    # And matching positions are returned for the chain they belong to.
    assert d.get_redesign_positions("B") == [10, 11]


def test_reward_weights_only_under_environment_preserved(tmp_path):
    """Specifying only reward_weights under environment must not silently drop them."""
    path = _write(tmp_path, """
        pdb: "x.pdb"
        environment:
          reward_weights:
            iptm: 0.8
            ptm: 0.2
            pae: 0.0
            clash_penalty: 0.05
    """)
    cfg = Config.from_yaml(path)
    assert cfg.environment.reward_weights.iptm == 0.8
    assert cfg.environment.reward_weights.ptm == 0.2
    assert cfg.environment.reward_weights.pae == 0.0
    assert cfg.environment.reward_weights.clash_penalty == 0.05


def test_empty_and_null_yaml_sections_do_not_crash(tmp_path):
    path = _write(tmp_path, """
        pdb: "x.pdb"
        environment:
        filter:
        design:
          redesign_residues:
        decoy_smiles:
    """)
    cfg = Config.from_yaml(path)
    assert cfg.pdb == "x.pdb"
    assert cfg.design.redesign_residues == []
    assert cfg.decoy_smiles == []


def test_redesign_residues_rejects_zero_and_deduplicates():
    import pytest
    with pytest.raises(ValueError):
        DesignConfig(redesign_residues=["A0"])
    d = DesignConfig(redesign_residues=["A11", "A10", "A10"])
    assert d.get_redesign_positions("A") == [10, 11]


def test_config_to_yaml_roundtrip(tmp_path):
    orig = Config(pdb="examples/scaffold.pdb", chain="A", steps=5, seed=7)
    orig.environment.reward_weights.iptm = 0.75
    out = tmp_path / "roundtrip.yaml"
    orig.to_yaml(str(out))
    reloaded = Config.from_yaml(str(out))
    assert reloaded.pdb == orig.pdb
    assert reloaded.steps == 5
    assert reloaded.seed == 7
    assert reloaded.environment.reward_weights.iptm == 0.75
