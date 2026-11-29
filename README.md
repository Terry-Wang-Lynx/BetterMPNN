<h1 align="center">BetterMPNN</h1>

<p align="center">
  <em>GRPO-based reinforcement learning for fixed-backbone protein sequence optimization</em>
</p>

<p align="center">
  <a href="https://github.com/Terry-Wang-Lynx/BetterMPNN/actions/workflows/tests.yml"><img src="https://github.com/Terry-Wang-Lynx/BetterMPNN/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-%3E%3D3.10-3776AB?logo=python&logoColor=white" alt="Python >=3.10">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://2025.igem.wiki/shanghaitech-china/software"><img src="https://img.shields.io/badge/iGEM%202025-Wiki-0066cc" alt="iGEM 2025 Wiki"></a>
</p>

<p align="center">
  <a href="#design">Design</a> ·
  <a href="#results">Results</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#development">Development</a> ·
  <a href="#references">References</a>
</p>

> [!WARNING]
> **Experimental validation status:** BetterMPNN has not undergone comprehensive, rigorous laboratory validation. Although this repository summarizes limited preliminary wet-lab results from an exploratory binder-design application, these observations do not establish the framework's general effectiveness, robustness, or reproducibility. All designed sequences and computational outputs should therefore be treated as research hypotheses requiring independent experimental validation.

BetterMPNN is a reinforcement-learning framework for fixed-backbone protein sequence optimization. It uses **Group Relative Policy Optimization (GRPO)** with any black-box quantitative scorer (with AlphaFold 3 bundled as a reference environment) to iteratively update ProteinMPNN through an exploration–evaluation–optimization loop, enriching higher-scoring candidate sequences for a target backbone and supporting frozen large-scale multi-seed screening parallelized across GPUs on a cluster.

## Design

Standard sequence-design workflows keep the generator fixed, so search information is carried only by a pool of candidate sequences. BetterMPNN instead updates ProteinMPNN directly: a black-box **Environment** scores each batch, and **GRPO** backpropagates group-relative advantages through the generator's log-probabilities (requiring no gradients from the scorer). Carrying information in the model weights for optimization allows the generator itself to progressively adapt to the target objective.

![BetterMPNN Workflow](assets/images/workflow.webp)

*Overview of the full design workflow. Upstream backbone generation (e.g., RFdiffusion) and manual trajectory monitoring / backbone switching are external workflow steps; this repository implements the core fixed-backbone GRPO training loop and frozen screening pipeline.*

The three components:

- **Agent (ProteinMPNN)** — Generates sequences under fixed-backbone constraints
- **Environment** — Black-box scoring: `sequence → scalar reward` (no differentiability required). Pluggable across structure predictors (AF3, Protenix, ESMFold), physics/geometry terms, or ML property models
- **GRPO** — Computes group-relative advantages and updates the agent with KL-regularized policy gradient

Each step: sample N sequences → score them → compute advantages relative to the group mean → backpropagate the KL-regularized GRPO loss → repeat. Each step draws fresh sequences and takes a single gradient update with a detached self-ratio (value 1, no PPO-style clipping). The policy is kept in eval mode (dropout off) during sampling and log-prob evaluation so forward log-probs are deterministic — step-0 KL is 0 while parameters remain trainable. Sampling uses configurable temperature, while log-probs are evaluated from unscaled forward logits under the same decoding order.

**Two modes**

- **`train`** — GRPO fine-tuning. Updates ProteinMPNN so it converges toward higher-reward sequences for the given target.
- **`sample`** — Large-scale screening with a *frozen* model. Generates many variants, evaluates **every AF3 seed** per variant, and applies iPTM / conformational-RMSD / decoy-specificity filters to build a **screening pool** of candidates for experimental validation. Parallelizable across GPUs via a SLURM job array.

Both modes support **small-molecule ligands** (SMILES), **residue-level design scope** (redesign only chosen positions), and **conformational-change rewards** (open↔closed via reference RMSD).

**Reward Function (AlphaFold 3 example)**

The included AF3 environment combines: `Reward = clamp(a * (1 - PAE / PAE_MAX) + b * ipTM + c * pTM - d * clash_penalty [+ RMSD terms], 0, 1)`

where `PAE` is the mean of AF3's inter-chain `chain_pair_pae_min` between the designed chain and the others (an interface-confidence proxy, not the full mean PAE matrix), `PAE_MAX = 31.75`, and optional `open_rmsd` / `closed_rmsd` terms activate when conformational reference PDBs and weights are provided.

By pre-computing the target's MSA and running AF3 in inference-only mode (no data pipeline), each evaluation takes on the order of a minute on a modern data-center GPU; exact timing depends on the GPU, sequence lengths, and the number of diffusion samples and recycles.

### Beyond Binding

Any evaluator that maps a sequence or structure to a numerical score can serve as the `Environment`—no differentiability required:

- **Binding & conformations** *(bundled AF3 example)* — interface confidence (ipTM/PAE), small-molecule ligands, decoy specificity, open/closed RMSD
- **Enzymes & catalytic sites** — theozyme/active-site geometry, catalytic metal probability (e.g., Metal3D), pocket enclosure, pKa (PROPKA3), electrostatics
- **Humanization & immunogenicity** — humanness/germline scores (e.g., OASis, BioPhi, AbNatiV), MHC-II predictors, paired with structural preservation
- **Stability & multi-objective design** — thermostability (ΔΔG / Rosetta), solubility, hydrophobicity, expressibility, or weighted combinations

*(The repository bundles AF3 as a reference environment; other objectives use the same `Environment` interface and require task-specific experimental validation.)*

## Results

The following are wet-lab validation results from our own application of BetterMPNN (ShanghaiTech-iGEM-2025). The candidate sequences and assay data belong to that project and are not reproducible from this repository alone; the numbers are reported here for context.

**Binder design — exploratory GZMK SPR screen.** Of the **10 candidates with interpretable SPR measurements, 8 were binding-positive for GZMK**. Micromolar-level affinities were reported for selected binders. This preliminary result describes the interpretable subset, not an overall design success rate.

The [2025 iGEM Wiki](https://2025.igem.wiki/shanghaitech-china/software) documents the method and notes ongoing wet-lab validation; the SPR subset result above is reported here by the project team.

**Training Trajectories**

Illustrative AF3 reward curves from development runs (structure-prediction confidence rewards, not experimental binding measurements). (a)–(b): suboptimal backbones — noisy rewards, poor convergence. (c)–(d): viable backbones — clear reward improvement over training.

![Training Trajectories](assets/images/training_trajectories.webp)

**Included Example**

| | Details |
|:--|:--|
| **Target** | GZMK (238 aa, chain B) |
| **Starting binder** | Helical peptide (58 aa, chain A) |
| **Scaffold** | `examples/scaffold.pdb` |
| **Baseline** | iPTM = 0.64, pTM = 0.86, ranking_score = 0.69 |

## Usage

**Installation**

```bash
git clone https://github.com/Terry-Wang-Lynx/BetterMPNN.git
cd BetterMPNN
conda create -n bettermpnn python=3.11
conda activate bettermpnn
pip install -e .          # installs the package + the `bettermpnn` console script
```

(Use `pip install -r requirements.txt` instead if you only want the dependencies without installing the package.)

Download ProteinMPNN weights:

```bash
mkdir -p weights/vanilla
wget -P weights/vanilla \
    https://raw.githubusercontent.com/dauparas/ProteinMPNN/main/vanilla_model_weights/v_48_020.pt
```

**Run**

```bash
python -m bettermpnn.cli --config configs/example.yaml
```

After `pip install`, the equivalent console entry point `bettermpnn --config ...` is also available.

Override from CLI:

```bash
python -m bettermpnn.cli --config configs/example.yaml \
    --pdb my_scaffold.pdb --chain A --steps 200 --variants 8 --seed 0 -v
```

**Large-scale sampling (build a screening pool)**

```bash
# Single GPU
python -m bettermpnn.cli --config configs/example_sampling.yaml --mode sample

# Multi-GPU via SLURM job array (4 workers), then merge
sbatch scripts/run_sample_array.sh configs/example_sampling.yaml
bash scripts/merge_results.sh output_sampling_<job_id>
```

Sampling outputs land in `passed/` (cleared all filters incl. specificity),
`passed_structural_only/`, plus `screening_log*.csv` and `screening_summary*.json`.

**Input Files**

1. **Scaffold PDB** — target + binder complex
2. **AF3 template JSON** — sequences with pre-computed MSA (`configs/af3_template.json`)
3. **Config YAML** — training parameters (`configs/example.yaml`)

Only the target needs a rich MSA; the redesigned chain uses a single-sequence MSA. The bundled `configs/af3_template.json` ships with a minimal single-sequence placeholder for chain B (GZMK) to keep the repository lightweight; for production AF3 runs with `run_data_pipeline: false`, obtain the target MSA from the [AlphaFold Server](https://alphafoldserver.com/) or Jackhmmer and paste it into chain B's `unpairedMsa`/`pairedMsa` field in AF3 A3M format (or set `run_data_pipeline: true`). For the redesigned chain, keep a single-sequence MSA: a two-line `>name\n<SEQUENCE>` block whose second line is the query sequence — BetterMPNN substitutes each designed sequence into that line at runtime.

The bundled `configs/af3_template.json` is a protein–protein binder (no ligand). To use the `ligand.smiles` / `decoy_smiles` features, add a `ligand` entry to the template — otherwise those options raise a clear error.

<details>
<summary><strong>Key Parameters & Configuration Notes</strong></summary>

The "Default" column below shows the values used in `configs/example.yaml`; the dataclass defaults in `bettermpnn/config.py` are more conservative (e.g. `steps=10`) and are overridden by any value you set in the config.

| Parameter | Default | Description |
|:--|:--|:--|
| `mode` | `"train"` | `train` (GRPO) or `sample` (frozen screening) |
| `pdb` | required | Scaffold PDB |
| `chain` | `"A"` | Chain to redesign |
| `steps` | `200` | Training / sampling steps |
| `variants` | `8` | Sequences per step |
| `lr` | `1e-4` | Learning rate (train mode) |
| `beta` | `0.01` | KL penalty weight (train mode) |
| `temperature` | `0.3` | Sampling temperature |
| `iterative` | `false` | Update backbone each step |
| `seed` | `0`* | Random seed for reproducibility (*example configs set `0`; the dataclass default is `None` = nondeterministic) |
| `design_chain_id` | `"A"` | Chain ID used for Cα/RMSD extraction (must match `chain`) |
| `num_seeds` | `5` | AF3 seeds per variant in sample mode (`configs/example_sampling.yaml` uses `10`) |
| `design.redesign_residues` | `[]` | Restrict design to these residues, e.g. `["A10","A11"]` (empty = whole chain) |
| `ligand.smiles` | none | Target small-molecule SMILES |
| `decoy_smiles` | `[]` | Interferent SMILES for specificity filtering (`sample` mode; also evaluated on the top variant/step in `train` mode) |
| `open_ref_pdb` / `closed_ref_pdb` | none | Reference structures for conformational RMSD |

> Three settings select the same chain and must agree: `chain` (the chain ProteinMPNN redesigns), `environment.design_chain_index` (its position in the template JSON `sequences` list), and `design_chain_id` (the chain used for Cα/RMSD extraction). They are cross-checked at startup (the run aborts if `design_chain_index` doesn't point to `chain`), and a misconfigured RMSD reference fails fast. Passing `--chain` on the CLI keeps `design_chain_id` in sync automatically when they agreed in the config.

> `seed` makes the Python/NumPy/torch sampling reproducible (per step, `seed + step`); GPU kernel nondeterminism and AF3/JAX inference are not controlled, so exact scores may still vary slightly across machines.

</details>

**Output** (the `--output` dir; the bundled SLURM launchers set it to `output_training_<jobid>` / `output_sampling_<jobid>`)

```
output/
├── training_results.json   # Per-step summary
├── variant_log.csv         # Per-variant detail (sequence, score, metrics)
├── training_plot.png       # Training curves
├── mpnn_step_*.pt          # Checkpoints
└── mpnn_final.pt           # Final model
```

<details>
<summary><strong>Environment Setup (AF3 Singularity / Conda / Custom Environment)</strong></summary>

AF3 (Singularity):
```yaml
environment:
  af3_sif: "/path/to/alphafold3.sif"
  af3_run_dir: "/path/to/alphafold3"
  af3_model_dir: "/path/to/model"
  af3_db_dir: "/path/to/dataset"
```

AF3 (conda, no container):
```yaml
environment:
  af3_sif: ""
  af3_run_dir: "/path/to/alphafold3"
  af3_model_dir: "/path/to/model"
  af3_env_script: "/path/to/af3_env.sh"
```

Custom environment:
```python
from bettermpnn.environment.base import Environment, EvalResult

class CustomObjective(Environment):
    def evaluate(self, sequence, step=0, variant=0):
        # Any non-differentiable scorer: structure, enzyme geometry, humanness, pKa, stability...
        score = 0.5 * score_structure(sequence) + 0.5 * score_task(sequence)
        return EvalResult(score=score)
```

</details>

## Development

Run the unit tests (GRPO math, config loading, AF3 parsing/filtering, pipeline mocks, RMSD — no GPU needed):

```bash
pip install -e ".[dev]"
pytest -q
```

`bettermpnn/mpnn/protein_mpnn_utils.py` is vendored from [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) (MIT License) © the ProteinMPNN authors.

## References

- **ProteinMPNN:** J. Dauparas, et al. *Science* (2022). [Paper](https://www.science.org/doi/10.1126/science.add2187) | [Code](https://github.com/dauparas/ProteinMPNN)
- **AlphaFold 3:** J. Abramson, et al. *Nature* (2024). [Paper](https://www.nature.com/articles/s41586-024-07487-w) | [Code](https://github.com/google-deepmind/alphafold3)
- **GRPO:** Z. Shao, et al. *DeepSeekMath* (2024). [Paper](https://arxiv.org/abs/2402.03300) | DeepSeek-AI *DeepSeek-R1* (2025). [Paper](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf)

## Contributors

**Design & Development**
- Tianyi Wang (王天颐)
- Yafei Chang (常雅斐)
- Fusheng Liu (刘福生)

**Wet Lab Validation**
- Tianyi Wang (王天颐)
- Yuchen Hao (郝郁晨)
- ShanghaiTech-iGEM-2025

## License

MIT License. See [LICENSE](LICENSE).
