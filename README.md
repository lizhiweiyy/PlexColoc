# PlexColoc

**Signed multi-layer molecular and GWAS colocalization with explicit null safeguards**

`PlexColoc` (`v1.1.1`) is a Python/R statistical genetics package for joint colocalization across dual-platform plasma proteomics (**Olink** and **SomaScan**), tissue **cis-eQTL**, optional **cis-sQTL**, and disease **GWAS** summary statistics. Unlike sign-blind multi-trait colocalization methods or heuristic protein-altering variant (PAV) deletion, `PlexColoc` models biologically constrained signed effect-size covariance structures across six mutually exclusive mechanism classes (`M0` through `M5`) so that epitope-binding artifacts are rejected without discarding true causal coding variants, while receptor-shedding polarity reversals are explicitly flagged.

---

## Core Mechanism Taxonomy (5-Layer Contract)

Every locus is supplied as an aligned `(p, 5)` matrix of effect estimates (`beta`) and standard errors (`se`) across `p` harmonized variants in fixed layer order:

| Column | Layer | Role in `PlexColoc` |
| :---: | :--- | :--- |
| `0` | **Olink plasma pQTL** | Antibody-based circulating protein level |
| `1` | **SomaScan plasma pQTL** | Aptamer-based circulating protein level |
| `2` | **Tissue cis-eQTL** | Disease-relevant tissue gene expression |
| `3` | **Tissue cis-sQTL** | Optional isoform/splicing QTL (set column to `NaN` when unavailable; architecturally supported in `M4` and unit-tested, held `NaN` across the 4-layer proteo-transcriptomic benchmarks) |
| `4` | **Disease GWAS** | Focal clinical endpoint (per-SD or case-control log-odds scale) |

Entire missing layers are encoded as `NaN` and marginalized analytically without imputation (per-variant missingness within an observed layer is rejected; intersect variants first). For each locus, `PlexColoc` evaluates six structured mechanism classes (`CLASSES`):

| Class | Biological Interpretation | Plasma (`Olink`, `SomaScan`) & `cis-eQTL` Signed Coupling | Included in `PP_Causal`? |
| :--- | :--- | :--- | :---: |
| **`M0_NullDistinct`** | Global null, single-layer signal, or distinct causal variants across disjoint layer partitions (20 composite distinct pairs) | Explicit `O(p)` product of disjoint sub-models (`C = I` required) | No |
| **`M1_Artifact`** | Epitope/aptamer binding artifact or platform-restricted technical pQTL | Plasma-only peak (`Olink`, `SomaScan`, or discordant/concordant dual plasma) without disease association | No |
| **`M2_Concordant`** | Expression-mediated concordant protein causality | Positive correlation across `Olink`, `SomaScan` (`rho = 0.85`), and `cis-eQTL` (`rho = 0.75`) plus `GWAS` | Yes |
| **`M3_SheddingRev`** | Soluble receptor shedding or decoy polarity reversal (for example, *IL6R* `rs2228145`) | Positive `Olink`–`SomaScan` (`+0.85`) paired with **negative** `cis-eQTL` coupling (`-0.75`) plus `GWAS` (`Therapeutic_Polarity_Alert`) | Yes |
| **`M4_CellSpecific`** | Transcript-only or non-circulating tissue-specific causality | `cis-eQTL` and/or `cis-sQTL` (`rho = 0.75`) plus `GWAS` without circulating plasma pQTL | Yes |
| **`M5_CodingCausal`** | True causal coding variant / PAV rescue (for example, *PCSK9*, *SERPINA1*) | Dual-platform plasma pQTL across 9 covariance/amplitude grid points (`rho in {0.80, 0.30, -0.50}`, `ratio in {0.5, 1.0, 2.0}`) plus `GWAS` without requiring `cis-eQTL` | Yes |

The primary causal target posterior is `PP_Causal = PP_M2 + PP_M3 + PP_M4 + PP_M5`.

---

## Installation

### Requirements
- **Python**: `>= 3.10` (`numpy`, `scipy`, `pandas`, `openpyxl`)
- **R (optional, required only for `--susie` / `susie_rss`)**: `Rscript` with **`susieR (>= 0.14.2)`** and **`jsonlite`** installed.

### Standard Installation (Recommended)
```bash
git clone https://github.com/lizhiweiyy/PlexColoc.git
cd PlexColoc
python -m pip install .
```

For editable development installation:
```bash
python -m pip install -e .
```

### Offline / Pre-Configured HPC Cluster Installation
If your cluster environment already provides `setuptools`, `numpy`, `scipy`, `pandas`, and `openpyxl` without internet access:
```bash
python -m pip install --no-build-isolation --no-deps -e .
```

Verify the installation and run the 70-test verification suite:
```bash
pytest -q
```

---

## Data Preparation: Allele Harmonization, LD Alignment, and Scaling

Before calling `PlexColoc`, align all summary-statistic layers and the `(p, p)` LD correlation matrix `R` to the **same ordered variant list and effect allele**:

```python
import numpy as np

# Suppose flip_sign[j] is -1.0 if variant j's effect allele was flipped relative to the LD panel, else +1.0.
# Both beta[j, k] AND the corresponding row/column of the LD matrix R must match the same effect allele.
s = np.asarray(flip_sign, dtype=float)          # shape (p,), entries in {-1.0, +1.0}
beta_aligned = beta_raw * s[:, None]            # shape (p, 5)
ld_aligned = (s[:, None] * s[None, :]) * ld_raw # shape (p, p)
```

### Effect-Size Scaling (`GWAS_OMEGA` vs `standardize_z`)
- **When `beta` and `se` are available**: Pass per-SD molecular QTL `(beta, se)` and either per-SD quantitative GWAS or logistic log-odds case-control GWAS `(beta, se)` directly. `PlexColoc` integrates over fixed prior standard-deviation grids (`OMEGA = (0.10, 0.40, 1.20)` for molecular layers and `GWAS_OMEGA = (0.02, 0.08, 0.25)` for disease GWAS), matching standard `coloc.abf` variance scales (`W = 0.15^2` quantitative and `0.20^2` log-odds) without requiring `standardize_z`.
- **When only Z-scores and allele frequencies are available**: Convert `z` to approximate per-SD `(beta, se)` via `plexcoloc.standardize_z(z, maf, n_eff)` where `se = 1 / sqrt(2 * maf * (1 - maf) * (n_eff + z^2))` and `beta = z * se` (use `n_eff = 4 / (1/n_case + 1/n_control)` for case-control studies). Do not double-standardize already per-SD or log-odds estimates.

---

## Quick Start

### 1. Python API (Marginal `evidence` & Multi-Signal `susie_rss` Workflow)

```python
import numpy as np
from scipy.special import softmax
from plexcoloc import (
    CLASSES,
    evidence,
    susie_rss,
    evidence_signal_pairs,
    combine_signal_results,
)

# 1) Single-signal marginal colocalization
# beta, se: shape (p, 5) aligned to [Olink, SomaScan, cis-eQTL, cis-sQTL, GWAS]
# Entire missing layers (for example, column 3 cis-sQTL) are np.nan.
diag = {}
log_ev = evidence(beta, se, annotation=ann_dict, diagnostics=diag)
post = softmax(log_ev)
pp_causal = float(post[2:].sum())
polarity_alert = float(post[3])
print("PP_Causal:", round(pp_causal, 4), "PP_M3:", round(polarity_alert, 4))
print("Class posteriors:", dict(zip(CLASSES, np.round(post, 4))))

# 2) Multi-signal conditional inference with external reference LD (default r_mod strategy)
summaries = {}
for k in range(5):
    if not np.any(np.isfinite(beta[:, k])):
        continue
    # Pass positive sample size n_k, or np.inf for large-sample GWAS lacking N (never np.nan).
    summaries[k] = susie_rss(
        beta[:, k] / se[:, k],
        se[:, k],
        ld=ld_aligned,
        n=sample_sizes[k],
        external=True,           # matched=True for in-sample LD; external=True for 1000G/UKB reference LD
        strategy="r_mod",        # default regularized external-LD strategy
        L=3,
        rscript="Rscript",       # requires R packages susieR (>= 0.14.2) and jsonlite
    )

pair_results = evidence_signal_pairs(summaries, annotation=ann_dict)
agg = combine_signal_results(pair_results, mode="best_causal_pair", return_details=True)
post_susie = agg["posterior"]
print("SuSiE PP_Causal:", round(float(post_susie[2:].sum()), 4))
```

#### Multi-Feature `annotation` Dictionary Schema
Both `evidence()` and `evidence_signal_pairs()` pass `annotation` to `variant_priors()`, which accepts either a 1D severity vector in `[0, 1]` or the multi-feature dictionary used in the manuscript benchmarks:
- `consequence`: variant consequence strings mapped by `SEVERITY` (`stop_gained`/`frameshift_variant` = `1.0`, `splice_acceptor`/`donor` = `0.9`, `missense_variant` = `0.7`, `synonymous_variant` = `0.05`, `intron_variant` = `0.0`).
- `rsa`: solvent-accessible surface-area score in `[0, 1]` (`M1` score = `1.2 * sev + 0.6 * rsa`).
- `spliceai`, `cleavage`: splicing / proteolytic cleavage indicators in `[0, 1]` (`M3` score = `0.3 * sev + spliceai + cleavage`).
- `alphamissense`, `sift`, `polyphen`: pathogenicity scores in `[0, 1]` (`M5` score = `1.2 * max(alphamissense, 1 - sift, polyphen, sev)`; `sift` is inverted internally so `0` is damaging).

Relative priors are normalized to **mean `1.0`** across the `p` variants (`log pi_{j,m} = score_{j,m} - logsumexp(score_{.,m}) + log(p)`). If omitted, all variants receive uniform weight `1.0`.

### 2. Command-Line Interface (`plexcoloc run`)

Prepare a compressed NumPy archive `.npz` containing `beta` `(p, 5)`, `se` `(p, 5)`, and optionally 1D `annotation` `(p,)`, `ld` `(p, p)` (or `(5, p, p)` per-layer LD), and `n` `(5,)` (note: CLI `.npz` loading uses `allow_pickle=False` and accepts a 1D scalar `annotation` array; use the Python API for multi-feature annotation dictionaries):

```bash
# Single-signal marginal colocalization
plexcoloc run locus.npz --output posterior.json

# Multi-signal SuSiE colocalization with external reference LD (default r_mod)
plexcoloc run locus.npz \
  --output posterior_susie.json \
  --susie \
  --external-ld \
  --ld-strategy r_mod
```

### 3. R Wrapper (`R/plexcoloc_r_interface.R`)

Two lightweight helpers are provided without requiring `reticulate` or `jsonlite` in the caller R session:
- `plexcoloc_run(input, output, python, susie, ld_source, strategy, s_thresh, rscript)`: forwards a prepared `.npz` file directly to `python -m plexcoloc run`, including `--susie`, `--matched-ld` / `--external-ld`, and `--ld-strategy`.
- `plexcoloc(beta, se, output, python)`: quick marginal matrix helper for 5-column `(beta, se)` matrices (does not accept `annotation`, `ld`, `n`, or `susie`; serialize to `.npz` and call `plexcoloc_run()` when LD or annotations are needed).

```r
source("R/plexcoloc_r_interface.R")

# Quick marginal call directly from R matrices (p x 5)
json_lines <- plexcoloc(beta_mat, se_mat, output = "posterior.json", python = "python3")

# Full SuSiE + external-LD call from a prepared NPZ archive
json_lines <- plexcoloc_run(
  input = "locus.npz",
  output = "posterior_susie.json",
  python = "python3",
  susie = TRUE,
  ld_source = "external",
  strategy = "r_mod",
  rscript = "Rscript"
)
```

### 4. Runnable Examples

Execute the bundled synthetic tutorials directly from the repository root:

```bash
# Python end-to-end demo (M1 artifact, M3 shedding reversal, M5 PAV rescue, M2 concordant, C != I guardrail, distinct_components rescue)
python examples/quickstart_tutorial.py

# R wrapper demo (set PLEXCOLOC_PYTHON if using a conda/venv python)
PLEXCOLOC_PYTHON="$(which python)" Rscript examples/r_interface_demo.R
```

---

## Output Schema & Practitioner `diagnostics` Guide

### CLI JSON Output (`plexcoloc run`)
The CLI writes a JSON object containing:
- `PP_M0` .. `PP_M5`: posterior probabilities for the six mechanism classes (summing to `1.0`).
- `PP_Causal`: primary causal target posterior (`PP_M2 + PP_M3 + PP_M4 + PP_M5`).
- `Therapeutic_Polarity_Alert`: equals `PP_M3`, flagging candidate soluble-receptor shedding / polarity reversal.
- `diagnostics`:
  - Without `--susie` (marginal mode, matching `evidence(..., diagnostics=diag)`): includes `log_evidence` and `distinct_components` (20 composite partition records).
  - With `--susie` (multi-signal mode, matching `combine_signal_results(..., return_details=True)`): includes `mode` (`best_causal_pair`), `calibrated_locus_posterior` (`False`), `P_any_causal_lower_bound`, `P_any_causal_upper_bound`, `n_combinations`, and per-layer `layers[k]` fields (`mode`, `converged`, `s_hat`, `ld_fallback`, `credible_sets`, `kriging_flags`).

### Python Return Objects
- `evidence(beta, se, ..., diagnostics=diag)` returns a 1D NumPy array `ev` of shape `(6,)` (apply `scipy.special.softmax(ev)` for `PP_M0..PP_M5`) and populates `diag["distinct_components"]` in place.
- `combine_signal_results(pair_results, return_details=True)` returns a dictionary with `"posterior"` (`np.ndarray` of shape `(6,)`), `"mode"`, `"selected_components"`, `"n_combinations"`, `"P_any_causal_lower_bound"`, `"P_any_causal_upper_bound"`, and `"calibrated_locus_posterior": False`.

### Index-Base Convention Inside `diagnostics`
- `diag["distinct_components"][i]["left_peak"]` and `"right_peak"` (from marginal `evidence()` or `plexcoloc run` without `--susie`) are **0-based** Python SNP indices (`0 .. p-1`).
- `diagnostics["layers"][k]["kriging_flags"]` (from `susie_rss()` or `plexcoloc run --susie`) are **1-based** R SNP indices (`1 .. p`); subtract `1` before indexing into Python/NumPy arrays (`credible_sets` is the integer count of retained credible sets).

### Decision Rules for Applied Users

| Observation in Output | Meaning | Recommended Action |
| :--- | :--- | :--- |
| `PP_Causal >= 0.90` and `max(PP_M2..M5) >= 0.50` | High-confidence causal target with identifiable mechanism class | Report both `PP_Causal` and dominant mechanism class. |
| `PP_Causal >= 0.90` and `max(PP_M2..M5) < 0.50` | Causal target supported, but sub-mechanism posterior is split (for example, weak eQTL or 2-layer input lacking eQTL and SomaScan) | Report as causal target (`mechanism-ambiguous`); **do not** interpret `argmax` or emit a polarity alert when layer 2 (`cis-eQTL`) is missing. |
| `PP_Causal >= 0.90`, `PP_M3 >= 0.90` (with layer 2 observed) | High-specificity polarity reversal (`100%` precision, `0` false alerts across 600 simulated loci) | Flag candidate agonist/antagonist polarity inversion at the strictest cutoff. Threshold `>= 0.50` gives `89%` recall with `0` `M2_Concordant` swaps, capturing real shedding loci such as *IL6R* (`0.653`), *IL1RN* (`0.724`), and *MST1* (`0.825`). |
| `PP_M0 > 0.80` despite strong GWAS + single-platform pQTL peaks | Distinct causal variants across layers, OR a single-platform bystander artifact colliding with a true 3-layer signal (for example, *SORT1*, *PLAU*, `soma_collision`) | Run marginal `evidence(..., diagnostics=diag)` (or `plexcoloc run` without `--susie`) and inspect `diag["distinct_components"]`. If the highest-weight partition isolates one plasma platform (`left_layers=[1], right_layers=[0, 2, 4]` or `left_layers=[0], right_layers=[1, 2, 4]`), re-evaluate with the dissociated platform set to `NaN` as a targeted 3-layer sensitivity check. |
| `s_hat > 0.15` (moderate) or `> 0.30` (severe) | External-LD mismatch between summary statistics and reference panel (for example, multi-allelic *APOE* `rs429358`/`rs7412`) | Verify allele phasing and strand alignment; for severe mismatch (`s_hat > 0.30`), obtain in-sample or ancestry-matched LD before accepting a negative or positive call. |

---

## Methodological Guardrails & Known Failure Modes

1. **Non-overlapping Cohort Assumption (`C = I` Enforced)**:
   In production `evidence()`, cross-layer null error correlation defaults to `c=I` and `correlated_blocks="reject"`. Passing non-zero cross-block error covariance (`c != I`) raises a `ValueError`, because naive cross-block factorization breaks reference-density invariance and block Woodbury approximations remain unstable at high-Z real loci. Under realistic biobank overlap (`|rho| <= 0.086`), `C = I` remained well-calibrated in simulation (`24/24` TP, `0/26` FP at `rho = 0.08`), and users with high sample overlap should verify key hits in zero-overlap GWAS cohorts (such as FinnGen).
2. **Same-Cis Bystander Platform Collisions (`soma_collision` / *SORT1* / *PLAU*)**:
   Because `PP_Causal` tests all-observed-layer coherence, an unrelated single-platform artifact in the same cis window is routed to `M0_NullDistinct` (`21/25` `soma_collision` loci, *SORT1* `0.144`, *PLAU* `1.0e-5`). Inspect `diag["distinct_components"]` as described above.
3. **Multi-Allelic Coding Haplotypes with External-LD Mismatch (*APOE*)**:
   At *APOE*, `rs429358` and `rs7412` drive strong opposing-sign effects (`|Z| > 97`) alongside severe external-LD mismatch (`s_hat = 0.34–0.37`), yielding `PP_Causal = 1.5e-34` under 1000G EUR reference LD.

---

## Documentation & Benchmark Reproduction

- Full Python, CLI, and R API documentation: [docs/API_REFERENCE.md](docs/API_REFERENCE.md)
- Benchmark summary (`800` simulated + `50` GWAS-only + `70` real loci across `9` methods, `11`-locus FinnGen R12 replication, `70/70` unit tests): [results/benchmarks/benchmark_summary_v1.1.1.md](results/benchmarks/benchmark_summary_v1.1.1.md)
- Unit test suite (`70` tests): `pytest -q`

## Citation & License

Released under the **MIT License**.

If you use `PlexColoc`, please cite the accompanying *Briefings in Bioinformatics* Problem Solving Protocol manuscript:
> Li Z. *PlexColoc: signed multi-layer Bayesian colocalization resolves protein-altering variant artifacts and therapeutic polarity across proteomics, transcriptomics, and disease GWAS.* (2026).
