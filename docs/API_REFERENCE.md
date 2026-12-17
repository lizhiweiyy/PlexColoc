# PlexColoc API Reference (`v1.1.1`)

## 1. Python Package (`plexcoloc`)

Public symbols exported from `plexcoloc.__init__`:
- `CLASSES`: `['M0_NullDistinct', 'M1_Artifact', 'M2_Concordant', 'M3_SheddingRev', 'M4_CellSpecific', 'M5_CodingCausal']`
- `evidence`: single-signal marginal six-class log-evidence engine
- `susie_rss`: per-layer R `susieR::susie_rss` bridge with external-LD diagnostics (`r_mod` / `gate` / `cs_only`)
- `evidence_signal_pairs`: evaluate `evidence()` over all Cartesian combinations of per-layer conditional residuals
- `combine_signal_results`: aggregate multi-signal combination posteriors (`best_causal_pair`, optional `multiplicity_adjust`)
- `single_effect_residuals`: pure-Python fixed-prior IBSS residual helper (matched LD only)
- `standardize_z`: convert `(z, maf, n_eff)` to approximate per-SD `(beta, se)`
- `variant_priors`: compute `(p, 6)` mean-1 per-variant prior multipliers from scalar or multi-feature annotations
- `estimate_null_cov_genomewide` / `estimate_null`: guarded genome-wide null error correlation estimator
- `log_distinct`: exact `O(p)` off-diagonal product log-sum-exp for independent blocks
- `crossfit`: group cross-fitted empirical-Bayes mixture weights
- `pruned_rank_two`: research-only block Woodbury helper
- Additional constants in `plexcoloc.model`: `OMEGA = (0.10, 0.40, 1.20)`, `GWAS_OMEGA = (0.02, 0.08, 0.25)`

---

### `evidence(beta, se, r=None, c=None, annotation=None, composites=True, p_sig=1e-4, p_shared=1e-5, correlated_blocks="reject", diagnostics=None, molecular_scales=OMEGA, gwas_scales=GWAS_OMEGA, variant_diagnostics=None)`

Compute single-signal marginal six-class log-evidences across a 5-layer genomic locus.

#### Parameters
- **`beta`** (`np.ndarray`, shape `(p, 5)`): Effect-size estimates aligned across `p` variants to a common effect allele in layer order `[Olink, SomaScan, cis-eQTL, cis-sQTL, GWAS]`. Entire missing layers must be `np.nan`; per-variant missingness within an observed layer raises `ValueError`. Per-SD molecular QTLs and either per-SD quantitative or log-odds case-control GWAS effects can be passed directly against `gwas_scales`.
- **`se`** (`np.ndarray`, shape `(p, 5)`): Positive finite standard errors matching `beta` (same missing-layer `np.nan` mask).
- **`c`** (`np.ndarray` of shape `(5, 5)` or `None`, default `None`): Null error correlation matrix across layers. Defaults to `I_5`.
- **`annotation`** (`np.ndarray`, `dict`, or `None`, default `None`): Passed to `variant_priors()`:
  - `None`: uniform variant prior multipliers (`1.0`).
  - 1D array of shape `(p,)`: scalar VEP severity `a_j` (`M1: 1.2*a_j`, `M3: 0.3*a_j`, `M5: 1.2*a_j`).
  - `dict[str, array-like]` (used in manuscript benchmarks): optional equal-length keys `consequence` (Ensembl VEP strings mapped via `SEVERITY`), `rsa` (`M1: 1.2*sev + 0.6*rsa`), `spliceai` and `cleavage` (`M3: 0.3*sev + spliceai + cleavage`), and `alphamissense`, `sift`, `polyphen` (`M5: 1.2*max(alphamissense, 1-sift, polyphen, sev)`). Normalized to mean `1.0` across `p` variants (`log pi_{j,m} = score_{j,m} - logsumexp(score_{.,m}) + log(p)`).
- **`p_sig`** (`float`, default `1e-4`): Per-variant prior probability of a single-layer association (also used as `p_sig^2` for distinct-variant composite blocks in `M0`).
- **`p_shared`** (`float`, default `1e-5`): Per-variant prior probability of a shared multi-layer causal configuration (`M2`..`M5`).
- **`correlated_blocks`** (`str`, default `"reject"`): Guardrail for non-zero cross-block error covariance. Must remain `"reject"` with `c = I` in production; passing `c != I` or legacy `"marginal_product"` / `"woodbury_topk"` raises `ValueError`.
- **`diagnostics`** (`dict` or `None`, default `None`): Optional mutable dictionary populated in place with `log_evidence` (length-6 list) and `distinct_components` (list of 20 composite partition records, each containing `left_layers`, `right_layers`, **0-based** Python peak indices `left_peak` and `right_peak`, `log_peak`, and `log_product_sum`).
- **`variant_diagnostics`** (`dict` or `None`, default `None`): Optional mutable dictionary populated with length-`p` per-SNP log-evidence vectors for `M2`..`M5`.

#### Returns
- `ev` (`np.ndarray`, shape `(6,)`): Unnormalized log-evidences for `M0` through `M5`. Compute class posteriors via `post = scipy.special.softmax(ev)`, causal target posterior `PP_Causal = float(post[2:].sum())`, and `Therapeutic_Polarity_Alert = float(post[3])`.

---

### `susie_rss(z, se, ld=None, *, n=None, matched=False, L=3, rscript="Rscript", timeout=600, strategy=None, s_thresh=0.15, external=False)`

Fit per-layer `susieR::susie_rss` decomposition with external-LD mismatch diagnostics (`estimate_s_rss`).

#### Key Parameters
- **`z`, `se`** (`np.ndarray`, shape `(p,)`): Finite Z-scores (`beta / se`) and positive standard errors for a single observed layer.
- **`ld`** (`np.ndarray`, shape `(p, p)` or `None`): Variant-by-variant LD correlation matrix aligned to the **exact same effect allele** as `beta` (when flipping SNP `j`, multiply row `j` and column `j` of `ld` by `-1`). If `None` or `n is None` or `n < 100`, returns a 1-component marginal summary.
- **`n`** (`float` or `None`): Positive effective sample size, or `np.inf` to request `susieR` large-sample mode when `N` is unknown (`np.nan` raises `ValueError`).
- **`matched` / `external`** (`bool`): Set `matched=True` for cohort-native in-sample LD, or `external=True` (`matched=False`) for external reference LD (such as 1000G EUR).
- **`strategy`** (`"r_mod"`, `"gate"`, `"cs_only"`, `"naive"`, or `None`, default `"r_mod"`):
  - `"r_mod"` (default): Applies `R_mod = (1 - s_hat) R + s_hat I` regularization using `susieR::estimate_s_rss`.
  - `"gate"`: Falls back to marginal summary when `s_hat > s_thresh`.
  - `"cs_only"`: Retains credible-set components without `R_mod` shrinkage (`matched=True` only).
- **`L`** (`int`, default `3`): Maximum single-effect components per layer (bounding 4-layer Cartesian combinations at `<= 81`).
- **`rscript`** (`str`, default `"Rscript"`): R executable with **`susieR (>= 0.14.2)`** and **`jsonlite`** installed.

#### Returns
`dict` containing conditional residual matrices `z` `(L_eff, p)` and `se` `(L_eff, p)`, `mode`, `converged`, `s_hat`, `ld_fallback`, `credible_sets` (integer count of credible sets), and `kriging_flags` (**1-based** R variant indices from `susieR`; subtract `1` when indexing into Python arrays). Layers with `<= 1` credible set or non-convergence revert to a single marginal component (`L_eff = 1`).

---

### `evidence_signal_pairs(summaries, c=None, annotation=None, **kwargs)` & `combine_signal_results(results, mode="best_causal_pair", *, multiplicity_adjust=False, return_details=False)`

- **`evidence_signal_pairs(summaries, ...)`**: Takes `summaries` mapping observed layer index `k in 0..4` to `{"z": (L_k, p), "se": (L_k, p)}` from `susie_rss()` and evaluates `evidence()` on every Cartesian combination. Returns a list of dicts `{components, log_evidence, posterior}`.
- **`combine_signal_results(results, ...)`**: Summarizes the combination list using `mode="best_causal_pair"` (returns the full 6-class posterior of the combination maximizing `PP_Causal`; `calibrated_locus_posterior=False`). Optional `multiplicity_adjust=True` divides `M2`..`M5` prior odds by `len(results)`. With `return_details=True`, also returns `selected_components`, `n_combinations`, `P_any_causal_lower_bound`, `P_any_causal_upper_bound`, and `P_any_causal_independence_approx`.

---

### `standardize_z(z, maf, n_eff)` & `variant_priors(annotation=None, n=None)`

- **`standardize_z(z, maf, n_eff)`**: Returns `(beta, se)` where `se = 1 / sqrt(2 * maf * (1 - maf) * (n_eff + z^2))` and `beta = z * se` (`n_eff = 4 / (1/n_case + 1/n_control)` for case-control traits). Do not apply to already per-SD or log-odds estimates.
- **`variant_priors(annotation=None, n=None)`**: Returns `(p, 6)` positive prior multipliers averaging `1.0` per column (`M0`..`M5`).

---

## 2. Command-Line Interface (`plexcoloc`)

```bash
plexcoloc run <input.npz> --output <result.json> \
  [--susie] \
  [--matched-ld | --external-ld] \
  [--ld-strategy {r_mod,gate,cs_only}] \
  [--s-thresh 0.15] \
  [--rscript Rscript]
```

**Input `.npz` keys** (loaded with `allow_pickle=False`):
- Required: `beta` `(p, 5)`, `se` `(p, 5)`.
- Optional: `annotation` (1D scalar array `(p,)`; use the Python API for multi-feature annotation dictionaries), `ld` `(p, p)` or `(5, p, p)`, `n` `(5,)` (or scalar), `c` `(5, 5)`.

Additional subcommands:
- `plexcoloc estimate-cnull <z.npy> --output <cnull.json> --genomewide --independent [--non-overlapping]`
- `plexcoloc benchmark --project <repo_root> --phase {prepare,simulate,r,score,stress,scalability,report,all}`

---

## 3. R Interface (`R/plexcoloc_r_interface.R`)

- `plexcoloc_run(input, output, python = "python", susie = FALSE, ld_source = c("none", "matched", "external"), strategy = NULL, s_thresh = 0.15, rscript = "Rscript")`: Runs `python -m plexcoloc run` on a local `.npz` archive and returns the JSON lines invisibly.
- `plexcoloc(beta, se, output, python = "python")`: Lightweight marginal helper accepting two `(p, 5)` R matrices (`beta`, `se`), serializing them to a temporary `.npz` via NumPy, and invoking `plexcoloc_run()`. Does not forward `annotation`, `ld`, `n`, or `susie`; prepare an `.npz` file and call `plexcoloc_run()` for multi-signal or annotated runs.
