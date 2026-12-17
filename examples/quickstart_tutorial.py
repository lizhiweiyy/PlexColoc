#!/usr/bin/env python3
"""Minimal reproducible PlexColoc tutorial across 6 canonical scenarios.

Demonstrates:
1. M1_Artifact: single-platform Olink PAV epitope artifact (rejected: PP_Causal ~ 0)
2. M3_SheddingRev: soluble receptor shedding reversal (captured + Therapeutic_Polarity_Alert)
3. M5_CodingCausal: true coding causal variant rescue with multi-feature annotation dictionary
4. M2_Concordant: concordant expression-mediated causal target
5. Guardrail check: C != I sample-overlap rejection (ValueError)
6. Bystander platform collision diagnosis via diagnostics['distinct_components'] and 3-layer rescue
"""

import numpy as np
from scipy.special import softmax
from plexcoloc import evidence


def make_synthetic_locus(
    p: int = 80,
    peak: int = 40,
    z_vec=(0.0, 0.0, 0.0, np.nan, 0.0),
    se_val: float = 0.03,
    seed: int = 42,
):
    """Build a synthetic 5-layer locus with optional local peak at `peak`."""
    rng = np.random.default_rng(seed)
    se = np.full((p, 5), se_val, dtype=float)
    z = rng.normal(0.0, 0.6, size=(p, 5))
    for k, zk in enumerate(z_vec):
        if np.isnan(zk):
            se[:, k] = np.nan
            z[:, k] = np.nan
        elif zk != 0.0:
            decay = np.exp(-0.5 * ((np.arange(p) - peak) / 2.2) ** 2)
            z[:, k] += zk * decay
    beta = z * se
    return beta, se


def summarize(ev):
    post = softmax(ev)
    return {
        "PP_M0": float(post[0]),
        "PP_M1": float(post[1]),
        "PP_M2": float(post[2]),
        "PP_M3": float(post[3]),
        "PP_M4": float(post[4]),
        "PP_M5": float(post[5]),
        "PP_Causal": float(post[2:].sum()),
        "Therapeutic_Polarity_Alert": float(post[3]),
    }


def main():
    print("=" * 72)
    print("PlexColoc v1.1.1 Quickstart Tutorial (6 Canonical Scenarios)")
    print("=" * 72)

    # Scenario 1: M1 Epitope / PAV Artifact (Olink-only missense peak, null GWAS)
    beta, se = make_synthetic_locus(z_vec=(12.0, 0.2, 0.1, np.nan, 0.3), seed=101)
    ann_pav = np.zeros(80)
    ann_pav[40] = 0.85
    r1 = summarize(evidence(beta, se, annotation=ann_pav))
    print(
        f"\n[1] M1 Epitope Artifact (Olink-only PAV, null GWAS):"
        f"\n    PP_Causal = {r1['PP_Causal']:.4f} | PP_M1 = {r1['PP_M1']:.4f} "
        f"| Polarity Alert = {r1['Therapeutic_Polarity_Alert']:.4f}"
    )

    # Scenario 2: M3 Soluble Receptor Shedding Reversal (IL6R-like)
    beta, se = make_synthetic_locus(z_vec=(10.5, 9.8, -6.5, np.nan, -7.2), seed=102)
    r2 = summarize(evidence(beta, se))
    print(
        f"\n[2] M3 Receptor Shedding Polarity Reversal (Olink/Soma +, eQTL/GWAS -):"
        f"\n    PP_Causal = {r2['PP_Causal']:.4f} | PP_M3 = {r2['PP_M3']:.4f} "
        f"| Polarity Alert = {r2['Therapeutic_Polarity_Alert']:.4f}"
    )

    # Scenario 3: M5 Causal Coding Variant / PAV Rescue using multi-feature annotation dict
    beta, se = make_synthetic_locus(z_vec=(11.0, 7.5, 0.2, np.nan, 6.8), seed=103)
    ann_dict = {
        "consequence": ["intron_variant"] * 80,
        "polyphen": np.zeros(80),
        "sift": np.ones(80),
        "alphamissense": np.zeros(80),
    }
    ann_dict["consequence"][40] = "missense_variant"
    ann_dict["polyphen"][40] = 0.96
    ann_dict["sift"][40] = 0.02
    ann_dict["alphamissense"][40] = 0.92
    r3 = summarize(evidence(beta, se, annotation=ann_dict))
    print(
        f"\n[3] M5 Causal Coding PAV Rescue (multi-feature VEP dict, no eQTL):"
        f"\n    PP_Causal = {r3['PP_Causal']:.4f} | PP_M5 = {r3['PP_M5']:.4f} "
        f"| PP_M1 = {r3['PP_M1']:.4f}"
    )

    # Scenario 4: M2 Concordant Expression-Mediated Target
    beta, se = make_synthetic_locus(z_vec=(8.8, 8.2, 7.4, np.nan, 6.4), seed=104)
    r4 = summarize(evidence(beta, se))
    print(
        f"\n[4] M2 Concordant Expression-Mediated Causality (all positive):"
        f"\n    PP_Causal = {r4['PP_Causal']:.4f} | PP_M2 = {r4['PP_M2']:.4f} "
        f"| Polarity Alert = {r4['Therapeutic_Polarity_Alert']:.4f}"
    )

    # Scenario 5: Guardrail Demonstration (non-identity C rejected in production)
    C_bad = np.eye(5)
    C_bad[0, 4] = C_bad[4, 0] = 0.20
    try:
        evidence(beta, se, c=C_bad)
    except ValueError as exc:
        print(f"\n[5] Guardrail Check (C != I rejected cleanly):\n    ValueError: {exc}")

    # Scenario 6: Bystander single-platform collision (SORT1-like) & distinct_components rescue
    beta6, se6 = make_synthetic_locus(peak=55, z_vec=(9.2, 0.0, 7.5, np.nan, 7.0), seed=106)
    decay_bystander = np.exp(-0.5 * ((np.arange(80) - 18) / 2.2) ** 2)
    beta6[:, 1] += 11.5 * decay_bystander * se6[:, 1]  # unrelated SomaScan peak at SNP 18
    diag6 = {}
    r6_full = summarize(evidence(beta6, se6, diagnostics=diag6))
    top_part = max(diag6["distinct_components"], key=lambda item: item["log_product_sum"])
    # Targeted 3-layer sensitivity check dropping the dissociated bystander platform
    beta6_3layer = beta6.copy()
    se6_3layer = se6.copy()
    beta6_3layer[:, 1] = np.nan
    se6_3layer[:, 1] = np.nan
    r6_rescue = summarize(evidence(beta6_3layer, se6_3layer))
    print(
        f"\n[6] Bystander Platform Collision Diagnosis & 3-Layer Rescue:"
        f"\n    4-layer PP_Causal = {r6_full['PP_Causal']:.4f} (PP_M0 = {r6_full['PP_M0']:.4f})"
        f"\n    Top distinct partition: left_layers={top_part['left_layers']} @ SNP {top_part['left_peak']}"
        f" x right_layers={top_part['right_layers']} @ SNP {top_part['right_peak']} (0-based)"
        f"\n    3-layer sensitivity check (SomaScan=NaN): PP_Causal = {r6_rescue['PP_Causal']:.4f} "
        f"(PP_M2 = {r6_rescue['PP_M2']:.4f})"
    )


if __name__ == "__main__":
    main()
