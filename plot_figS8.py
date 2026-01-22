# -*- coding: utf-8 -*-
"""
Reproduce 2x2 SHAP panel figure similar to Fig. S8:
(a) beeswarm (bacterial)  (b) mean(|SHAP|) bar (bacterial)
(c) beeswarm (fungal)     (d) mean(|SHAP|) bar (fungal)

Inputs (from train_and_shap.py outdir):
- X_features.csv
- shap_bacterial.npy
- shap_fungal.npy
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


def make_explanation(shap_values: np.ndarray, X: pd.DataFrame):
    base_values = np.zeros((X.shape[0],), dtype=float)
    return shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=X.values,
        feature_names=list(X.columns),
    )


def reorder_exp(exp: shap.Explanation, order=("T", "RH", "W", "UV")):
    name_to_idx = {n: i for i, n in enumerate(exp.feature_names)}
    idx = [name_to_idx[n] for n in order if n in name_to_idx]
    return shap.Explanation(
        values=exp.values[:, idx],
        base_values=exp.base_values,
        data=exp.data[:, idx],
        feature_names=[exp.feature_names[i] for i in idx],
    )


def plot_panels(exp, ax_bee, ax_bar, left_label, right_label, max_display=4):
    shap.plots.beeswarm(exp, max_display=max_display, show=False, ax=ax_bee)
    ax_bee.set_title("")
    ax_bee.text(-0.08, 1.03, left_label, transform=ax_bee.transAxes,
                fontsize=12, fontweight="bold", va="bottom")

    shap.plots.bar(exp, max_display=max_display, show=False, ax=ax_bar)
    ax_bar.set_title("")
    ax_bar.text(-0.08, 1.03, right_label, transform=ax_bar.transAxes,
                fontsize=12, fontweight="bold", va="bottom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True, help="Directory containing X_features.csv and shap_*.npy")
    ap.add_argument("--savefig", default="", help="If set, save figure to this path (e.g., Fig_S8.png)")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    indir = Path(args.indir)
    X = pd.read_csv(indir / "X_features.csv")
    shap_bac = np.load(indir / "shap_bacterial.npy")
    shap_fun = np.load(indir / "shap_fungal.npy")

    exp_bac = reorder_exp(make_explanation(shap_bac, X), order=("T", "RH", "W", "UV"))
    exp_fun = reorder_exp(make_explanation(shap_fun, X), order=("T", "RH", "W", "UV"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 6), dpi=args.dpi)

    plot_panels(exp_bac, axes[0, 0], axes[0, 1], "(a)", "(b)", max_display=4)
    plot_panels(exp_fun, axes[1, 0], axes[1, 1], "(c)", "(d)", max_display=4)

    plt.tight_layout()

    if args.savefig:
        out = Path(args.savefig)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=args.dpi, bbox_inches="tight")
        print("Saved figure to:", out.resolve())

    plt.show()


if __name__ == "__main__":
    main()
