"""Regenerate the PHMF-MOGP v1 figures from the bundled aggregate results."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
INK = "#182D3F"
MUTED = "#4A6072"
BLUE = "#0F4D92"
TEAL = "#117E7A"
ORANGE = "#A55120"
GREY = "#6A7681"
GRID = "#E1E8EE"
PALE_BLUE = "#EDF4FC"
PALE_TEAL = "#EAF5F3"
PALE_GREY = "#F3F6F8"

TARGETS = [
    ("YS_MPa", "Yield strength"),
    ("UTS_MPa", "Ultimate strength"),
    ("elongation_fracture_pct", "Fracture elongation"),
]
MODELS = [
    ("domain_mean_zero", "Domain mean", GREY, "o"),
    ("ridge", "Ridge", ORANGE, "s"),
    ("PHMF_MOGP_direct", "Direct PHMF-MOGP", BLUE, "D"),
    ("PHMF_MOGP_end_to_end", "End-to-end PHMF-MOGP", TEAL, "^"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelcolor": INK,
    "axes.edgecolor": GREY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def read_rows(filename):
    with (DATA / filename).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def export(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(HERE / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def heading(fig, title, subtitle):
    fig.text(0.06, 0.958, title, fontsize=22, fontweight="bold", va="top")
    fig.text(0.06, 0.885, subtitle, fontsize=11, color=MUTED, va="top")


def panel_title(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", fontsize=13, fontweight="bold", pad=12)


def legend_handle(label, color, marker):
    return Line2D([], [], marker=marker, color=color, linestyle="none", markersize=7, label=label)


def method():
    config = json.loads((DATA / "phmf_cv_v1.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(12, 6.4))
    heading(fig, "PHMF-MOGP model and evaluation",
            "Two sparse multi-output Gaussian processes link LPBF process settings to tensile properties.")
    ax = fig.add_axes([0.06, 0.065, 0.88, 0.765])
    ax.set(xlim=(0, 100), ylim=(0, 64))
    ax.axis("off")

    def box(x, y, width, height, title, body, fill, accent=INK):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=0.9",
            facecolor=fill, edgecolor=GRID, linewidth=0.9,
        ))
        ax.text(x + 1.45, y + height - 1.6, title, va="top", fontsize=11.6,
                fontweight="bold", color=accent)
        ax.text(x + 1.45, y + height - 5.3, body, va="top", fontsize=9.4,
                color=INK, linespacing=1.4)

    def arrow(start, end, color, style="-"):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                     color=color, linewidth=1.6, linestyle=style))

    box(0, 41, 22, 17, "Process & material",
        "Laser power, scan speed,\nhatch spacing, layer thickness,\nenergy and material descriptors", PALE_GREY)
    box(26, 41, 22, 17, "Stage 1 · Morphology GP",
        "Sparse variational LMC\nPhysics-informed Matérn kernels\nTarget × measurement tasks", PALE_BLUE, BLUE)
    box(52, 41, 22, 17, "Joint pore posterior",
        f"Porosity, size and shape\n{config['mc_samples']} joint Monte Carlo draws\nper held-out fold", PALE_TEAL, TEAL)
    box(78, 26, 22, 19, "Stage 2 · Property GP",
        "Trained on measured pores\nDomain and descriptor metadata\nDomain-standardized residuals", PALE_BLUE, BLUE)
    box(26, 20, 22, 15, "Stage 1 training targets",
        "A–C · optical microscopy, XCT\n         and Archimedes porosity\nD · porosity from relative density", PALE_GREY)
    box(52, 20, 22, 15, "Measured pore inputs",
        "A · porosity, Dmax, NPR\nB/C · porosity, D95,\n        1 − mean sphericity", PALE_GREY)
    box(78, 7, 22, 13, "Property predictions",
        "Yield and ultimate strength\nFracture elongation and intervals", PALE_GREY)

    arrow((22, 50), (26, 50), BLUE)
    arrow((48, 50), (52, 50), TEAL)
    ax.plot([74, 89], [50, 50], color=TEAL, linewidth=1.6)
    arrow((89, 50), (89, 45), TEAL)
    ax.text(87, 51.1, "End-to-end", va="bottom", ha="center", color=TEAL, fontsize=9.4)
    arrow((37, 35), (37, 41), GREY, "--")
    arrow((74, 30), (78, 30), BLUE)
    ax.text(63, 36.2, "Direct evaluation", ha="center", color=BLUE, fontsize=9.4)
    arrow((89, 26), (89, 20), BLUE)

    box(0, 0, 74, 13, "Process-grouped nested cross-validation",
        f"{len(config['outer_folds'])} outer test folds · {config['inner_folds']} inner folds for stage-specific model selection\n"
        "Fit transforms on training rows. Keep all rows from a process in the same fold.", PALE_GREY)
    export(fig, "01_method")


def stage2_results():
    rows = read_rows("stage2_model_comparison.csv")
    assert {row["evaluation_scale"] for row in rows} == {"domain_standardized_residual"}
    metrics = {(row["model"], row["target_name"]): row for row in rows}
    fig, (mae, nlpd) = plt.subplots(1, 2, figsize=(12, 5.15))
    fig.subplots_adjust(left=0.09, right=0.965, top=0.71, bottom=0.24, wspace=0.28)
    heading(fig, "Mechanical-property prediction on held-out processes",
            "PHMF-MOGP v1 · Five outer folds · Domain-standardized property residuals")
    panel_title(mae, "a", "Point prediction")
    panel_title(nlpd, "b", "Probabilistic prediction")
    x = np.arange(len(TARGETS))
    for index, (model, _, color, marker) in enumerate(MODELS):
        scores = [metrics[model, target] for target, _ in TARGETS]
        offset = (index - 1.5) * 0.15
        means = [float(score["mae_mean"]) for score in scores]
        spread = [float(score["mae_std"]) for score in scores]
        mae.errorbar(x + offset, means, yerr=spread, fmt=marker, color=color,
                     markersize=6.5, elinewidth=1.35, capsize=3, zorder=3)
        gains = [float(metrics["domain_mean_zero", target]["nlpd_mean"]) - float(score["nlpd_mean"])
                 for (target, _), score in zip(TARGETS, scores)]
        nlpd.scatter(x + offset, gains, color=color, marker=marker, s=45, zorder=3)

    for ax in (mae, nlpd):
        ax.set_xticks(x, ["Yield\nstrength", "Ultimate\nstrength", "Fracture\nelongation"])
        ax.set_xlim(-0.48, 2.48)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=7)
    mae.set(ylim=(0.37, 1.02), ylabel="Residual MAE  ·  lower is better")
    mae.yaxis.set_major_locator(MultipleLocator(0.15))
    nlpd.axhline(0, linewidth=1, color=GREY, linestyle=(0, (4, 3)), zorder=1)
    nlpd.set(ylim=(-0.045, 0.44), ylabel="NLPD gain over domain mean  ·  higher is better")
    nlpd.yaxis.set_major_locator(MultipleLocator(0.1))
    handles = [legend_handle(label, color, marker) for _, label, color, marker in MODELS]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.1), ncol=4, columnspacing=2)
    fig.text(0.06, 0.022,
             "Panel a shows fold mean ± 1 SD. Panel b shows domain-mean NLPD minus model NLPD, averaged across folds.",
             fontsize=9, color=MUTED)
    export(fig, "02_prediction_performance")


def diagnostics():
    scenarios = [
        ("stage1_mean_plugin", "Stage 1 posterior mean"),
        ("full_mc_expected", "Full Monte Carlo"),
        ("oracle_characteristic_pore_size_um", "Measured size"),
        ("oracle_shape_severity", "Measured shape"),
        ("oracle_porosity_fraction", "Measured porosity"),
        ("oracle_characteristic_pore_size_um+shape_severity", "Measured size + shape"),
        ("oracle_porosity_fraction+characteristic_pore_size_um", "Measured porosity + size"),
        ("oracle_porosity_fraction+shape_severity", "Measured porosity + shape"),
    ]
    scenario_data = {(row["scenario"], row["target_name"]): row for row in read_rows("scenario_metrics_pooled.csv")
                     if row["population"] == "all"}
    transfer_data = {(row["dataset_id"], row["target_name"]): row
                     for row in read_rows("path_relevant_xct_transfer_summary.csv")}
    xct_targets = [
        ("porosity_fraction", "Porosity (logit)"),
        ("D95_um", "D95 (log)"),
        ("irregularity_1_minus_mean_sphericity", "Irregularity (logit)"),
        ("Dmax_um", "Dmax (log)"),
    ]
    fig, (recovery, transfer) = plt.subplots(1, 2, figsize=(12, 5.75))
    fig.subplots_adjust(left=0.19, right=0.967, top=0.73, bottom=0.2, wspace=0.56)
    heading(fig, "Morphology input and low-fidelity transfer diagnostics",
            "PHMF-MOGP v1 · Pooled out-of-fold error recovery and matched nested Dataset D ablation")
    panel_title(recovery, "a", "Recovery with measured pore inputs")
    panel_title(transfer, "b", "Dataset D transfer to XCT tasks")

    scenario_y = np.arange(len(scenarios))
    markers = [("YS", BLUE, "o"), ("UTS", TEAL, "s"), ("TE", ORANGE, "^")]
    for index, ((target, _), (_, color, marker)) in enumerate(zip(TARGETS, markers)):
        fractions = [float(scenario_data[key, target]["fraction_of_direct_gain_preserved"])
                     for key, _ in scenarios]
        recovery.scatter(fractions, scenario_y + (index - 1) * 0.22, color=color,
                         marker=marker, s=34, zorder=3)
    recovery.axvline(1, color=GREY, linestyle=(0, (4, 3)), linewidth=1)
    recovery.axhline(1.5, color=GRID, linewidth=1)
    recovery.set_yticks(scenario_y, [label for _, label in scenarios])
    recovery.set(xlim=(0, 1.065), ylim=(7.55, -0.55),
                 xlabel="Direct-model residual MAE gain retained")
    recovery.xaxis.set_major_locator(MultipleLocator(0.25))
    recovery.xaxis.set_major_formatter(PercentFormatter(1))

    transfer_y = np.arange(len(xct_targets))
    datasets = [("B", BLUE, "o"), ("C", ORANGE, "D")]
    for index, (dataset, color, marker) in enumerate(datasets):
        for row_index, (target, _) in enumerate(xct_targets):
            row = transfer_data[dataset, target]
            delta = float(row["mean_delta_mae_without_minus_with_D"])
            low = float(row["bootstrap_ci_2_5"])
            high = float(row["bootstrap_ci_97_5"])
            transfer.errorbar(
                delta, row_index + (index - 0.5) * 0.29, xerr=[[delta - low], [high - delta]],
                fmt=marker, color=color, markersize=5.8, linewidth=1.3, capsize=2.3, zorder=3,
            )
    transfer.axvline(0, color=GREY, linestyle=(0, (4, 3)), linewidth=1)
    transfer.set_yticks(transfer_y, [label for _, label in xct_targets])
    transfer.set(xlim=(-0.145, 0.325), ylim=(3.55, -0.55),
                 xlabel="Transformed MAE gain from Dataset D")
    transfer.xaxis.set_major_locator(MultipleLocator(0.1))

    for ax, handles in (
        (recovery, [legend_handle(*item) for item in markers]),
        (transfer, [legend_handle(f"Dataset {name}", color, marker) for name, color, marker in datasets]),
    ):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines["left"].set_visible(False)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=len(handles))
    fig.text(0.06, 0.015,
             "Panel a substitutes measured descriptors into the posterior-mean inputs. "
             "Panel b shows paired MAE differences with 95% process-bootstrap intervals.",
             color=MUTED, fontsize=9)
    export(fig, "03_morphology_diagnostics")


if __name__ == "__main__":
    method()
    stage2_results()
    diagnostics()
