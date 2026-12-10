"""Build the report figure and tables from the synthetic results.

Usage (from the code/ folder, after run_synthetic.py):
    python make_figures.py

Writes to ../results/:
    fig_synthetic.png        2 x 2 figure: accuracy and feature recovery vs subset size
    tables_synthetic.md      the numbers behind the report tables, ready to paste

Methods added to fs_methods.SELECTORS (Random Forest, ReliefF) appear
automatically after re-running run_synthetic.py; their styles are fixed below
so each method keeps the same color and marker in every figure.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
N_FEATURES = 256
N_INFORMATIVE = {"standard": 20, "xor": 4}
TITLES = {"standard": "Standard", "xor": "XOR"}
BASELINE = "All features"
CLF = "SVM-RBF"            # classifier shown in the figure; the tables list both

# method -> (color, marker, line style); fixed so color follows the method
STYLE = {
    "ANOVA": ("#2a78d6", "o", "-"),
    "L1": ("#eb6834", "s", "--"),
    "RFE": ("#1baf7a", "^", "-."),
    "RandomForest": ("#eda100", "D", ":"),
    "ReliefF": ("#e87ba4", "v", (0, (5, 1))),
}
LABELS = {"RandomForest": "Random Forest"}
GRAY = "#6b6a63"
REFERENCE = "All features (a, b) / random (c, d)"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e2dc", "grid.linewidth": 0.6,
    "axes.edgecolor": "#8a8980", "xtick.color": "#4a4a45", "ytick.color": "#4a4a45",
    "legend.frameon": False,
})


def plot_lines(ax, frame, value, methods):
    for i, method in enumerate(methods):
        rows = frame[frame.method == method].sort_values("k")
        color, marker, line = STYLE[method]
        dodge = 1.0 + 0.035 * (i - (len(methods) - 1) / 2)   # keep error bars apart
        ax.errorbar(rows.k * dodge, rows[value], yerr=rows[value + "_ci95"], label=LABELS.get(method, method),
                    color=color, marker=marker, linestyle=line, linewidth=1.6,
                    markersize=5, capsize=2, elinewidth=0.8)
    ax.set_xscale("log", base=2)
    ks = sorted(frame[frame.method != BASELINE].k.unique())
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()


def make_figure(scores, selection):
    methods = [m for m in STYLE if m in set(scores.method)]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.4), sharex="col")
    for col, dataset in enumerate(["standard", "xor"]):
        sc = scores[(scores.dataset == dataset) & (scores.clf == CLF)]
        se = selection[selection.dataset == dataset]

        ax = axes[0, col]
        plot_lines(ax, sc, "test_acc", methods)
        base = sc[sc.method == BASELINE].test_acc.iloc[0]
        ax.axhline(base, color=GRAY, linestyle=(0, (1, 1.5)), linewidth=1.4,
                   label=REFERENCE)
        ax.set_title(f"({'ab'[col]}) {TITLES[dataset]}: test accuracy, {CLF}")
        ax.set_ylabel("Test accuracy")
        if dataset == "standard":
            ax.set_ylim(0.84, 1.0)
        else:   # widen only if a method actually learns XOR
            top = (sc.test_acc + sc.test_acc_ci95).max()
            ax.set_ylim(0.40, 0.70 if top < 0.68 else 1.0)

        ax = axes[1, col]
        plot_lines(ax, se, "full_recall_informative", methods)
        ks = sorted(se[se.method != BASELINE].k.unique())
        ax.plot(ks, [k / N_FEATURES for k in ks], color=GRAY, linestyle=(0, (1, 1.5)),
                linewidth=1.4, label=REFERENCE)
        ax.set_title(f"({'cd'[col]}) {TITLES[dataset]}: informative-feature recall")
        ax.set_ylabel("Recall")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Number of selected features k")

    handles, labels = [], []
    for ax in (axes[0, 0], axes[1, 0]):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    order = sorted(range(len(labels)), key=lambda i: labels[i] == REFERENCE)  # reference last
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.005),
               handlelength=2.0, handletextpad=0.4, columnspacing=0.9, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    path = os.path.join(RESULTS, "fig_synthetic.png")
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    return path


def pm(row, col, digits=3):
    return f"{row[col]:.{digits}f} ± {row[col + '_ci95']:.{digits}f}"


def paired_differences():
    """Per-repetition accuracy differences between methods (and vs the baseline)."""
    from harness import ci95
    raw = pd.read_csv(os.path.join(RESULTS, "synthetic_scores_raw.csv"))
    rows = []
    for dataset, k in N_INFORMATIVE.items():
        data = raw[raw.dataset == dataset]
        methods = [m for m in STYLE if m in set(data.method)]
        pairs = [(m, BASELINE) for m in methods]
        pairs += [(a, b) for i, a in enumerate(methods) for b in methods[i + 1:]]
        for clf in sorted(data.clf.unique()):
            def acc(method):
                size = N_FEATURES if method == BASELINE else k
                sel = data[(data.method == method) & (data.k == size) & (data.clf == clf)]
                return sel.sort_values("rep").test_acc.to_numpy()
            for first, second in pairs:
                diff = acc(first) - acc(second)
                rows.append({"dataset": dataset, "clf": clf, "first": first, "second": second,
                             "diff": diff.mean(), "ci95": ci95(diff),
                             "wins": int((diff > 0).sum()), "n": len(diff)})
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "synthetic_paired.csv"), index=False)
    return rows


def make_tables(scores, selection):
    lines = ["# Synthetic results (mean ± 95% CI half-width across repetitions)", ""]
    n_reps = int(scores.n_reps.iloc[0])
    lines.append(f"Repetitions: {n_reps}. Each repetition: 800 training and 200 test samples.\n")

    lines.append("## Table A. Selection quality at k = number of informative features\n")
    lines.append("| Dataset | Method | k | Precision (informative) | Precision (informative or redundant) "
                 "| Jaccard stability | Selection time (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for dataset, k in N_INFORMATIVE.items():
        rows = selection[(selection.dataset == dataset) & (selection.k == k)
                         & (selection.method != BASELINE)]
        for _, r in rows.iterrows():
            lines.append(f"| {dataset} | {r.method} | {k} | {pm(r, 'full_precision_informative')} | "
                         f"{pm(r, 'full_precision_relevant')} | {pm(r, 'jaccard_stability')} | "
                         f"{pm(r, 'runtime_s_mean')} |")
    lines.append("")

    lines.append("## Table B. Classification, every subset size\n")
    lines.append("| Dataset | Method | k | Classifier | CV train acc | CV val acc | "
                 "Test acc | Test macro-F1 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in scores.iterrows():
        lines.append(f"| {r.dataset} | {r.method} | {int(r.k)} | {r.clf} | {pm(r, 'cv_train_acc_mean')} | "
                     f"{pm(r, 'cv_val_acc_mean')} | {pm(r, 'test_acc')} | {pm(r, 'test_f1')} |")
    lines.append("")

    lines.append("## Table C. Selection, every subset size\n")
    lines.append("| Dataset | Method | k | Recall (informative) | Precision (informative) | "
                 "Precision (inf. or redundant) | Jaccard | Time (s) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in selection[selection.method != BASELINE].iterrows():
        lines.append(f"| {r.dataset} | {r.method} | {int(r.k)} | {pm(r, 'full_recall_informative')} | "
                     f"{pm(r, 'full_precision_informative')} | {pm(r, 'full_precision_relevant')} | "
                     f"{pm(r, 'jaccard_stability')} | {pm(r, 'runtime_s_mean')} |")
    lines.append("")

    lines.append("## Table D. Paired test-accuracy differences at k = number of informative features\n")
    lines.append("Difference = first minus second, computed within each repetition (same dataset and split), "
                 "then averaged. An interval that excludes zero indicates a consistent difference.\n")
    lines.append("| Dataset | Classifier | Comparison | Mean difference ± 95% CI | Repetitions won |")
    lines.append("|---|---|---|---|---|")
    for row in paired_differences():
        lines.append(f"| {row['dataset']} | {row['clf']} | {row['first']} vs {row['second']} | "
                     f"{row['diff']:+.3f} ± {row['ci95']:.3f} | {row['wins']}/{row['n']} |")
    path = os.path.join(RESULTS, "tables_synthetic.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def main():
    scores = pd.read_csv(os.path.join(RESULTS, "synthetic_scores.csv"))
    selection = pd.read_csv(os.path.join(RESULTS, "synthetic_selection.csv"))
    print("Wrote", make_figure(scores, selection))
    print("Wrote", make_tables(scores, selection))


if __name__ == "__main__":
    main()
