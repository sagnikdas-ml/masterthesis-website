import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import plot_tree

from . import rq1, rq2, rq3

DP, MT, ORACLE, TREE, FOREST = "#4C72B0", "#DD8452", "#55A868", "#8172B3", "#937860"


def _bars(ax, labels, series, width=0.8):
    x = np.arange(len(labels))
    step = width / len(series)
    for i, (name, values, color) in enumerate(series):
        ax.bar(x - width / 2 + step * (i + .5), values, step, label=name, color=color)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.grid(axis="y", alpha=.3)


def oracle_vs_dp(table=None):
    table = rq1.benchmark_table(with_statistics=False) if table is None else table
    benchmarks = list(rq1.BENCHMARKS)
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(16, 4.5), sharey=True)
    for ax, benchmark in zip(axes, benchmarks):
        part = table[table.benchmark.eq(benchmark)]
        labels = [rq1.MODELS[m] for m in part.model]
        _bars(ax, labels, [("DP", part.dp, DP), ("MTBP", part.mtbp, MT), ("Oracle", part.oracle, ORACLE)])
        ax.set_title(rq1.BENCHMARKS[benchmark])
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    fig.tight_layout()
    return fig


def categories(summary=None, per_model=None):
    if summary is None:
        summary, per_model, _ = rq1.category_table()
    eligible = summary[summary.eligible].sort_values("delta")
    fig, ax = plt.subplots(figsize=(9, 8))
    y = np.arange(len(eligible))
    ax.barh(y, eligible.delta, color=[MT if d > 0 else DP for d in eligible.delta], alpha=.8)
    markers = dict(zip(rq1.MODELS, "osD^"))
    for model in per_model.columns:
        ax.scatter(per_model.loc[eligible.index, model], y, s=18, marker=markers[model], color="black",
                   label=rq1.MODELS[model], zorder=3)
    ax.set_yticks(y, eligible.index)
    ax.axvline(0, color="black", lw=.8)
    ax.set_xlabel("Balanced MTBP − DP (pp)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    return fig


def interventions(table=None):
    table = rq2.interventions() if table is None else table
    table = table[table.variant.isin(list(rq2.INTERVENTIONS))]
    order = list(rq2.INTERVENTIONS)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    y = np.arange(len(order))
    offsets = {"gemma4-12b": -.18, "qwen3-8b": .18}
    colors = {"gemma4-12b": DP, "qwen3-8b": MT}
    for model, g in table.groupby("model"):
        g = g.set_index("variant").loc[order]
        name = rq3.MODELS[model]
        axes[0].scatter(g.before, y + offsets[model], marker="|", s=120, color=colors[model])
        axes[0].scatter(g.after, y + offsets[model], marker="o", color=colors[model], label=name)
        axes[0].hlines(y + offsets[model], g.before, g.after, color=colors[model], alpha=.5)
        significant = g.p_holm.lt(.05).to_numpy()
        axes[1].errorbar(g.gain, y + offsets[model], xerr=[g.gain - g.lo, g.hi - g.gain], fmt="none", ecolor=colors[model])
        axes[1].scatter(g.gain[significant], (y + offsets[model])[significant], color=colors[model], zorder=3)
        axes[1].scatter(g.gain[~significant], (y + offsets[model])[~significant], facecolor="white",
                        edgecolor=colors[model], zorder=3, label=name)
        axes[2].barh(y + offsets[model], -g.harms, .34, color=colors[model], alpha=.9)
        axes[2].barh(y + offsets[model], g.rescues, .34, color=colors[model], alpha=.45)
    axes[0].set_yticks(y, [rq2.INTERVENTIONS[v] for v in order])
    axes[0].set_xlabel("MTBP accuracy (%): original | edited ●")
    axes[1].axvline(0, color="black", lw=.8)
    axes[1].set_xlabel("Edited − original (pp), 95% CI")
    axes[2].axvline(0, color="black", lw=.8)
    axes[2].set_xlabel("Harmed (left) and rescued (right) questions")
    axes[0].legend()
    for ax in axes:
        ax.grid(axis="x", alpha=.3)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


def artifacts(table=None):
    table = rq2.artifact_types() if table is None else table
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(table))
    ax.barh(y, table.prompts, color=[MT] * (len(table) - 1) + ["#AAAAAA"])
    for i, (count, total) in enumerate(zip(table.prompts, table["of"])):
        ax.text(count + .4, i, f"{count}/{total}", va="center", fontsize=9)
    ax.set_yticks(y, table.artifact)
    ax.invert_yaxis()
    ax.set_xlim(0, table["of"].max())
    ax.set_xlabel("Prompts tagged by Annotator 1 (tags may overlap)")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    return fig


def patterns(table=None, keep=("Numbers changed", "Math symbols changed", "Bengali text in MT")):
    table = rq2.automatic_patterns() if table is None else table
    table = table[table.pattern.isin(keep)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    y = np.arange(len(keep))
    for ax, model in zip(axes, rq2.MODELS):
        for present, offset, color, label in [(True, -.17, MT, "pattern present"), (False, .17, DP, "pattern absent")]:
            g = table[table.model.eq(model) & table.present.eq(present)].set_index("pattern").loc[list(keep)]
            ax.errorbar(g.fail_rate, y + offset, xerr=[g.fail_rate - g.lo, g.hi - g.fail_rate], fmt="o", color=color,
                        capsize=3, label=label)
            for yy, rate, n in zip(y + offset, g.fail_rate, g.dp_correct):
                ax.text(rate, yy - .14, f"n={n}", ha="center", fontsize=7, color=color)
        ax.set_title(rq3.MODELS[model])
        ax.set_xlabel("MTBP fails among DP-correct prompts (%), 95% CI")
        ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(y, list(keep))
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def roundtrip(table=None):
    table = rq2.roundtrip_meaning() if table is None else table
    fig, ax = plt.subplots(figsize=(7, 3.2))
    values = table.to_numpy()
    ax.imshow(values, cmap="Blues", vmin=0, vmax=values.max())
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, values[i, j], ha="center", va="center", color="white" if values[i, j] > values.max() / 2 else "black")
    ax.set_xticks(range(values.shape[1]), [c.replace("_", " ") for c in table.columns])
    ax.set_yticks(range(values.shape[0]), [c.replace("_", " ") for c in table.index])
    ax.set_xlabel("Round-trip meaning")
    ax.set_ylabel("Forward translation")
    fig.tight_layout()
    return fig


def routers(table=None):
    table = rq3.reference_routers() if table is None else table
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels, series = [], {"DP": [], "Decision tree": [], "Random forest": [], "Oracle": []}
    for model in rq3.MODELS:
        g = table[table.model.eq(model)].set_index("method")
        labels.append(rq3.MODELS[model])
        series["DP"].append(g.before.iloc[0])
        series["Decision tree"].append(g.loc["pareto_tree", "after"])
        series["Random forest"].append(g.loc["random_forest", "after"])
        series["Oracle"].append(g.oracle.iloc[0])
    _bars(ax, labels, [(k, v, c) for (k, v), c in zip(series.items(), [DP, TREE, FOREST, ORACLE])])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(45, 70)
    ax.legend(ncol=4, loc="upper center")
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    fig.tight_layout()
    return fig


def trees():
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    for ax, model in zip(axes, rq3.MODELS):
        saved = rq3.load_router(model, "pareto_tree")
        plot_tree(saved["model"], feature_names=saved["features"], class_names=["DP", "MTBP"], filled=True,
                  impurity=False, rounded=True, precision=4, ax=ax, fontsize=9)
        ax.set_title(rq3.MODELS[model])
    fig.tight_layout()
    return fig


ALL = {"fig5_1_oracle_vs_dp": oracle_vs_dp, "fig5_2_categories": categories, "fig5_3_artifacts": artifacts,
       "fig5_4_patterns": patterns, "fig5_5_roundtrip": roundtrip, "fig5_6_interventions": interventions,
       "fig5_7_routers": routers, "router_trees": trees}
