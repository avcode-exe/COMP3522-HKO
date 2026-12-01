"""Seed robustness of the end-to-end graph-level GraphSAGE.

A neural network trained on ~13k hours with a few hundred positives can move
with its random seed. The graph-level GNN is refit with seeds 1 and 2 (seed 0 is the main run) and each
seed is scored with its own validation-tuned threshold.

Run: python -m graph.seeds
"""

import numpy as np
import pandas as pd

from graph.build_graph import build_cowin_graph
from graph.common import pr_auc, rare_event_metrics, save_table, split_names, tune_threshold
from graph.graph_level import graph_targets, train_graph_gnn
from graph.panel import build_panel

SEEDS = (1, 2)  # seed 0 is the main run in graph_level_metrics.csv


def main():
    node_df, _, graph, _ = build_cowin_graph()
    panel = build_panel(node_df, graph["adj"])
    names = split_names(panel["times"])
    targets = graph_targets(panel)
    tnames = list(targets)
    rows = []
    for seed in SEEDS:
        pred, _ = train_graph_gnn(panel, targets, tnames, seed=seed)
        for j, name in enumerate(tnames):
            y, s = targets[name], pred[:, j].astype(float)
            ok = np.isfinite(y) & np.isfinite(s)
            va, te = ok & (names == "val"), ok & (names == "test")
            thr, _ = tune_threshold(y[va], s[va])
            m = rare_event_metrics(y[te].astype(int), (s[te] >= thr).astype(int))
            rows.append({"seed": seed, "target": name, "CSI": m["CSI"], "POD": m["POD"], "FAR": m["FAR"],
                         "PR_AUC": pr_auc(y[te], s[te])})
            print(rows[-1], flush=True)
    frame = pd.DataFrame(rows)
    save_table(frame, "graph_gnn_seeds.csv")
    summary = frame.groupby("target")[["CSI", "PR_AUC"]].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(c) for c in summary.columns]
    save_table(summary.reset_index(), "graph_gnn_seeds_summary.csv")


if __name__ == "__main__":
    main()
