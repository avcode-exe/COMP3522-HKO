"""Regenerate the graph, diagnostics, node-level models, the graph-level layer, CV, and the report.

Node level  = one prediction per station per hour (baselines.py, gnn.py, hybrid_cv.run_hybrid).
Graph level = one prediction per hour for all of Hong Kong (graph_level.py).
"""

import pandas as pd

from graph.baselines import run_baselines
from graph.build_graph import build_cedd_graph, build_cowin_graph
from graph.common import SCORES, ensure_cache, save_table
from graph.gnn import run_gnn
from graph.graph_level import run_graph_level
from graph.hybrid_cv import run_cv, run_hybrid
from graph.panel import build_panel
from graph.report import write_report
from graph.spatial_stats import run_spatial
from graph.task1_spatial import run_task1


def main():
    ensure_cache()
    score_path = SCORES / "scores.csv"
    if score_path.exists():
        score_path.unlink()
    node_df, _, graph, summary = build_cowin_graph()
    cedd_nodes, _, cedd_graph = build_cedd_graph()
    panel = build_panel(node_df, graph["adj"])
    summary["label_agreement_amber"] = panel["label_agreement_amber"]
    summary["n_label_hours_compared"] = panel["n_label_hours_compared"]
    save_table(pd.DataFrame([summary]), "graph_summary.csv")
    run_spatial(panel, graph, node_df, cedd_nodes, cedd_graph)
    run_baselines(panel)
    _, emb = run_gnn(panel)
    run_hybrid(panel, emb)
    del emb
    run_graph_level(panel, node_df)
    run_cv(panel, node_df)
    run_task1()
    write_report()
    print("graph stage complete")


if __name__ == "__main__":
    main()
