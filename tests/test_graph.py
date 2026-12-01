"""Offline tests for the station graph, labels, leakage rule, and metrics."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from graph.build_graph import edges_from_distance
from graph.common import rare_event_metrics, split_names
from graph.panel import feature_cube, graph_feature_names, threshold_flags
from graph.spatial_stats import morans_i


class GraphTests(unittest.TestCase):
    def test_edges_are_undirected_positive_and_loopless(self):
        dist = np.array([
            [0, 1, 20, 30],
            [1, 0, 20, 30],
            [20, 20, 0, 1],
            [30, 30, 1, 0],
        ], dtype=float)
        graph = edges_from_distance(dist, k=1, max_dist=8)
        adj = graph["adj"]
        self.assertTrue(np.allclose(adj, adj.T))
        self.assertTrue(np.all(np.diag(adj) == 0))
        self.assertGreater(adj[0, 1], 0)
        self.assertEqual(adj[0, 2], 0)
        self.assertTrue(np.all((adj[adj > 0] > 0) & (adj[adj > 0] <= 1)))
        self.assertAlmostEqual(adj[0, 1], np.exp(-0.5), places=6)
        self.assertEqual(graph["n_components"], 2)

    def test_distance_rule_adds_non_mutual_neighbors(self):
        dist = np.array([
            [0, 3, 10, 30],
            [3, 0, 7, 20],
            [10, 7, 0, 20],
            [30, 20, 20, 0],
        ], dtype=float)
        graph = edges_from_distance(dist, k=1, max_dist=8)
        self.assertGreater(graph["adj"][1, 2], 0)
        self.assertEqual(graph["adj"][0, 2], 0)

    def test_threshold_flags_keep_failed_qc_missing(self):
        rain = np.array([29.9, 30.0, 50.0, 70.0])
        observed = np.array([True, True, False, True])
        amber, red, black = threshold_flags(rain, observed)
        self.assertEqual(amber[0], 0.0)
        self.assertEqual(amber[1], 1.0)
        self.assertTrue(np.isnan(amber[2]))
        self.assertEqual(red[1], 0.0)
        self.assertEqual(red[3], 1.0)
        self.assertEqual(black[3], 1.0)
        self.assertTrue(np.isnan(black[2]))

    def test_future_rain_does_not_change_features(self):
        rain = np.zeros((12, 3), dtype=float)
        rain[:, 0] = np.arange(12, dtype=float)
        observed = np.ones_like(rain, dtype=bool)
        adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
        times = pd.date_range("2024-06-01", periods=12, freq="h")
        x1, _ = feature_cube(rain, observed, adj, times, lead=1)
        scrambled = rain.copy()
        scrambled[5:] = 999.0
        x2, _ = feature_cube(scrambled, observed, adj, times, lead=1)
        np.testing.assert_allclose(x1[4], x2[4], equal_nan=True)
        changed = rain.copy()
        changed[4, 0] = 50.0
        x3, _ = feature_cube(changed, observed, adj, times, lead=1)
        self.assertGreater(abs(x1[4, 0, 0] - x3[4, 0, 0]), 1.0)
        self.assertEqual(x1.shape[-1], len(graph_feature_names(True)))

    def test_split_boundaries(self):
        times = pd.date_range("2023-01-01", "2025-12-31 23:00", freq="h")
        names = split_names(times)
        self.assertTrue(np.all(names[times < "2024-07-01"] == "train"))
        self.assertEqual(pd.Timestamp(times[names == "val"].min()), pd.Timestamp("2024-07-01"))
        self.assertEqual(pd.Timestamp(times[names == "val"].max()), pd.Timestamp("2024-12-31 23:00"))
        self.assertEqual(pd.Timestamp(times[names == "test"].min()), pd.Timestamp("2025-01-01"))
        self.assertEqual(set(names), {"train", "val", "test"})

    def test_moran_error_matches_observations_when_forecast_is_constant(self):
        obs = np.array([
            [20.0, 22.0, 21.0, 28.0],
            [19.0, 21.5, 20.0, 27.0],
        ])
        weights = np.array([
            [0, 1, 0.2, 0],
            [1, 0, 0.5, 0],
            [0.2, 0.5, 0, 0.3],
            [0, 0, 0.3, 0],
        ], dtype=float)
        for forecast in (25.0, 0.0, 31.2):
            err = forecast - obs
            for row_obs, row_err in zip(obs, err):
                self.assertAlmostEqual(morans_i(row_err, weights), morans_i(row_obs, weights), places=8)

    def test_confusion_matrix_by_hand(self):
        metrics = rare_event_metrics([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(metrics["hits"], 1)
        self.assertEqual(metrics["misses"], 1)
        self.assertEqual(metrics["false_alarms"], 1)
        self.assertEqual(metrics["correct_rejections"], 1)
        self.assertAlmostEqual(metrics["POD"], 0.5)
        self.assertAlmostEqual(metrics["FAR"], 0.5)
        self.assertAlmostEqual(metrics["CSI"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["ETS"], 0.0)
        self.assertAlmostEqual(metrics["frequency_bias"], 1.0)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["base_rate"], 0.5)


    def test_graph_level_readouts_ignore_unobserved_nodes(self):
        from graph.graph_level import readouts

        prob = np.array([[0.5, 0.5, 0.9], [0.1, 0.2, 0.3]])
        obs = np.array([[True, True, False], [False, False, False]])
        out = readouts(prob, obs)
        self.assertAlmostEqual(out["max"][0], 0.5)
        self.assertAlmostEqual(out["mean"][0], 0.5)
        self.assertAlmostEqual(out["noisy_or"][0], 0.75, places=5)
        self.assertTrue(np.isnan(out["max"][1]))

    def test_wet_cluster_uses_graph_edges(self):
        from graph.graph_level import _wet_structure

        adj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
        own = np.array([[10.0, 10.0, 10.0], [10.0, 0.0, np.nan]])
        cluster, share, _ = _wet_structure(own, adj, np.array([22.3, 22.31, 22.4]), np.array([114.1, 114.1, 114.2]))
        self.assertEqual(cluster[0], 2)
        self.assertEqual(cluster[1], 1)
        self.assertAlmostEqual(share[0], 1.0)

    def test_day_block_bootstrap_brackets_point_csi(self):
        from graph.graph_level import bootstrap_csi

        rng = np.random.default_rng(1)
        y = (rng.random(2400) < 0.05).astype(int)
        pred = np.where(rng.random(2400) < 0.7, y, 1 - y) * (rng.random(2400) < 0.5)
        days = np.repeat(np.arange(100), 24)
        point = rare_event_metrics(y, pred)["CSI"]
        out = bootstrap_csi(y, pred, days, n_boot=300)
        self.assertLessEqual(out["CSI_lo"], point)
        self.assertGreaterEqual(out["CSI_hi"], point)


if __name__ == "__main__":
    unittest.main()
