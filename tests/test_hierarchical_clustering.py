import unittest

import numpy as np
import pandas as pd

from src.hierarchical.run import analyze


class AnalyzeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        groups = [
            rng.normal(loc=(-5, -5), scale=0.25, size=(8, 2)),
            rng.normal(loc=(0, 5), scale=0.25, size=(8, 2)),
            rng.normal(loc=(5, -2), scale=0.25, size=(8, 2)),
        ]
        values = np.vstack(groups)
        self.frame = pd.DataFrame(
            {
                "provinsi": [f"Wilayah {i + 1}" for i in range(len(values))],
                "fitur_a": values[:, 0],
                "fitur_b": values[:, 1],
            }
        )

    def test_selects_separated_clusters_and_returns_assignments(self):
        result = analyze(self.frame, max_clusters=5)

        self.assertEqual(len(result["assignments"]), len(self.frame))
        self.assertEqual(result["metrics"]["selected_n_clusters"], 3)
        self.assertEqual(
            set(result["assignments"]["cluster"]),
            {1, 2, 3},
        )
        self.assertGreater(result["metrics"]["silhouette_score"], 0.8)
        self.assertEqual(result["linkage_matrix"].shape, (len(self.frame) - 1, 4))

    def test_rejects_missing_feature_values(self):
        frame = self.frame.copy()
        frame.loc[0, "fitur_a"] = np.nan

        with self.assertRaisesRegex(ValueError, "nilai kosong"):
            analyze(frame)

    def test_rejects_label_as_a_clustering_feature(self):
        with self.assertRaisesRegex(ValueError, "label tidak boleh"):
            analyze(
                self.frame,
                feature_columns=["provinsi", "fitur_a"],
            )

    def test_rejects_invalid_cluster_count(self):
        with self.assertRaisesRegex(ValueError, "antara 2"):
            analyze(self.frame, n_clusters=len(self.frame))


if __name__ == "__main__":
    unittest.main()
