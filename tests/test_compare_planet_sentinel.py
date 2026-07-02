import unittest

import numpy as np

from compare_planet_sentinel import calculate_metrics


class ComparisonMetricsTest(unittest.TestCase):
    def test_confusion_metrics(self):
        planet = np.array([[1, 1], [0, 0]], dtype=bool)
        sentinel = np.array([[1, 0], [1, 0]], dtype=bool)
        valid = np.ones((2, 2), dtype=bool)

        result = calculate_metrics(planet, sentinel, valid)

        self.assertEqual(
            result["confusion_matrix"],
            {
                "true_positive": 1,
                "true_negative": 1,
                "false_positive": 1,
                "false_negative": 1,
            },
        )
        self.assertEqual(result["planet_positive_percent"], 50.0)
        self.assertEqual(result["sentinel_positive_percent"], 50.0)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1_score"], 0.5)
        self.assertEqual(result["intersection_over_union"], 0.3333)

    def test_requires_overlap(self):
        with self.assertRaisesRegex(ValueError, "area valida sobreposta"):
            calculate_metrics(
                np.zeros((1, 1), dtype=bool),
                np.zeros((1, 1), dtype=bool),
                np.zeros((1, 1), dtype=bool),
            )


if __name__ == "__main__":
    unittest.main()
