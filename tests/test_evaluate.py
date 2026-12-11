import unittest

from src.evaluate import evaluate_boards, format_report


class EvaluationTests(unittest.TestCase):
    def test_metrics_and_confusions(self):
        first = [0] * 64
        second = [0] * 64
        second[0], second[1] = 1, 1
        predicted = second.copy()
        predicted[0], predicted[1] = 2, 0
        result = evaluate_boards([
            {"id": "perfect", "truth": first, "predictions": first.copy()},
            {"id": "mistakes", "truth": second, "predictions": predicted},
        ])
        self.assertEqual(result["correct_squares"], 126)
        self.assertEqual(result["square_accuracy"], 126 / 128)
        self.assertEqual(result["board_accuracy"], 0.5)
        self.assertEqual(result["confusion"], {(1, 2): 1, (1, 0): 1})
        self.assertEqual(result["support"][1], 2)
        self.assertIn("P (1) -> N (2): 1 / 2", format_report(result))

    def test_invalid_data(self):
        valid = {"id": "one", "truth": [0] * 64, "predictions": [0] * 64}
        for data in ([], {}, [valid, valid], [{**valid, "truth": [0]}], [{**valid, "predictions": [True] * 64}]):
            with self.subTest(data=data), self.assertRaises(ValueError):
                evaluate_boards(data)


if __name__ == "__main__":
    unittest.main()
