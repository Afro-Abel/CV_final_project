import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError as error:
    raise unittest.SkipTest("Install requirements-board.txt for integration tests") from error

from main import STARTING_POSITION
from recognize import recognize, comparison_image


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.photo = np.zeros((100, 120, 3), dtype=np.uint8)
        self.corners = np.float32([[10, 10], [109, 10], [109, 89], [10, 89]])

    def test_manual_corners_and_classifier_contract(self):
        def predictor(crops):
            self.assertEqual(len(crops), 64)
            self.assertEqual(crops[0].shape, (100, 100, 3))
            self.assertEqual(crops[0].dtype, np.uint8)
            return STARTING_POSITION, [0.8] * 64
        result, rectified = recognize(self.photo, predictor, 0, self.corners)
        self.assertFalse(result['automatic_detection'])
        self.assertEqual(result['square_order'][0], 'a8')
        self.assertEqual(result['square_order'][-1], 'h1')
        self.assertEqual(result['fen_piece_placement'], 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR')
        self.assertEqual(rectified.shape, (800, 800, 3))
        self.assertEqual(comparison_image(self.photo, result['board']).shape[0], 640)

    def test_detection_failure_and_invalid_output(self):
        with patch('recognize.detect_board', return_value=None):
            with self.assertRaisesRegex(ValueError, 'Retry with --manual'):
                recognize(self.photo, lambda _: (STARTING_POSITION, None), 0)
        with self.assertRaisesRegex(ValueError, 'confidence'):
            recognize(self.photo, lambda _: (STARTING_POSITION, [float('nan')] * 64), 0, self.corners)
        with self.assertRaisesRegex(ValueError, 'inside'):
            recognize(self.photo, lambda _: (STARTING_POSITION, None), 0, self.corners + 200)

    def test_automatic_detection_and_rotation(self):
        with patch('recognize.detect_board', return_value=self.corners):
            result, _ = recognize(self.photo, lambda _: (STARTING_POSITION, None), 90)
        self.assertTrue(result['automatic_detection'])
        self.assertEqual(result['rotation'], 90)
        self.assertIsNone(result['confidences'])


if __name__ == '__main__':
    unittest.main()
