"""Perspective correction for RGB or grayscale boards."""

import cv2
import numpy as np


def rectify_board(image, corners, size=800, rotation=0):
    """Corners run clockwise from screen top left. Rotate clockwise in degrees."""
    if size < 8 or size % 8 or rotation not in (0, 90, 180, 270):
        raise ValueError("Use a positive multiple of 8 and a quarter-turn rotation")
    points = np.asarray(corners, np.float32)
    if (
        points.shape != (4, 2)
        or not np.isfinite(points).all()
        or not cv2.isContourConvex(points)
        or cv2.contourArea(points, oriented=True) <= 1
    ):
        raise ValueError("Expected four clockwise corners of a convex board")
    target = np.float32([[0, 0], [size, 0], [size, size], [0, size]]) - 0.5
    matrix = cv2.getPerspectiveTransform(
        points, np.roll(target, -rotation // 90, axis=0)
    )
    return cv2.warpPerspective(image, matrix, (size, size))
