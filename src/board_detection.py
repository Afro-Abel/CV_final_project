"""Locate the playing area, excluding any decorative frame."""

import cv2
import numpy as np

from .perspective import rectify_board

# Require at least 16 net agreements among 49 internal intersections.
# This tolerates partial occlusion while rejecting plain quadrilaterals.
MIN_CHECKER_SCORE = 16


def _ordered(points):
    points = cv2.convexHull(np.float32(points)).reshape(-1, 2)
    if len(points) != 4:
        return None
    return np.roll(points, -points.sum(axis=1).argmin(), axis=0)


def _candidates(gray):
    # Fit all 49 inner intersections and extrapolate one square on each side.
    found, points = cv2.findChessboardCornersSB(
        gray, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE
    )
    if found:
        grid = np.indices((7, 7))[::-1].reshape(2, -1).T.astype(np.float32) + 1
        transform, mask = cv2.findHomography(grid, points, cv2.RANSAC, 3)
        if transform is not None and mask.sum() >= 40:
            outer = np.float32([[[0, 0], [8, 0], [8, 8], [0, 8]]])
            yield _ordered(cv2.perspectiveTransform(outer, transform)[0])

    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < gray.size * 0.05:
            break
        polygon = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(polygon) == 4:
            yield _ordered(polygon)
    yield from _line_grids(edges)


def _grid_axis(lines, axis, shape):
    """Match nine projectively spaced grid lines along one image centerline."""
    center = np.array(shape[::-1]) / 2
    positions, selected = [], []
    for line in lines:
        if abs(line[axis]) < 0.8:
            continue
        offset = -(line[:2] @ center + line[2]) / line[axis]
        if abs(offset) > center[axis] or any(
            abs(offset - p) < min(shape) * 0.03 for p in positions
        ):
            continue
        positions.append(offset)
        selected.append(line)
        if len(selected) == 14:
            break
    if len(selected) < 7:
        return []

    # Hypothesize first, middle and last visible lines. Perspective changes
    # the spacing smoothly, following a fractional linear function.
    p = np.array(positions)
    a, b, c = np.meshgrid(p, p, p)
    valid = (
        (c - a > min(shape) * 0.35)
        & (b - a > 0.33 * (c - a))
        & (c - b > 0.33 * (c - a))
    )
    a, b, c = (v[valid, None] for v in (a, b, c))
    t = np.linspace(0, 1, 9)
    predicted = a + (c - a) * t / (t + (1 - t) * (c - b) / (b - a))
    distances = abs(predicted[:, :, None] - p)
    nearest = distances.argmin(axis=2)
    errors = distances.min(axis=2) / ((c - a) / 8)
    # Earlier Hough peaks have more edge support.
    scores = (np.maximum(0, 1 - errors * 5) / (1 + 0.025 * nearest)).sum(axis=1)
    matches = []
    for i in scores.argsort()[::-1][:4]:
        keep = errors[i] < 0.2
        if keep.sum() >= 7:
            matches.append((np.flatnonzero(keep), np.array(selected)[nearest[i, keep]]))
    return matches


def _line_grids(edges):
    peaks = cv2.HoughLines(edges, 1, np.pi / 720, max(30, min(edges.shape) // 11))
    if peaks is None:
        return
    rho, theta = peaks[:500, 0].T
    lines = np.column_stack((np.cos(theta), np.sin(theta), -rho))
    rows = _grid_axis(lines, 1, edges.shape)
    for x, vertical in _grid_axis(lines, 0, edges.shape):
        for y, horizontal in rows:
            intersections = np.cross(horizontal[:, None], vertical)
            grid = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
            pixels = (intersections[:, :, :2] / intersections[:, :, 2:]).reshape(-1, 2)
            matrix, mask = cv2.findHomography(grid, pixels, cv2.RANSAC, 5)
            if matrix is not None and mask.mean() >= 0.55:
                outer = np.float32([[[0, 0], [8, 0], [8, 8], [0, 8]]])
                yield _ordered(cv2.perspectiveTransform(outer, matrix)[0])


def _checker_score(board):
    # Across a true intersection both diagonals have opposite contrast.
    cells = board.astype(np.float32).reshape(8, 32, 8, 32)

    def sample(y, x):
        return cells[:, y : y + 6, :, x : x + 6].mean(axis=(1, 3))

    above = sample(23, 23)[:-1, :-1] - sample(23, 3)[:-1, 1:]
    below = sample(3, 3)[1:, 1:] - sample(3, 23)[1:, :-1]
    parity = 1 - 2 * (np.indices((7, 7)).sum(axis=0) % 2)
    return abs(np.sum(np.sign(above) * parity * (above * below > 100)))


def _fit_edges(contour, polygon):
    """Refit each long side to suppress corners displaced by protruding pieces."""
    points = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        direction = end - start
        length = np.linalg.norm(direction)
        direction /= length
        delta = points - start
        along = delta @ direction / length
        distance = abs(delta @ np.array([-direction[1], direction[0]]))
        keep = (along > 0.05) & (along < 0.95) & (distance < 0.08 * length)
        if keep.sum() < 10:
            return None
        dx, dy, x, y = cv2.fitLine(points[keep], cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel()
        lines.append([-dy, dx, dy * x - dx * y])
    vertices = np.cross(np.roll(lines, 1, axis=0), lines)
    if (abs(vertices[:, 2]) < 0.15).any():
        return None
    return _ordered(vertices[:, :2] / vertices[:, 2:])


def _frames(gray, rgb):
    """Find quadrilaterals at two scales without assuming upright grid axes."""
    for factor in (1, 0.6):
        size = tuple(round(v * factor) for v in gray.shape[::-1])
        reduced = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        masks = [cv2.Canny(cv2.GaussianBlur(reduced, (5, 5), 0), 30, 90)]
        if rgb is not None:
            saturation = cv2.cvtColor(cv2.resize(rgb, size), cv2.COLOR_RGB2HSV)[:, :, 1]
            masks.extend(cv2.inRange(saturation, 0, limit) for limit in (65, 100))
        for mask in masks:
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                if cv2.contourArea(contour) < reduced.size * 0.08:
                    continue
                hull = cv2.convexHull(contour)
                polygon = cv2.approxPolyDP(
                    hull, cv2.arcLength(hull, True) * 0.025, True
                )
                if len(polygon) == 4 and cv2.contourArea(polygon) < 0.95 * reduced.size:
                    fitted = _fit_edges(
                        contour, polygon.reshape(4, 2).astype(np.float32)
                    )
                    if fitted is not None:
                        yield fitted / factor
                    yield _ordered(polygon / factor)


def _grid_limits(image):
    """Fit seven internal edge peaks and extrapolate to the playing boundary."""
    gradient = np.abs(cv2.Sobel(image, cv2.CV_32F, 1, 0))
    profile = np.minimum(gradient, 250).mean(axis=0)
    profile = np.convolve(profile, [1, 2, 3, 2, 1], mode="same")
    # Search for borders up to about one square wide on the 320px frame.
    left, right = np.meshgrid(np.arange(-5, 43), np.arange(278, 326))
    positions = np.linspace(left, right, 9)[1:-1].round().astype(int)
    best = np.unravel_index(profile[positions].sum(axis=0).argmax(), left.shape)
    return left[best], right[best]


def _framed_board(gray, rgb):
    # A homography maps both families of converging edges to parallel lines.
    target = np.float32([[0, 0], [320, 0], [320, 320], [0, 320]])
    best, result = 0, None
    for frame in _frames(gray, rgb):
        if frame is None:
            continue
        matrix = cv2.getPerspectiveTransform(target, frame)
        flat = cv2.warpPerspective(
            gray, matrix, (320, 320), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        x0, x1 = _grid_limits(flat)
        y0, y1 = _grid_limits(flat.T)
        bounds = np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]])
        corners = cv2.perspectiveTransform(bounds, matrix)[0]
        if (corners < -1).any() or (corners > gray.shape[::-1]).any():
            continue
        board = rectify_board(gray, corners, 256)
        score = _checker_score(board)
        if score > best and score >= MIN_CHECKER_SCORE:
            best, result = score, corners
    return result


def detect_board(image: np.ndarray, *, use_frame: bool = True) -> np.ndarray | None:
    """Return clockwise screen corners in source pixels, or None.

    Supply an 8-bit RGB or grayscale image. Disable the frame search only
    to reproduce the original intersection, contour and Hough baseline.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    scale = min(1, 900 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if use_frame:
        rgb = (
            cv2.resize(image, small.shape[::-1], interpolation=cv2.INTER_AREA)
            if image.ndim == 3
            else None
        )
        frame = _framed_board(small, rgb)
        if frame is not None:
            return (frame + 0.5) / scale - 0.5
    for corners in _candidates(small):
        if (
            corners is None
            or (corners < -1).any()
            or (corners > small.shape[::-1]).any()
        ):
            continue
        if _checker_score(rectify_board(small, corners, 256)) >= MIN_CHECKER_SCORE:
            return (corners + 0.5) / scale - 0.5
    return None
