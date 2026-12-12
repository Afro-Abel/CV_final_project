"""Split a board with a8 in the upper left into rank-major crops."""

SQUARES = tuple(f"{file}{rank}" for rank in range(8, 0, -1) for file in "abcdefgh")


def extract_squares(board_image, padding=0):
    """Optional context in pixels is clipped at board edges."""
    height, width = board_image.shape[:2]
    if height != width or width < 8 or width % 8 or padding < 0:
        raise ValueError(
            "Expected a square board divisible by 8 and nonnegative padding"
        )
    step = width // 8
    return [
        board_image[
            max(0, y - padding) : y + step + padding,
            max(0, x - padding) : x + step + padding,
        ].copy()
        for y in range(0, height, step)
        for x in range(0, width, step)
    ]
