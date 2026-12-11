"""Convert square classifier predictions into a chess position."""

# The class order is shared with the dataset and classifier described in README.
CLASS_SYMBOLS = (".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")
VALID_SYMBOLS = frozenset(CLASS_SYMBOLS)


def reconstruct_board(predictions):
    """Return an 8x8 board from 64 class IDs ordered a8 through h1.

    A class ID is an integer from 0 to 12. Empty squares are represented by
    '.', white pieces by uppercase letters, and black pieces by lowercase.
    """
    predictions = list(predictions)
    if len(predictions) != 64:
        raise ValueError("Expected exactly 64 square predictions in a8-to-h1 order")
    if any(type(value) is not int or not 0 <= value < len(CLASS_SYMBOLS) for value in predictions):
        raise ValueError("Each prediction must be an integer class ID from 0 to 12")
    symbols = [CLASS_SYMBOLS[value] for value in predictions]
    return [symbols[index:index + 8] for index in range(0, 64, 8)]


def board_to_fen(board):
    """Return the FEN piece-placement field for an a8-to-h1 board.

    A photograph alone does not establish the remaining five FEN fields.
    """
    if len(board) != 8 or any(len(row) != 8 for row in board):
        raise ValueError("Board must contain exactly eight rows of eight squares")
    ranks = []
    for row in board:
        rank = ""
        empty = 0
        for symbol in row:
            if not isinstance(symbol, str) or symbol not in VALID_SYMBOLS:
                raise ValueError(f"Invalid board symbol: {symbol!r}")
            if symbol == ".":
                empty += 1
            else:
                if empty:
                    rank += str(empty)
                    empty = 0
                rank += symbol
        if empty:
            rank += str(empty)
        ranks.append(rank)
    return "/".join(ranks)
