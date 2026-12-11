"""Evaluate predicted square labels against labeled board positions."""

from collections import Counter

from src.reconstruction import CLASS_SYMBOLS, reconstruct_board


def evaluate_boards(boards):
    """Evaluate a nonempty list of {id, truth, predictions} board records.

    Both label lists use class IDs in a8-to-h1 order. Only boards supplied to
    this function are evaluated; board detection success is a separate metric.
    """
    if not isinstance(boards, list) or not boards:
        raise ValueError("Expected a nonempty list of board records")
    correct_squares = correct_boards = 0
    confusion = Counter()
    support = Counter()
    seen_ids = set()
    for record in boards:
        if not isinstance(record, dict):
            raise ValueError("Each board record must be an object")
        name = record.get("id")
        if not isinstance(name, str) or not name.strip() or name in seen_ids:
            raise ValueError("Each board must have a unique, nonempty string id")
        seen_ids.add(name)
        truth, predictions = record.get("truth"), record.get("predictions")
        if not isinstance(truth, list) or not isinstance(predictions, list):
            raise ValueError(f"Board {name}: truth and predictions must be lists")
        try:
            reconstruct_board(truth)
            reconstruct_board(predictions)
        except ValueError as error:
            raise ValueError(f"Board {name}: {error}") from error
        matches = 0
        for actual, predicted in zip(truth, predictions):
            support[actual] += 1
            if actual == predicted:
                matches += 1
            else:
                confusion[(actual, predicted)] += 1
        correct_squares += matches
        correct_boards += matches == 64
    total_squares = len(boards) * 64
    return {
        "boards": len(boards), "correct_boards": correct_boards,
        "board_accuracy": correct_boards / len(boards),
        "squares": total_squares, "correct_squares": correct_squares,
        "square_accuracy": correct_squares / total_squares,
        "support": dict(support), "confusion": dict(confusion),
    }


def format_report(result):
    lines = [
        f"Square accuracy: {result['square_accuracy']:.2%} ({result['correct_squares']}/{result['squares']})",
        f"Full-board accuracy: {result['board_accuracy']:.2%} ({result['correct_boards']}/{result['boards']})",
        "Errors by true class (true -> predicted: count):",
    ]
    if not result["confusion"]:
        lines.append("  None")
    else:
        for (actual, predicted), count in sorted(result["confusion"].items()):
            lines.append(f"  {CLASS_SYMBOLS[actual]} ({actual}) -> {CLASS_SYMBOLS[predicted]} ({predicted}): {count} / {result['support'][actual]} true squares")
    lines.append("Detection failures are not included; report detection success separately.")
    return "\n".join(lines)
