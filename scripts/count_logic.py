"""
count_logic.py — Reusable counting utilities for CountX.
Aggregates YOLO detection results into per-class product counts.
"""


def count_per_class(results, class_names):
    """
    Count detected objects per class from YOLO results.

    Args:
        results: ultralytics Results object (single image).
        class_names: list of class name strings.

    Returns:
        dict: {class_name: count}
    """
    counts = {name: 0 for name in class_names}
    if results.boxes is not None:
        for cls_id in results.boxes.cls.int().tolist():
            if 0 <= cls_id < len(class_names):
                counts[class_names[cls_id]] += 1
    return counts


def format_count_table(counts, title="Product Count"):
    """
    Format counts dict into a readable table string.

    Args:
        counts: dict {class_name: count}
        title: header for the table.

    Returns:
        str: formatted table.
    """
    lines = []
    lines.append(f"\n{'=' * 55}")
    lines.append(f"  {title}")
    lines.append(f"{'=' * 55}")
    lines.append(f"  {'Product':<40} {'Count':>6}")
    lines.append(f"  {'-' * 40} {'-' * 6}")

    total = 0
    for name, count in sorted(counts.items()):
        if count > 0:
            lines.append(f"  {name:<40} {count:>6}")
            total += count

    lines.append(f"  {'-' * 40} {'-' * 6}")
    lines.append(f"  {'TOTAL':<40} {total:>6}")
    lines.append(f"{'=' * 55}\n")
    return "\n".join(lines)


def get_summary(counts):
    """
    Return a compact summary dict with only detected classes.

    Args:
        counts: dict {class_name: count}

    Returns:
        dict: {class_name: count} for count > 0, plus 'total' key.
    """
    detected = {k: v for k, v in counts.items() if v > 0}
    detected["total"] = sum(detected.values())
    return detected
