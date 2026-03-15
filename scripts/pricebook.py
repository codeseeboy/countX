"""
pricebook.py — Pricebook loading and product lookup for CountX.
Maps detected class names to structured product information from real store pricebook.
"""

import json
from pathlib import Path
from collections import Counter


# Default pricebook path
DEFAULT_PRICEBOOK = Path(__file__).resolve().parent.parent / "data" / "pricebook_v1.json"


def load_pricebook(path=None):
    """
    Load pricebook JSON.

    Args:
        path: Path to pricebook JSON. Defaults to data/pricebook_v1.json.

    Returns:
        dict: {class_name: product_info_dict}
    """
    pb_path = Path(path) if path else DEFAULT_PRICEBOOK
    if not pb_path.exists():
        raise FileNotFoundError(f"Pricebook not found at {pb_path}")

    with open(pb_path, "r", encoding="utf-8") as f:
        return json.load(f)


def lookup(pricebook, class_name):
    """
    Look up a single product by class name.

    Args:
        pricebook: loaded pricebook dict.
        class_name: detection class name string.

    Returns:
        dict or None: product info if found.
    """
    return pricebook.get(class_name, None)


def build_inventory_table(counts, pricebook):
    """
    Build enriched inventory table from detection counts + pricebook.

    Args:
        counts: dict or Counter {class_name: quantity}
        pricebook: loaded pricebook dict.

    Returns:
        list[dict]: list of inventory rows.
        float: grand total value.
    """
    rows = []
    grand_total = 0.0

    for class_name in sorted(counts.keys()):
        qty = counts[class_name]
        if qty <= 0:
            continue

        info = lookup(pricebook, class_name)
        if info:
            line_total = info["price"] * qty
            grand_total += line_total
            rows.append({
                "product": info["description"],
                "upc": info["upc"],
                "department": info["department"],
                "price_group": info.get("price_group", "—"),
                "qty": qty,
                "price": info["price"],
                "total": round(line_total, 2),
            })
        else:
            rows.append({
                "product": class_name,
                "upc": "—",
                "department": "—",
                "price_group": "—",
                "qty": qty,
                "price": 0.0,
                "total": 0.0,
            })

    return rows, round(grand_total, 2)


def format_inventory_markdown(rows, grand_total):
    """
    Format inventory rows into a markdown table.

    Args:
        rows: list of inventory row dicts.
        grand_total: float total value.

    Returns:
        str: formatted markdown.
    """
    if not rows:
        return "### No products detected."

    lines = []
    lines.append("### 🧾 Shelf Inventory Report\n")
    lines.append("| Product | UPC | Dept | Qty | Price | Total |")
    lines.append("|:--------|:----|:-----|----:|------:|------:|")

    total_units = 0
    for r in rows:
        lines.append(
            f"| {r['product']} | {r['upc']} | {r['department']} | {r['qty']} "
            f"| ${r['price']:.2f} | ${r['total']:.2f} |"
        )
        total_units += r["qty"]

    lines.append(f"| **TOTAL** | | | **{total_units}** | | **${grand_total:.2f}** |")

    # Summary
    unique = len(rows)
    lines.append(f"\n**Units:** {total_units} &nbsp;|&nbsp; "
                 f"**SKUs:** {unique} &nbsp;|&nbsp; "
                 f"**Shelf Value:** ${grand_total:.2f}")

    return "\n".join(lines)
