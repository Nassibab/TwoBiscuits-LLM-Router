#!/usr/bin/env python3
"""Render the provisional quality-gated frontier CSV.

The shaded region is an explicit scenario envelope, not a confidence interval
and not an estimate of routed quality.

Usage:
  python3 scripts/plot_frontier.py results/frontier.csv results/frontier.png
"""

import csv
import sys
from pathlib import Path


def load_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def as_float(row, key):
    value = row.get(key, "")
    return float(value) if value else None


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/frontier.csv")
    output = Path(sys.argv[2]) if len(sys.argv) > 2 else source.with_suffix(".png")
    rows = load_rows(source)
    sweep = [row for row in rows if row["point_type"] == "adoption_sweep"]
    references = [row for row in rows if row["point_type"] == "reference"]
    if not sweep:
        raise ValueError("frontier CSV contains no adoption_sweep rows")

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError("Pillow is required to render frontier.png") from error

    width, height = 1400, 850
    left, right, top, bottom = 125, 70, 130, 135
    plot_w = width - left - right
    plot_h = height - top - bottom
    image = Image.new("RGB", (width, height), "#fbfbfd")
    draw = ImageDraw.Draw(image)

    def font(size, bold=False):
        name = (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
            if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"
        )
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            return ImageFont.load_default()

    title_font = font(34, True)
    subtitle_font = font(20)
    label_font = font(18)
    tick_font = font(15)
    legend_font = font(16)

    costs = [as_float(row, "estimated_input_cost_usd") for row in rows]
    qualities = []
    for row in rows:
        for key in ("quality_optimistic_scenario", "quality_pessimistic_scenario"):
            value = as_float(row, key)
            if value is not None:
                qualities.append(value)
    x_min, x_max = min(costs), max(costs)
    x_pad = max(1.0, (x_max - x_min) * 0.08)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min = max(0.0, min(qualities) - 0.04)
    y_max = min(1.0, max(qualities) + 0.04)
    if y_max - y_min < 0.1:
        midpoint = (y_min + y_max) / 2
        y_min, y_max = max(0, midpoint - 0.05), min(1, midpoint + 0.05)

    def xy(cost, quality):
        x = left + (cost - x_min) / (x_max - x_min) * plot_w
        y = top + (y_max - quality) / (y_max - y_min) * plot_h
        return x, y

    draw.text((left, 34), "Quality-gated cost–quality scenario envelope", fill="#171723", font=title_font)
    draw.text((left, 82), "Routed quality is not identified from these observational logs", fill="#55556a", font=subtitle_font)

    grid = "#dedee8"
    for index in range(6):
        value = x_min + index * (x_max - x_min) / 5
        x, _ = xy(value, y_min)
        draw.line((x, top, x, top + plot_h), fill=grid, width=1)
        text_value = f"${value:.0f}"
        box = draw.textbbox((0, 0), text_value, font=tick_font)
        draw.text((x - (box[2] - box[0]) / 2, top + plot_h + 16), text_value, fill="#55556a", font=tick_font)
    for index in range(6):
        value = y_min + index * (y_max - y_min) / 5
        _, y = xy(x_min, value)
        draw.line((left, y, left + plot_w, y), fill=grid, width=1)
        text_value = f"{value:.2f}"
        box = draw.textbbox((0, 0), text_value, font=tick_font)
        draw.text((left - 18 - (box[2] - box[0]), y - 9), text_value, fill="#55556a", font=tick_font)

    optimistic = [xy(as_float(row, "estimated_input_cost_usd"), as_float(row, "quality_optimistic_scenario")) for row in sweep]
    pessimistic = [xy(as_float(row, "estimated_input_cost_usd"), as_float(row, "quality_pessimistic_scenario")) for row in sweep]
    draw.polygon(optimistic + list(reversed(pessimistic)), fill="#ddd7ff")
    draw.line(optimistic, fill="#5638d8", width=4)
    draw.line(pessimistic, fill="#9b8ae7", width=4)
    for x, y in optimistic + pessimistic:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#5638d8")

    colors = {"logged": "#111827", "starter_baseline_v2": "#d14b34"}
    labels = {"logged": "Logged policy", "starter_baseline_v2": "Starter baseline (quality unknown)"}
    for row in references:
        cost = as_float(row, "estimated_input_cost_usd")
        quality = as_float(row, "quality_estimate")
        optimistic_quality = as_float(row, "quality_optimistic_scenario")
        pessimistic_quality = as_float(row, "quality_pessimistic_scenario")
        if quality is None:
            quality = optimistic_quality
        x, y = xy(cost, quality)
        color = colors.get(row["policy"], "#2f855a")
        if row.get("quality_estimate", "") == "" and pessimistic_quality is not None:
            _, lower_y = xy(cost, pessimistic_quality)
            draw.line((x, y, x, lower_y), fill=color, width=4)
            draw.line((x - 8, lower_y, x + 8, lower_y), fill=color, width=3)
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline="white", width=2)
        draw.text((x + 13, y - 10), labels.get(row["policy"], row["policy"]), fill=color, font=legend_font)

    draw.line((left, top, left, top + plot_h), fill="#55556a", width=2)
    draw.line((left, top + plot_h, left + plot_w, top + plot_h), fill="#55556a", width=2)
    x_label = "Estimated cache-aware input cost (USD)"
    box = draw.textbbox((0, 0), x_label, font=label_font)
    draw.text((left + (plot_w - (box[2] - box[0])) / 2, height - 72), x_label, fill="#333344", font=label_font)
    draw.text((18, top + plot_h / 2 - 10), "Quality", fill="#333344", font=label_font)

    draw.rectangle((left + 20, top + 22, left + 48, top + 40), fill="#ddd7ff")
    draw.text((left + 60, top + 20), "Optimistic–pessimistic scenario envelope", fill="#444455", font=legend_font)
    footer = "Scenario envelope only — not a confidence interval or a routed-quality estimate."
    draw.text((left, height - 36), footer, fill="#7a3342", font=legend_font)

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
