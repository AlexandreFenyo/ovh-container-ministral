#!/usr/bin/env python3
import argparse
import html
import math
import pathlib
import re
from dataclasses import dataclass
from statistics import median


@dataclass
class SeriesPoint:
    label: str
    x: float
    y: float


def _escape(value) -> str:
    return html.escape(str(value), quote=True)


def _model_sort_key(label: str):
    if label == "base":
        return (-1, 0, label)
    if label.startswith("checkpoint-"):
        try:
            return (0, int(label.split("-", 1)[1]), label)
        except ValueError:
            return (0, math.inf, label)
    if label == "final":
        return (1, math.inf, label)
    return (2, math.inf, label)


def _stage_color(label: str, palette: dict[str, str]) -> str:
    if label in palette:
        return palette[label]
    if label == "base":
        return "#64748b"
    if label == "final":
        return "#16a34a"
    return "#2563eb"


def _parse_first_report(path: pathlib.Path) -> dict[str, tuple[float, float]]:
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'<td><span class="tag" style="background:[^"]+">(?P<label>[^<]+)</span></td>\s*'
        r'<td>(?P<no>[0-9.]+)%</td>\s*'
        r'<td>(?P<th>[0-9.]+)%</td>',
        re.S,
    )
    data = {}
    for match in pattern.finditer(text):
        data[match.group("label")] = (float(match.group("no")), float(match.group("th")))
    if not data:
        raise RuntimeError(f"Could not parse comparison report: {path}")
    return data


def _parse_experiment_negative(path: pathlib.Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8")
    section_match = re.search(r"<h2>Tableau croisé</h2>(.*?)<h2>Checkpoints négatifs supplémentaires", text, re.S)
    if not section_match:
        raise RuntimeError(f"Could not locate negative section in: {path}")
    section = section_match.group(1)
    pattern = re.compile(
        r'<td><span class="tag" style="background:[^"]+">(?P<label>[^<]+)</span></td>\s*'
        r'<td>[0-9.]+</td>\s*'
        r'<td>(?P<neg>[0-9.]+)%</td>',
        re.S,
    )
    data = {}
    for match in pattern.finditer(section):
        data[match.group("label")] = float(match.group("neg"))
    if not data:
        raise RuntimeError(f"Could not parse negative curve from: {path}")
    return data


def _infer_step(labels: list[str]) -> float:
    numeric = []
    for label in labels:
        if label.startswith("checkpoint-"):
            try:
                numeric.append(int(label.split("-", 1)[1]))
            except ValueError:
                pass
    if len(numeric) < 2:
        return 1.0
    diffs = [b - a for a, b in zip(sorted(numeric), sorted(numeric)[1:]) if b > a]
    return float(median(diffs)) if diffs else 1.0


def _x_from_label(label: str, step: float, final_x: float) -> float:
    if label == "base":
        return 0.0
    if label.startswith("checkpoint-"):
        try:
            return float(label.split("-", 1)[1])
        except ValueError:
            return math.nan
    if label == "final":
        return final_x
    return math.nan


def _build_points(series: dict[str, float]) -> list[SeriesPoint]:
    labels = sorted(series.keys(), key=_model_sort_key)
    step = _infer_step(labels)
    numeric = [float(label.split("-", 1)[1]) for label in labels if label.startswith("checkpoint-") and label.split("-", 1)[1].isdigit()]
    max_numeric = max(numeric) if numeric else 0.0
    final_x = max_numeric + step
    points = [
        SeriesPoint(label=label, x=_x_from_label(label, step, final_x), y=series[label])
        for label in labels
    ]
    return points


def _render_svg(series_a, series_b, series_c):
    width = 1600
    height = 620
    pad_left = 96
    pad_right = 34
    pad_top = 32
    pad_bottom = 100
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    all_points = series_a + series_b + series_c
    xs = [p.x for p in all_points if not math.isnan(p.x)]
    ys = [p.y for p in all_points if not math.isnan(p.y)]
    min_x = min(xs) if xs else 0.0
    max_x = max(xs) if xs else 1.0
    min_y = 0.0
    max_y = 100.0 if ys else 100.0

    def x_to_px(x):
        if max_x == min_x:
            return pad_left + inner_w / 2
        return pad_left + ((x - min_x) / (max_x - min_x)) * inner_w

    def y_to_px(y):
        return pad_top + inner_h - ((y - min_y) / (max_y - min_y)) * inner_h

    major_xs = sorted({p.x for p in all_points if not math.isnan(p.x)})

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Courbes de validation négative par checkpoint">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        '<text x="18" y="28" font-size="24" font-weight="700" fill="#111827">Courbes par checkpoint</text>',
        '<text x="18" y="50" font-size="13" fill="#6b7280">Ordre numérique des checkpoints: base=0, puis les numéros de checkpoint, et final en dernier.</text>',
    ]

    for tick in major_xs:
        x = x_to_px(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{pad_top}" x2="{x:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        label = "base" if tick == 0 else f"{int(tick)}"
        parts.append(
            f'<text x="{x:.2f}" y="{height - 32}" text-anchor="middle" font-size="10" fill="#374151" transform="rotate(-30 {x:.2f},{height - 32})">{label}</text>'
        )

    for tick in [0, 25, 50, 75, 100]:
        y = y_to_px(tick)
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.2f}" x2="{pad_left + inner_w}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 12}" y="{y + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{tick:.0f}%</text>'
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 12}" text-anchor="middle" font-size="13" fill="#374151">Checkpoint (numéro)</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">Exactitude négative (%)</text>'
    )

    def draw_series(points, color):
        line = " ".join(f"{x_to_px(p.x):.2f},{y_to_px(p.y):.2f}" for p in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3.5" points="{line}"/>')
        for p in points:
            x = x_to_px(p.x)
            y = y_to_px(p.y)
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.4" fill="{color}" stroke="white" stroke-width="2"/>'
            )

    draw_series(series_a, "#2563eb")
    draw_series(series_b, "#ef4444")
    draw_series(series_c, "#f59e0b")

    legend_items = [
        ("Sans thinking", "#2563eb", 18),
        ("Avec thinking", "#ef4444", 165),
        ("Exp. négatif", "#f59e0b", 308),
    ]
    parts.append('<rect x="1220" y="20" width="320" height="86" rx="14" fill="rgba(255,255,255,0.92)" stroke="#e5e7eb"/>')
    for label, color, x in legend_items:
        parts.append(f'<circle cx="{x}" cy="50" r="6" fill="{color}"/>')
        parts.append(f'<text x="{x + 14}" y="54" font-size="13" fill="#111827">{_escape(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _build_html(report_a: pathlib.Path, report_b: pathlib.Path, output_name: str):
    no_thinking = _parse_first_report(report_a)
    experiment_negative = _parse_experiment_negative(report_b)

    series_a = _build_points({label: values[0] for label, values in no_thinking.items()})
    series_b = _build_points({label: values[1] for label, values in no_thinking.items()})
    series_c = _build_points(experiment_negative)

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Courbes négatives superposées</title>
  <style>
    :root {{
      --bg: #08101d;
      --panel: rgba(15, 23, 42, 0.86);
      --panel-2: rgba(15, 23, 42, 0.96);
      --text: #e5e7eb;
      --muted: #94a3b8;
      --border: #26324f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(37, 99, 235, 0.26), transparent 34%),
        radial-gradient(circle at top right, rgba(239, 68, 68, 0.18), transparent 30%),
        linear-gradient(180deg, #050913 0, var(--bg) 56%, #050913 100%);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .wrap {{
      max-width: 1680px;
      margin: 0 auto;
      padding: 32px 20px 44px;
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: 34px;
      letter-spacing: -0.03em;
    }}
    .subtitle {{
      color: var(--muted);
      max-width: 1300px;
      line-height: 1.55;
      margin-bottom: 18px;
    }}
    .section {{
      margin-top: 18px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 18px;
    }}
    .section p {{
      margin: 0 0 16px;
      color: var(--muted);
      line-height: 1.5;
    }}
    .svg-wrap {{
      overflow: auto;
      border-radius: 18px;
      border: 1px solid var(--border);
      background: rgba(255, 255, 255, 0.96);
    }}
    .footer {{
      color: var(--muted);
      font-size: 13px;
      margin-top: 14px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Courbes négatives superposées</h1>
    <div class="subtitle">
      Bleu: la courbe de <strong>results-gpt-no-thinking-negative.log</strong>. Rouge: la courbe de <strong>results-gpt-thinking-negative.log</strong>.
      Orange: la courbe <strong>Exactitude négative</strong> extraite de <strong>{_escape(report_b.name)}</strong>.
      Les abscisses suivent le numéro du checkpoint, avec <strong>base=0</strong> et <strong>final</strong> placé après le dernier checkpoint numérique.
    </div>
    <div class="section">
      <div class="svg-wrap">
        {_render_svg(series_a, series_b, series_c)}
      </div>
      <div class="footer">Rapport généré à partir de {_escape(report_a.name)} et {_escape(report_b.name)}.</div>
    </div>
  </div>
</body>
</html>
"""
    return html_doc


def main():
    parser = argparse.ArgumentParser(
        description="Generate a report overlaying negative curves from two HTML reports."
    )
    parser.add_argument(
        "--comparison-report",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-negative-comparison.html"),
    )
    parser.add_argument(
        "--experiment-report",
        type=pathlib.Path,
        default=pathlib.Path("experiments/ministral-8b-instruct-lora-3/results4-results5-report.html"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-negative-overlay-report.html"),
    )
    args = parser.parse_args()

    if not args.comparison_report.exists():
        raise SystemExit(f"Missing report: {args.comparison_report}")
    if not args.experiment_report.exists():
        raise SystemExit(f"Missing report: {args.experiment_report}")

    html_doc = _build_html(args.comparison_report, args.experiment_report, args.output.name)
    args.output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
