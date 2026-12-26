#!/usr/bin/env python3
import argparse
import html
import math
import pathlib
import re
from dataclasses import dataclass
from statistics import median


@dataclass
class PositiveMetric:
    label: str
    average_score: float
    count: int
    total: int
    perfect: int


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


def _parse_positive_log(path: pathlib.Path) -> dict[str, PositiveMetric]:
    scores: dict[str, float] = {}
    counts: dict[str, int] = {}
    perfects: dict[str, int] = {}
    totals: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\[split=.*\]\[checkpoint=([^\]]+)\] \d+/(\d+) -> ([0-9.]+)$", line)
        if not match:
            continue
        label = match.group(1)
        total = int(match.group(2))
        score = float(match.group(3))
        scores[label] = scores.get(label, 0.0) + score
        counts[label] = counts.get(label, 0) + 1
        totals[label] = total
        if abs(score - 1.0) < 1e-9:
            perfects[label] = perfects.get(label, 0) + 1

    metrics: dict[str, PositiveMetric] = {}
    for label in scores:
        metrics[label] = PositiveMetric(
            label=label,
            average_score=scores[label] / counts[label],
            count=counts[label],
            total=totals[label],
            perfect=perfects.get(label, 0),
        )
    return metrics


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


def _x_from_label(label: str, final_x: float) -> float:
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


def _ordered_metrics(metrics: dict[str, PositiveMetric]) -> list[PositiveMetric]:
    return [metrics[label] for label in sorted(metrics.keys(), key=_model_sort_key)]


def _x_domain(series_metrics: list[list[PositiveMetric]]) -> tuple[float, list[float]]:
    numeric: set[float] = set()
    for metrics in series_metrics:
        for metric in metrics:
            if metric.label.startswith("checkpoint-"):
                try:
                    numeric.add(float(metric.label.split("-", 1)[1]))
                except ValueError:
                    continue
    max_numeric = max(numeric) if numeric else 0.0
    final_x = max_numeric + 1.0
    ticks = sorted(numeric)
    return final_x, ticks


def _line_chart(
    title,
    subtitle,
    series,
    value_fn,
    y_max,
    y_label,
    label_formatter=None,
):
    width = 1120
    height = 520
    pad_left = 92
    pad_right = 34
    pad_top = 38
    pad_bottom = 80
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    final_x, tick_values = _x_domain([ordered["metrics"] for ordered in series])
    min_x = 0.0
    max_x = final_x

    def x_pos(x):
        if max_x == min_x:
            return pad_left + inner_w / 2
        return pad_left + ((x - min_x) / (max_x - min_x)) * inner_w

    def y_pos(value):
        return pad_top + inner_h - (value / y_max) * inner_h

    def series_paths(ordered_metrics, color):
        points = []
        for metric in ordered_metrics:
            value = value_fn(metric)
            x = _x_from_label(metric.label, final_x)
            xx = x_pos(x)
            yy = y_pos(value)
            points.append((xx, yy, metric.label, value))
        return points, color

    all_points = []
    for ordered in series:
        all_points.append(series_paths(ordered["metrics"], ordered["color"]))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title)}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">{_escape(title)}</text>',
        f'<text x="18" y="46" font-size="13" fill="#6b7280">{_escape(subtitle)}</text>',
    ]

    ticks = [0.0] + tick_values + [final_x]
    for tick in ticks:
        xx = x_pos(tick)
        parts.append(
            f'<line x1="{xx:.2f}" y1="{pad_top}" x2="{xx:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        if tick == 0:
            label = "base"
        elif tick == final_x:
            label = "final"
        else:
            label = f"{int(tick)}"
        parts.append(
            f'<text x="{xx:.2f}" y="{height - 32}" text-anchor="middle" font-size="10" fill="#374151" transform="rotate(-28 {xx:.2f},{height - 32})">{label}</text>'
        )

    for tick in [0, y_max * 0.25, y_max * 0.5, y_max * 0.75, y_max]:
        yy = y_pos(tick)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.2f}" x2="{pad_left + inner_w}" y2="{yy:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        label = f"{tick:.2f}" if y_max <= 1.0 else f"{tick:.0f}%"
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{label}</text>'
        )

    def draw_series(points, color):
        for (x1, y1, _, _), (x2, y2, _, _) in zip(points, points[1:]):
            parts.append(
                f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="3.5"/>'
            )
        for x, y, label, value in points:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.4" fill="{color}" stroke="white" stroke-width="2"/>'
            )
            if label in {"base", "final"} or label.endswith("441") or label.endswith("252") or label.endswith("126"):
                formatted = label_formatter(value) if label_formatter else f"{value:.3f}"
                parts.append(
                    f'<text x="{x:.2f}" y="{y - 11:.2f}" text-anchor="middle" font-size="10" fill="#111827">{formatted}</text>'
                )

    for points, color in all_points:
        draw_series(points, color)

    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 10}" text-anchor="middle" font-size="13" fill="#374151">Checkpoint (numéro)</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">{_escape(y_label)}</text>'
    )
    legend_h = 22 + 22 * len(series)
    parts.append(
        f'<rect x="800" y="20" width="290" height="{legend_h}" rx="14" fill="rgba(255,255,255,0.92)" stroke="#e5e7eb"/>'
    )
    for idx, item in enumerate(series):
        yy = 44 + idx * 22
        parts.append(
            f'<circle cx="824" cy="{yy}" r="6" fill="{item["color"]}"/><text x="840" y="{yy + 4}" font-size="13" fill="#111827">{_escape(item["label"])}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _scatter_chart(series, y_from_metric, title, subtitle):
    width = 900
    height = 560
    pad_left = 92
    pad_right = 34
    pad_top = 34
    pad_bottom = 72
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    def x_pos(value):
        return pad_left + value * inner_w

    def y_pos(value):
        return pad_top + inner_h - value * inner_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title)}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">{_escape(title)}</text>',
        f'<text x="18" y="46" font-size="13" fill="#6b7280">{_escape(subtitle)}</text>',
    ]

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = x_pos(tick)
        parts.append(
            f'<line x1="{xx:.2f}" y1="{pad_top}" x2="{xx:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.2f}" y="{height - 22}" text-anchor="middle" font-size="11" fill="#6b7280">{tick:.2f}</text>'
        )

    for tick in [0, 25, 50, 75, 100]:
        yy = y_pos(tick / 100.0)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.2f}" x2="{pad_left + inner_w}" y2="{yy:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{tick:.0f}%</text>'
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.4"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.4"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6 6"/>'
    )
    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 8}" text-anchor="middle" font-size="13" fill="#374151">Score moyen</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">Taux de score parfait</text>'
    )

    for item in series:
        for metric in item["metrics"]:
            x = metric.average_score
            y = y_from_metric(metric)
            xx = x_pos(x)
            yy = y_pos(y)
            parts.append(
                f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="6.2" fill="{item["color"]}" stroke="white" stroke-width="2"/>'
            )
            if metric.label in {"base", "final"}:
                parts.append(
                    f'<text x="{xx + 10:.2f}" y="{yy - 10:.2f}" font-size="11" fill="#111827">{_escape(item["label"])} {_escape(metric.label)}</text>'
                )

    legend_y = 26
    parts.append(
        f'<rect x="620" y="20" width="240" height="{28 + 22 * len(series)}" rx="14" fill="rgba(255,255,255,0.92)" stroke="#e5e7eb"/>'
    )
    for idx, item in enumerate(series):
        yy = legend_y + idx * 22
        parts.append(
            f'<circle cx="644" cy="{yy}" r="6" fill="{item["color"]}"/><text x="660" y="{yy + 4}" font-size="13" fill="#111827">{_escape(item["label"])}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_html(no_thinking_log: pathlib.Path, thinking_log: pathlib.Path, ministral_log: pathlib.Path, output_name: str):
    series_specs = [
        {
            "label": "Sans thinking",
            "color": "#2563eb",
            "metrics": _ordered_metrics(_parse_positive_log(no_thinking_log)),
        },
        {
            "label": "Avec thinking",
            "color": "#ef4444",
            "metrics": _ordered_metrics(_parse_positive_log(thinking_log)),
        },
        {
            "label": "Ministral",
            "color": "#16a34a",
            "metrics": _ordered_metrics(_parse_positive_log(ministral_log)),
        },
    ]

    maps = [{m.label: m for m in item["metrics"]} for item in series_specs]
    shared_labels = sorted(set().union(*(m.keys() for m in maps)), key=_model_sort_key)
    if not shared_labels:
        raise RuntimeError("No checkpoint labels found in the logs.")

    bases = [m["base"] for m in maps if "base" in m]
    finals = [m["final"] for m in maps if "final" in m]
    bests = [max(item["metrics"], key=lambda m: m.average_score) for item in series_specs if item["metrics"]]

    rows = []
    for label in shared_labels:
        cells = []
        for item, mapping in zip(series_specs, maps):
            metric = mapping.get(label)
            if metric is None:
                cells.append("<td></td>")
            else:
                cells.append(f"<td>{metric.average_score:.3f}</td>")
        rows.append(
            f"""
            <tr>
              <td><span class="tag" style="background:{_stage_color(label, {})}">{_escape(label)}</span></td>
              {''.join(cells)}
            </tr>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Comparaison positive avec/sans thinking/Ministral</title>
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
        radial-gradient(circle at top right, rgba(239, 68, 68, 0.16), transparent 30%),
        linear-gradient(180deg, #050913 0, var(--bg) 56%, #050913 100%);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .wrap {{
      max-width: 1560px;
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
      max-width: 1320px;
      line-height: 1.55;
      margin-bottom: 18px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 16px 18px;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.25);
    }}
    .card .k {{
      color: var(--muted);
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 8px;
    }}
    .card .v {{
      font-size: 26px;
      font-weight: 700;
      letter-spacing: -0.03em;
    }}
    .section {{
      margin-top: 18px;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 18px;
    }}
    .section h2 {{
      margin: 0 0 8px;
      font-size: 22px;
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
      margin-top: 8px;
    }}
    .tag {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      color: white;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 8px;
      font-variant-numeric: tabular-nums;
    }}
    th, td {{
      padding: 11px 10px;
      border-bottom: 1px solid rgba(148, 163, 184, 0.18);
      text-align: right;
    }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    .footer {{
      color: var(--muted);
      font-size: 13px;
      margin-top: 14px;
    }}
    .columns {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 18px;
    }}
    @media (max-width: 760px) {{
      .svg-wrap {{ overflow-x: auto; }}
      table {{ display: block; overflow-x: auto; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Comparaison positive avec et sans thinking</h1>
    <div class="subtitle">
      Bleu: <strong>{_escape(no_thinking_log.name)}</strong>. Rouge: <strong>{_escape(thinking_log.name)}</strong>. Vert: <strong>{_escape(ministral_log.name)}</strong>.
      Les checkpoints sont ordonnés numériquement avec <strong>base=0</strong> et <strong>final</strong> en dernier.
    </div>

    <div class="grid">
      <div class="card"><div class="k">Base sans thinking</div><div class="v">{bases[0].average_score:.3f}</div></div>
      <div class="card"><div class="k">Base avec thinking</div><div class="v">{bases[1].average_score:.3f}</div></div>
      <div class="card"><div class="k">Base Ministral</div><div class="v">{bases[2].average_score:.3f}</div></div>
      <div class="card"><div class="k">Final sans / avec / Ministral</div><div class="v">{finals[0].average_score:.3f} / {finals[1].average_score:.3f} / {finals[2].average_score:.3f}</div></div>
      <div class="card"><div class="k">Meilleurs</div><div class="v">{bests[0].label} / {bests[1].label} / {bests[2].label}</div></div>
      <div class="card"><div class="k">Checkpoints uniques</div><div class="v">{len(shared_labels)}</div></div>
    </div>

    <div class="columns">
      <div class="section">
        <h2>Score moyen superposé</h2>
        <p>Comparaison directe des scores moyens par checkpoint.</p>
        <div class="svg-wrap">
          {_line_chart(
              "Score moyen comparé",
              "Courbes superposées des scores moyens.",
              series_specs,
              lambda m: m.average_score,
              1.0,
              "Score moyen",
              lambda v: f"{v:.3f}",
          )}
        </div>
      </div>

      <div class="section">
        <h2>Taux de score parfait superposé</h2>
        <p>Proportion de réponses notées 1.0 par checkpoint.</p>
        <div class="svg-wrap">
          {_line_chart(
              "Score parfait comparé",
              "Courbes superposées du taux de score parfait.",
              series_specs,
              lambda m: (m.perfect / m.count) if m.count else 0.0,
              1.0,
              "Taux de score parfait",
              lambda v: f"{v:.1%}",
          )}
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Projection 2D</h2>
      <p>Chaque point correspond à un checkpoint et combine score moyen et taux de score parfait.</p>
      <div class="svg-wrap">
        {_scatter_chart(
            series_specs,
            lambda m: (m.perfect / m.count) if m.count else 0.0,
            "Projection 2D",
            "Score moyen en abscisse, taux de score parfait en ordonnée.",
        )}
      </div>
    </div>

    <div class="section">
      <h2>Tableau récapitulatif</h2>
      <p>Scores moyens par checkpoint sur les trois séries, alignés par numéro de checkpoint.</p>
      <table>
        <thead>
          <tr>
            <th>Checkpoint</th>
            <th>Sans thinking</th>
            <th>Avec thinking</th>
            <th>Ministral</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
      <div class="footer">Fichier généré à partir de {_escape(no_thinking_log.name)}, {_escape(thinking_log.name)} et {_escape(ministral_log.name)}.</div>
    </div>
  </div>
</body>
</html>
"""
    return html_doc


def main():
    parser = argparse.ArgumentParser(
        description="Generate a combined positive comparison report with and without thinking, plus Ministral."
    )
    parser.add_argument(
        "--no-thinking-log",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-no-thinking-positive.log"),
    )
    parser.add_argument(
        "--thinking-log",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-thinking-positive.log"),
    )
    parser.add_argument(
        "--ministral-log",
        type=pathlib.Path,
        default=pathlib.Path("results5.log"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-positive-comparison-report.html"),
    )
    args = parser.parse_args()

    if not args.no_thinking_log.exists():
        raise SystemExit(f"Missing log: {args.no_thinking_log}")
    if not args.thinking_log.exists():
        raise SystemExit(f"Missing log: {args.thinking_log}")
    if not args.ministral_log.exists():
        raise SystemExit(f"Missing log: {args.ministral_log}")

    html_doc = _build_html(args.no_thinking_log, args.thinking_log, args.ministral_log, args.output.name)
    args.output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
