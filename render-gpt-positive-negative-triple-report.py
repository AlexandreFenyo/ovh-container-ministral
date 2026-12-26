#!/usr/bin/env python3
import argparse
import html
import math
import pathlib
import re
from dataclasses import dataclass


@dataclass
class PositiveMetric:
    label: str
    average_score: float
    count: int
    total: int
    perfect: int


@dataclass
class NegativeMetric:
    label: str
    correct: int
    total: int
    accuracy_pct: float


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


def _checkpoint_x(label: str, final_x: float) -> float:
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


def _ordered_metrics(metrics: dict[str, PositiveMetric | NegativeMetric]):
    return [metrics[label] for label in sorted(metrics.keys(), key=_model_sort_key)]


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


def _parse_negative_log(path: pathlib.Path) -> dict[str, NegativeMetric]:
    metrics: dict[str, NegativeMetric] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^== (.+) ==$", line)
        if match:
            current = match.group(1)
            continue
        match = re.match(r"^Accuracy: (\d+)/(\d+) \(([0-9.]+)%\)$", line)
        if match and current:
            metrics[current] = NegativeMetric(
                current,
                int(match.group(1)),
                int(match.group(2)),
                float(match.group(3)),
            )
    return metrics


def _x_domain(series_metrics: list[list]) -> tuple[float, list[float]]:
    numeric: set[float] = set()
    for metrics in series_metrics:
        for metric in metrics:
            if metric.label.startswith("checkpoint-"):
                try:
                    numeric.add(float(metric.label.split("-", 1)[1]))
                except ValueError:
                    continue
    max_numeric = max(numeric) if numeric else 0.0
    return max_numeric + 1.0, sorted(numeric)


def _line_chart(title, subtitle, series, value_fn, y_max, y_label, value_formatter, highlight_labels=None):
    width = 1180
    height = 520
    pad_left = 92
    pad_right = 34
    pad_top = 38
    pad_bottom = 86
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    final_x, tick_values = _x_domain([item["metrics"] for item in series])

    def x_pos(x):
        return pad_left + (x / final_x) * inner_w if final_x else pad_left + inner_w / 2

    def y_pos(value):
        return pad_top + inner_h - (value / y_max) * inner_h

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
        label = f"{tick:.1f}%" if y_max <= 1.0 else f"{tick:.0f}%"
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{label}</text>'
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.4"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 8}" text-anchor="middle" font-size="13" fill="#374151">Checkpoint</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">{_escape(y_label)}</text>'
    )

    for item in series:
        ordered = item["metrics"]
        points = []
        for metric in ordered:
            x = _checkpoint_x(metric.label, final_x)
            y = value_fn(metric)
            points.append((x_pos(x), y_pos(y), metric.label, y))
        parts.append(
            '<polyline fill="none" stroke="{color}" stroke-width="3" points="{pts}"/>'.format(
                color=item["color"],
                pts=" ".join(f"{x:.2f},{y:.2f}" for x, y, _, _ in points),
            )
        )
        for x, y, label, value in points:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.6" fill="{item["color"]}" stroke="white" stroke-width="2"/>'
            )
            if highlight_labels and label in highlight_labels:
                parts.append(
                    f'<text x="{x + 8:.2f}" y="{y - 10:.2f}" font-size="10.5" fill="#111827">{_escape(item["label"])} {_escape(label)} {value_formatter(value)}</text>'
                )

    legend_h = 24 + 22 * len(series)
    legend_x = width - 314
    legend_y = height - legend_h - 18
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="310" height="{legend_h}" rx="14" fill="rgba(255,255,255,0.92)" stroke="#e5e7eb"/>'
    )
    for idx, item in enumerate(series):
        yy = legend_y + 24 + idx * 22
        parts.append(
            f'<circle cx="{legend_x + 24}" cy="{yy}" r="6" fill="{item["color"]}"/><text x="{legend_x + 40}" y="{yy + 4}" font-size="13" fill="#111827">{_escape(item["label"])}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _scatter_chart(series, title, subtitle):
    width = 960
    height = 600
    pad_left = 88
    pad_right = 34
    pad_top = 34
    pad_bottom = 74
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    def x_pos(value):
        return pad_left + (value / 100.0) * inner_w

    def y_pos(value):
        return pad_top + inner_h - (value / 100.0) * inner_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title)}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">{_escape(title)}</text>',
        f'<text x="18" y="46" font-size="13" fill="#6b7280">{_escape(subtitle)}</text>',
    ]

    for tick in [0, 25, 50, 75, 100]:
        xx = x_pos(tick)
        yy = y_pos(tick)
        parts.append(
            f'<line x1="{xx:.2f}" y1="{pad_top}" x2="{xx:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.2f}" x2="{pad_left + inner_w}" y2="{yy:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.2f}" y="{height - 42}" text-anchor="middle" font-size="11" fill="#6b7280">{tick}%</text>'
        )
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{tick}%</text>'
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
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 10}" text-anchor="middle" font-size="13" fill="#374151">Score positif moyen (%)</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">Exactitude négative (%)</text>'
    )

    for item in series:
        pts = []
        for metric in item["pairs"]:
            px = x_pos(metric["positive"])
            py = y_pos(metric["negative"])
            pts.append((px, py, metric["label"]))
        if len(pts) >= 2:
            parts.append(
                '<polyline fill="none" stroke="{color}" stroke-width="2.6" stroke-opacity="0.42" points="{pts}"/>'.format(
                    color=item["color"],
                    pts=" ".join(f"{x:.2f},{y:.2f}" for x, y, _ in pts),
                )
            )
        for x, y, label in pts:
            parts.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.2" fill="{item["color"]}" stroke="white" stroke-width="2"/>'
            )
            if label in item["highlight_labels"]:
                parts.append(
                    f'<text x="{x + 10:.2f}" y="{y - 10:.2f}" font-size="11" fill="#111827">{_escape(item["label"])} {_escape(label)}</text>'
                )

    legend_h = 24 + 22 * len(series)
    legend_x = width - 274
    legend_y = height - legend_h - 18
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="270" height="{legend_h}" rx="14" fill="rgba(255,255,255,0.92)" stroke="#e5e7eb"/>'
    )
    for idx, item in enumerate(series):
        yy = legend_y + 24 + idx * 22
        parts.append(
            f'<circle cx="{legend_x + 24}" cy="{yy}" r="6" fill="{item["color"]}"/><text x="{legend_x + 40}" y="{yy + 4}" font-size="13" fill="#111827">{_escape(item["label"])}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_html(no_pos: pathlib.Path, th_pos: pathlib.Path, minis_pos: pathlib.Path, no_neg: pathlib.Path, th_neg: pathlib.Path, minis_neg: pathlib.Path, output_name: str):
    models = [
        {
            "label": "GPT sans thinking",
            "color": "#2563eb",
            "positive": _ordered_metrics(_parse_positive_log(no_pos)),
            "negative": _ordered_metrics(_parse_negative_log(no_neg)),
        },
        {
            "label": "GPT avec thinking",
            "color": "#ef4444",
            "positive": _ordered_metrics(_parse_positive_log(th_pos)),
            "negative": _ordered_metrics(_parse_negative_log(th_neg)),
        },
        {
            "label": "Ministral",
            "color": "#16a34a",
            "positive": _ordered_metrics(_parse_positive_log(minis_pos)),
            "negative": _ordered_metrics(_parse_negative_log(minis_neg)),
        },
    ]

    for model in models:
        pos_map = {m.label: m for m in model["positive"]}
        neg_map = {m.label: m for m in model["negative"]}
        common_labels = sorted(set(pos_map) & set(neg_map), key=_model_sort_key)
        model["pos_map"] = pos_map
        model["neg_map"] = neg_map
        model["common_labels"] = common_labels
        model["pairs"] = [
            {
                "label": label,
                "positive": pos_map[label].average_score * 100.0,
                "negative": neg_map[label].accuracy_pct,
            }
            for label in common_labels
        ]
        model["base_pos"] = pos_map["base"].average_score * 100.0
        model["base_neg"] = neg_map["base"].accuracy_pct
        model["final_pos"] = pos_map["final"].average_score * 100.0
        model["final_neg"] = neg_map["final"].accuracy_pct
        model["best_pos"] = max(model["positive"], key=lambda m: m.average_score)
        model["best_neg"] = max(model["negative"], key=lambda m: m.accuracy_pct)

    positive_series = [{"label": m["label"], "color": m["color"], "metrics": m["positive"]} for m in models]
    negative_series = [{"label": m["label"], "color": m["color"], "metrics": m["negative"]} for m in models]
    scatter_series = [
        {
            "label": m["label"],
            "color": m["color"],
            "pairs": m["pairs"],
            "highlight_labels": {"base", "final", m["best_pos"].label, m["best_neg"].label},
        }
        for m in models
    ]

    summary_cards = []
    for model in models:
        summary_cards.append(
            f"""
            <div class="card">
              <div class="k">{_escape(model['label'])}</div>
              <div class="v">{model['base_pos']:.1f}% / {model['base_neg']:.1f}%</div>
              <div class="s">Base positif / négatif</div>
              <div class="mini">{model['final_pos']:.1f}% / {model['final_neg']:.1f}% final</div>
              <div class="mini">Meilleurs: {model['best_pos'].label} / {model['best_neg'].label}</div>
            </div>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Comparaison positive et négative des trois modèles</title>
  <style>
    :root {{
      --bg: #08101d;
      --panel: rgba(15, 23, 42, 0.84);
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
        radial-gradient(circle at top left, rgba(37, 99, 235, 0.24), transparent 34%),
        radial-gradient(circle at top right, rgba(34, 197, 94, 0.16), transparent 30%),
        linear-gradient(180deg, #050913 0, var(--bg) 56%, #050913 100%);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .wrap {{
      max-width: 1560px;
      margin: 0 auto;
      padding: 32px 20px 48px;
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
      margin-bottom: 20px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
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
    .card .s, .card .mini {{
      margin-top: 6px;
      color: var(--muted);
      font-size: 13px;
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
    .columns {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 18px;
    }}
    .footer {{
      color: var(--muted);
      font-size: 13px;
      margin-top: 14px;
    }}
    @media (max-width: 760px) {{
      .svg-wrap {{ overflow-x: auto; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Comparaison positive et négative des trois modèles</h1>
    <div class="subtitle">
      Bleu: GPT sans thinking. Rouge: GPT avec thinking. Vert: Ministral.
      Les checkpoints sont ordonnés numériquement avec <strong>base=0</strong> et <strong>final</strong> en dernier.
      Les scores positifs sont affichés en pourcentage de score moyen pour faciliter la comparaison avec l'exactitude négative.
    </div>

    <div class="grid">
      {''.join(summary_cards)}
    </div>

    <div class="columns">
      <div class="section">
        <h2>Taux positifs selon les checkpoints</h2>
        <p>Score positif moyen par checkpoint, superposé pour les trois modèles.</p>
        <div class="svg-wrap">
          {_line_chart(
              "Taux positifs par checkpoint",
              "Score positif moyen en pourcentage, checkpoint ordonnés numériquement.",
              positive_series,
              lambda m: m.average_score * 100.0,
              100.0,
              "Score positif moyen (%)",
              lambda v: f"{v:.1f}%",
              highlight_labels={"base", "final"},
          )}
        </div>
      </div>

      <div class="section">
        <h2>Taux négatifs selon les checkpoints</h2>
        <p>Exactitude négative par checkpoint, sur la même échelle et avec les mêmes checkpoints ordonnés numériquement.</p>
        <div class="svg-wrap">
          {_line_chart(
              "Taux négatifs par checkpoint",
              "Exactitude négative en pourcentage, checkpoint ordonnés numériquement.",
              negative_series,
              lambda m: m.accuracy_pct,
              100.0,
              "Exactitude négative (%)",
              lambda v: f"{v:.1f}%",
              highlight_labels={"base", "final"},
          )}
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Projection 2D</h2>
      <p>Chaque point combine le taux positif et l'exactitude négative d'un checkpoint. Les trajectoires montrent la progression de chaque modèle.</p>
      <div class="svg-wrap">
        {_scatter_chart(
            scatter_series,
            "Projection positive / négative",
            "Axe X: score positif moyen (%). Axe Y: exactitude négative (%).",
        )}
      </div>
    </div>

    <div class="footer">
      Fichier généré à partir de {', '.join(_escape(p.name) for p in [no_pos, th_pos, minis_pos, no_neg, th_neg, minis_neg])}.
    </div>
  </div>
</body>
</html>
"""
    return html_doc


def main():
    parser = argparse.ArgumentParser(description="Generate a triple comparison report from positive and negative logs.")
    parser.add_argument("--no-thinking-positive-log", type=pathlib.Path, default=pathlib.Path("results-gpt-no-thinking-positive.log"))
    parser.add_argument("--thinking-positive-log", type=pathlib.Path, default=pathlib.Path("results-gpt-thinking-positive.log"))
    parser.add_argument("--ministral-positive-log", type=pathlib.Path, default=pathlib.Path("results5.log"))
    parser.add_argument("--no-thinking-negative-log", type=pathlib.Path, default=pathlib.Path("results-gpt-no-thinking-negative.log"))
    parser.add_argument("--thinking-negative-log", type=pathlib.Path, default=pathlib.Path("results-gpt-thinking-negative.log"))
    parser.add_argument("--ministral-negative-log", type=pathlib.Path, default=pathlib.Path("results4.log"))
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("results-gpt-positive-negative-comparison-report.html"))
    args = parser.parse_args()

    for path in [
        args.no_thinking_positive_log,
        args.thinking_positive_log,
        args.ministral_positive_log,
        args.no_thinking_negative_log,
        args.thinking_negative_log,
        args.ministral_negative_log,
    ]:
        if not path.exists():
            raise SystemExit(f"Missing log: {path}")

    html_doc = _build_html(
        args.no_thinking_positive_log,
        args.thinking_positive_log,
        args.ministral_positive_log,
        args.no_thinking_negative_log,
        args.thinking_negative_log,
        args.ministral_negative_log,
        args.output.name,
    )
    args.output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
