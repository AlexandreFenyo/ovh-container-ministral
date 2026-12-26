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


def _stage_color(label: str) -> str:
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


def _build_ordered_metrics(metrics: dict[str, PositiveMetric]) -> list[PositiveMetric]:
    return [metrics[label] for label in sorted(metrics.keys(), key=_model_sort_key)]


def _render_line_chart(title, subtitle, ordered_metrics, value_attr, y_max, y_label, color=None):
    width = 1080
    height = 520
    pad_left = 92
    pad_right = 28
    pad_top = 38
    pad_bottom = 78
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    labels = [m.label for m in ordered_metrics]
    step = _infer_step(labels)
    numeric = [float(l.split("-", 1)[1]) for l in labels if l.startswith("checkpoint-") and l.split("-", 1)[1].isdigit()]
    max_numeric = max(numeric) if numeric else 0.0
    final_x = max_numeric + step
    xs = [_x_from_label(m.label, final_x) for m in ordered_metrics]
    min_x = min(xs) if xs else 0.0
    max_x = max(xs) if xs else 1.0

    def x_pos(x):
        if max_x == min_x:
            return pad_left + inner_w / 2
        return pad_left + ((x - min_x) / (max_x - min_x)) * inner_w

    def y_pos(value):
        return pad_top + inner_h - (value / y_max) * inner_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title)}">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        f'<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">{_escape(title)}</text>',
        f'<text x="18" y="46" font-size="13" fill="#6b7280">{_escape(subtitle)}</text>',
    ]

    for tick in [0, 63, 126, 189, 252, 315, 378, 441, 504, final_x]:
        if tick > max_x:
            continue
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
            f'<text x="{xx:.2f}" y="{height - 30}" text-anchor="middle" font-size="10" fill="#374151" transform="rotate(-28 {xx:.2f},{height - 30})">{label}</text>'
        )

    for tick in [0, y_max * 0.25, y_max * 0.5, y_max * 0.75, y_max]:
        yy = y_pos(tick)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.2f}" x2="{pad_left + inner_w}" y2="{yy:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{tick:.2f}</text>'
        )

    line_pts = []
    for metric, x in zip(ordered_metrics, xs):
        if value_attr == "perfect":
            value = (metric.perfect / metric.count) if metric.count else 0.0
        else:
            value = getattr(metric, value_attr)
        xx = x_pos(x)
        yy = y_pos(value)
        line_pts.append((xx, yy))
        parts.append(
            f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="5.4" fill="{color or _stage_color(metric.label)}" stroke="white" stroke-width="2"/>'
        )
        value_label = f"{value:.3f}" if value_attr != "perfect" else f"{value:.1%}"
        parts.append(
            f'<text x="{xx:.2f}" y="{yy - 11:.2f}" text-anchor="middle" font-size="10" fill="#111827">{value_label}</text>'
        )

    for (x1, y1), (x2, y2) in zip(line_pts, line_pts[1:]):
        parts.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color or "#2563eb"}" stroke-width="3.5"/>'
        )

    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 8}" text-anchor="middle" font-size="13" fill="#374151">Checkpoint (numéro)</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">{_escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_scatter(ordered_metrics):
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
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Projection 2D des checkpoints">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
        '<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">Projection 2D des checkpoints</text>',
        '<text x="18" y="46" font-size="13" fill="#6b7280">Chaque point combine le score moyen et le taux de score parfait. Le coin supérieur droit est le meilleur.</text>',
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

    for metric in ordered_metrics:
        x = metric.average_score
        y = metric.perfect / metric.count if metric.count else 0.0
        xx = x_pos(x)
        yy = y_pos(y)
        parts.append(
            f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="6.2" fill="{_stage_color(metric.label)}" stroke="white" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{xx + 10:.2f}" y="{yy - 10:.2f}" font-size="11" fill="#111827">{_escape(metric.label)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _mode_label(log_path: pathlib.Path) -> str:
    name = log_path.name
    if "no-thinking" in name:
        return "sans thinking"
    if "thinking" in name:
        return "avec thinking"
    return "positives"


def _build_html(log_path: pathlib.Path, output_name: str):
    metrics = _parse_positive_log(log_path)
    ordered = _build_ordered_metrics(metrics)
    if not ordered:
        raise RuntimeError("No checkpoint metrics found in log.")

    total = ordered[0].total
    final = metrics.get("final")
    base = metrics.get("base")
    best_avg = max(ordered, key=lambda m: m.average_score)
    best_perfect = max(ordered, key=lambda m: (m.perfect / m.count) if m.count else 0.0)
    mode = _mode_label(log_path)

    rows = []
    for metric in ordered:
        perfect_rate = (metric.perfect / metric.count) if metric.count else 0.0
        delta_avg = metric.average_score - (base.average_score if base else 0.0)
        rows.append(
            f"""
            <tr>
              <td><span class="tag" style="background:{_stage_color(metric.label)}">{_escape(metric.label)}</span></td>
              <td>{metric.average_score:.3f}</td>
              <td>{perfect_rate:.1%}</td>
              <td>{metric.perfect}/{metric.count}</td>
              <td>{delta_avg:+.3f}</td>
            </tr>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Performances positives {mode}</title>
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
      max-width: 1540px;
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
    <h1>Performances positives {mode}</h1>
    <div class="subtitle">
      Analyse du log <strong>{_escape(log_path.name)}</strong> sur le split validation.
      Le fichier contient les checkpoints <strong>base</strong> à <strong>final</strong> et permet de comparer la qualité positive selon l'avancement du fine-tuning.
    </div>

    <div class="grid">
      <div class="card"><div class="k">Exemples / checkpoint</div><div class="v">{total}</div></div>
      <div class="card"><div class="k">Base moyenne</div><div class="v">{base.average_score:.3f}</div></div>
      <div class="card"><div class="k">Meilleure moyenne</div><div class="v">{best_avg.label} ({best_avg.average_score:.3f})</div></div>
      <div class="card"><div class="k">Meilleur parfait</div><div class="v">{best_perfect.label} ({(best_perfect.perfect / best_perfect.count):.1%})</div></div>
      <div class="card"><div class="k">Final</div><div class="v">{final.average_score:.3f}</div></div>
      <div class="card"><div class="k">Checkpoints</div><div class="v">{len(ordered)}</div></div>
    </div>

    <div class="columns">
      <div class="section">
        <h2>Moyenne par checkpoint</h2>
        <p>Le graphique principal montre l'évolution du score moyen du juge OVH pour chaque checkpoint, ordonné numériquement avec <strong>base=0</strong> et <strong>final</strong> en dernier.</p>
        <div class="svg-wrap">
          {_render_line_chart(
              "Score moyen",
              "Moyenne des scores positifs par checkpoint.",
              ordered,
              "average_score",
              1.0,
              "Score moyen",
              "#2563eb",
          )}
        </div>
      </div>

      <div class="section">
        <h2>Taux de score parfait</h2>
        <p>Ce graphe met en évidence la proportion de réponses notées <strong>1.0</strong> par checkpoint.</p>
        <div class="svg-wrap">
          {_render_line_chart(
              "Score parfait",
              "Proportion de scores à 1.0 par checkpoint.",
              ordered,
              "perfect",
              1.0,
              "Taux de score parfait",
              "#f59e0b",
          )}
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Projection 2D</h2>
      <p>Le nuage de points compare directement le score moyen et le taux de score parfait. Le coin supérieur droit est le meilleur compromis.</p>
      <div class="svg-wrap">
        {_render_scatter(ordered)}
      </div>
    </div>

    <div class="section">
      <h2>Tableau récapitulatif</h2>
      <p>Les deltas sont calculés par rapport au checkpoint <strong>base</strong>.</p>
      <table>
        <thead>
          <tr>
            <th>Modèle</th>
            <th>Moyenne</th>
            <th>Score parfait</th>
            <th>Parfaits</th>
            <th>Δ vs base</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
      <div class="footer">Fichier généré à partir de {_escape(log_path.name)}.</div>
    </div>
  </div>
</body>
</html>
"""
    return html_doc


def main():
    parser = argparse.ArgumentParser(description="Generate a positive checkpoint report.")
    parser.add_argument("--log", type=pathlib.Path, default=pathlib.Path("results-gpt-thinking-positive.log"))
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("results-gpt-thinking-positive-report.html"))
    args = parser.parse_args()

    if not args.log.exists():
        raise SystemExit(f"Missing log: {args.log}")

    html_doc = _build_html(args.log, args.output.name)
    args.output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
