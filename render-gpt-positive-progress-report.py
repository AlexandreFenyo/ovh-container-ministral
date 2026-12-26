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
        return (1, 0, label)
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

    metrics: dict[str, PositiveMetric] = {}
    for label in scores:
        metrics[label] = PositiveMetric(
            label=label,
            average_score=scores[label] / counts[label],
            count=counts[label],
            total=totals[label],
        )
    return metrics


def _parse_progress_log(path: pathlib.Path):
    total = None
    scores = []
    labels = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(
            r"^\[split=.*\]\[checkpoint=base\] (\d+)/(\d+) -> ([0-9.]+)$", line
        )
        if not match:
            continue
        idx = int(match.group(1))
        total = int(match.group(2))
        score = float(match.group(3))
        labels.append(idx)
        scores.append(score)
    if not scores:
        raise RuntimeError(f"No base progress data found in {path}")
    return total, labels, scores


def _svg_line_chart(title, subtitle, points, y_max, color, y_label, x_formatter):
    width = 980
    height = 500
    pad_left = 90
    pad_right = 28
    pad_top = 38
    pad_bottom = 78
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom
    steps = max(len(points) - 1, 1)

    def x_pos(idx):
        return pad_left + (idx / steps) * inner_w

    def y_pos(value):
        return pad_top + inner_h - (value / y_max) * inner_h

    parts = []
    parts.append(f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title)}">')
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')
    parts.append(f'<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">{_escape(title)}</text>')
    parts.append(f'<text x="18" y="46" font-size="13" fill="#6b7280">{_escape(subtitle)}</text>')

    for tick in [0, y_max * 0.25, y_max * 0.5, y_max * 0.75, y_max]:
        yy = y_pos(tick)
        parts.append(
            f'<line x1="{pad_left}" y1="{yy:.2f}" x2="{pad_left + inner_w}" y2="{yy:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        label = f"{tick:.2f}" if y_max <= 1.0 else f"{tick:.0f}%"
        parts.append(
            f'<text x="{pad_left - 10}" y="{yy + 4:.2f}" text-anchor="end" font-size="11" fill="#6b7280">{label}</text>'
        )

    xs = []
    ys = []
    line_points = []
    for idx, (label, value) in enumerate(points):
        xx = x_pos(idx)
        yy = y_pos(value)
        xs.append(xx)
        ys.append(yy)
        line_points.append(f"{xx:.2f},{yy:.2f}")
        parts.append(
            f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="5.2" fill="{color}" stroke="white" stroke-width="2"/>'
        )
        if idx == 0 or idx == len(points) - 1 or idx % max(1, len(points) // 6) == 0:
            parts.append(
                f'<text x="{xx:.2f}" y="{height - 24}" text-anchor="middle" font-size="10" fill="#374151">{_escape(x_formatter(label))}</text>'
            )

    for idx in range(len(xs) - 1):
        parts.append(
            f'<line x1="{xs[idx]:.2f}" y1="{ys[idx]:.2f}" x2="{xs[idx+1]:.2f}" y2="{ys[idx+1]:.2f}" stroke="{color}" stroke-width="3.5"/>'
        )

    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 10}" text-anchor="middle" font-size="13" fill="#374151">{_escape(y_label)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_scatter(title, subtitle, points):
    width = 900
    height = 520
    pad_left = 84
    pad_right = 28
    pad_top = 38
    pad_bottom = 72
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    def x_pos(value):
        return pad_left + value * inner_w

    def y_pos(value):
        return pad_top + inner_h - (value / 1.0) * inner_h

    parts = []
    parts.append(f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title)}">')
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="white"/>')
    parts.append(f'<text x="18" y="24" font-size="22" font-weight="700" fill="#111827">{_escape(title)}</text>')
    parts.append(f'<text x="18" y="46" font-size="13" fill="#6b7280">{_escape(subtitle)}</text>')

    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = x_pos(tick)
        parts.append(
            f'<line x1="{xx:.2f}" y1="{pad_top}" x2="{xx:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.2f}" y="{height - 22}" text-anchor="middle" font-size="11" fill="#6b7280">{tick:.2f}</text>'
        )

    for tick in [0, 25, 50, 75, 100]:
        yy = y_pos(tick)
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
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 6}" text-anchor="middle" font-size="13" fill="#374151">Score moyen cumulé</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="13" fill="#374151">Score</text>'
    )

    for idx, (x_label, y_label, color) in enumerate(points):
        xx = x_pos(x_label)
        yy = y_pos(y_label)
        parts.append(
            f'<circle cx="{xx:.2f}" cy="{yy:.2f}" r="6.2" fill="{color}" stroke="white" stroke-width="2"/>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_html(log_path: pathlib.Path, output_name: str):
    metrics = _parse_positive_log(log_path)
    total, labels, scores = _parse_progress_log(log_path)
    common = sorted(metrics.keys(), key=_model_sort_key)
    if not common:
        raise RuntimeError("No checkpoints found in the log.")

    base = metrics.get("base")
    final = metrics.get("final")
    completed = sum(1 for s in scores if s >= 0 or s < 0)
    avg_score = sum(scores) / len(scores)
    cumulative = []
    acc = 0.0
    for i, score in enumerate(scores, 1):
        acc += score
        cumulative.append((i, acc / i, "#2563eb"))

    checkpoint_points = [(idx, metrics[label].average_score) for idx, label in enumerate(common)]
    checkpoint_labels = [(label, metrics[label].average_score) for label in common]

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Performances positives par checkpoint</title>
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
      max-width: 1520px;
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
      max-width: 1280px;
      line-height: 1.55;
      margin-bottom: 18px;
    }}
    .warning {{
      color: #fbbf24;
      margin: 10px 0 0;
      line-height: 1.5;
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
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Performances positives par checkpoint</h1>
    <div class="subtitle">
      Le log <strong>{_escape(log_path.name)}</strong> est incomplet: il contient uniquement les {len(scores)} premières évaluations du checkpoint <strong>base</strong> sur 227 exemples positifs.
      Le rapport affiche donc une vue de progression utile, tout en signalant clairement que les autres checkpoints ne sont pas encore présents dans ce fichier.
    </div>
    <p class="warning">Le run s'est arrêté avant les checkpoints intermédiaires et la synthèse finale. Les graphiques ci-dessous utilisent uniquement les données effectivement présentes dans le log.</p>

    <div class="grid">
      <div class="card">
        <div class="k">Exemples évalués</div>
        <div class="v">{len(scores)}/{total}</div>
      </div>
      <div class="card">
        <div class="k">Score moyen base</div>
        <div class="v">{avg_score:.3f}</div>
      </div>
      <div class="card">
        <div class="k">Non nuls</div>
        <div class="v">{sum(1 for s in scores if s > 0)}</div>
      </div>
      <div class="card">
        <div class="k">Checkpoint visibles</div>
        <div class="v">{len(common)}</div>
      </div>
    </div>

    <div class="columns">
      <div class="section">
        <h2>Courbe par checkpoint</h2>
        <p>Le fichier ne contient pour l'instant qu'un seul checkpoint exploitable, <strong>base</strong>. Le graphe reste utile comme ancre pour le futur run complet.</p>
        <div class="svg-wrap">
          {_svg_line_chart(
              "Checkpoint moyen",
              "Moyenne des scores par checkpoint présents dans le log.",
              [(label, metrics[label].average_score) for label in common],
              1.0,
              "#2563eb",
              "Score moyen",
              lambda label: label,
          )}
        </div>
      </div>

      <div class="section">
        <h2>Progression base</h2>
        <p>Score moyen cumulé sur les {len(scores)} premiers exemples du checkpoint <strong>base</strong>. Cela permet de voir la stabilité des jugements sur l'échantillon déjà traité.</p>
        <div class="svg-wrap">
          {_svg_line_chart(
              "Progression cumulative du base",
              "Chaque point est la moyenne cumulée des scores au fil des exemples évalués.",
              [(idx, value) for idx, value, _ in cumulative],
              1.0,
              "#f59e0b",
              "Score cumulé",
              lambda idx: str(idx),
          )}
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Récapitulatif checkpoints</h2>
      <p>Les checkpoints visibles dans ce log sont limités à la phase base. Quand le run sera complet, cette table pourra comparer toutes les variantes.</p>
      <div class="svg-wrap">
        <svg viewBox="0 0 1100 180" role="img" aria-label="Résumé checkpoints">
          <rect x="0" y="0" width="100%" height="100%" fill="white"/>
          <text x="18" y="26" font-size="22" font-weight="700" fill="#111827">Résumé</text>
          <text x="18" y="48" font-size="13" fill="#6b7280">Checkpoint unique présent dans le log: base.</text>
          <rect x="18" y="70" width="1060" height="70" rx="16" fill="#f8fafc" stroke="#e5e7eb"/>
          <text x="36" y="104" font-size="15" fill="#111827">base</text>
          <text x="96" y="104" font-size="15" fill="#111827">{avg_score:.3f}</text>
          <text x="160" y="104" font-size="15" fill="#111827">{len(scores)}/{total}</text>
          <text x="240" y="104" font-size="15" fill="#111827">log incomplet</text>
        </svg>
      </div>
      <div class="footer">Fichier généré à partir de {_escape(log_path.name)}.</div>
    </div>
  </div>
</body>
</html>
"""
    return html_doc


def main():
    parser = argparse.ArgumentParser(description="Generate a positive performance report from a log file.")
    parser.add_argument("--log", type=pathlib.Path, default=pathlib.Path("results-gpt-no-thinking-positive.log"))
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("results-gpt-no-thinking-positive-report.html"))
    args = parser.parse_args()

    if not args.log.exists():
        raise SystemExit(f"Missing log: {args.log}")

    html_doc = _build_html(args.log, args.output.name)
    args.output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
