#!/usr/bin/env python3
import argparse
import html
import math
import pathlib
import re
from dataclasses import dataclass


@dataclass
class NegativeMetric:
    label: str
    correct: int
    total: int
    accuracy_pct: float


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


def _escape(value) -> str:
    return html.escape(str(value), quote=True)


def _render_line_chart(series_a, series_b):
    width = 1060
    height = 560
    pad_left = 82
    pad_right = 30
    pad_top = 28
    pad_bottom = 84
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    xs = [x for _, x, _ in series_a]
    min_x = min(xs)
    max_x = max(xs)
    max_y = 100.0

    def x_to_px(x):
        if max_x == min_x:
            return pad_left + inner_w / 2
        return pad_left + ((x - min_x) / (max_x - min_x)) * inner_w

    def y_to_px(y):
        return pad_top + inner_h - (y / max_y * inner_h)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Accuracy comparison across checkpoints">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
    ]

    for tick in [0, 63, 126, 189, 252, 315, 378, 441, 504, 567]:
        x = x_to_px(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{pad_top}" x2="{x:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{height - 50}" text-anchor="middle" font-size="12" fill="#6b7280">{tick}</text>'
        )

    for tick in [0, 25, 50, 75, 100]:
        y = y_to_px(tick)
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.2f}" x2="{pad_left + inner_w}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_left - 12}" y="{y + 4:.2f}" text-anchor="end" font-size="12" fill="#6b7280">{tick:.0f}%</text>'
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 20}" text-anchor="middle" font-size="14" fill="#111827">Checkpoint</text>'
    )
    parts.append(
        f'<text transform="translate(20 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="14" fill="#111827">Exactitude négative</text>'
    )

    for label, x, y in series_a:
        px = x_to_px(x)
        py = y_to_px(y)
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="6.5" fill="#2563eb" stroke="white" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{px + 8:.2f}" y="{py - 10:.2f}" font-size="12" fill="#1f2937">{_escape(label)}</text>'
        )

    line_a = " ".join(f"{x_to_px(x):.2f},{y_to_px(y):.2f}" for _, x, y in series_a)
    line_b = " ".join(f"{x_to_px(x):.2f},{y_to_px(y):.2f}" for _, x, y in series_b)
    parts.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="3" points="{line_a}"/>')
    parts.append(f'<polyline fill="none" stroke="#ef4444" stroke-width="3" points="{line_b}"/>')

    for label, x, y in series_b:
        px = x_to_px(x)
        py = y_to_px(y)
        parts.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="6.5" fill="#ef4444" stroke="white" stroke-width="2"/>'
        )

    parts.append(
        '<rect x="790" y="24" width="240" height="76" rx="14" fill="rgba(255,255,255,0.92)" stroke="#e5e7eb"/>'
    )
    parts.append(
        '<circle cx="814" cy="50" r="6" fill="#2563eb"/><text x="830" y="54" font-size="13" fill="#111827">Sans thinking</text>'
    )
    parts.append(
        '<circle cx="814" cy="76" r="6" fill="#ef4444"/><text x="830" y="80" font-size="13" fill="#111827">Avec thinking</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_scatter(points):
    width = 900
    height = 560
    pad_left = 92
    pad_right = 34
    pad_top = 28
    pad_bottom = 72
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    def x_to_px(x):
        return pad_left + (x / 100.0 * inner_w)

    def y_to_px(y):
        return pad_top + inner_h - (y / 100.0 * inner_h)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Scatter plot comparing both fine-tuning versions">',
        '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
    ]

    for tick in [0, 25, 50, 75, 100]:
        x = x_to_px(tick)
        y = y_to_px(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{pad_top}" x2="{x:.2f}" y2="{pad_top + inner_h}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.2f}" x2="{pad_left + inner_w}" y2="{y:.2f}" stroke="#e5e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{height - 42}" text-anchor="middle" font-size="12" fill="#6b7280">{tick}%</text>'
        )
        parts.append(
            f'<text x="{pad_left - 12}" y="{y + 4:.2f}" text-anchor="end" font-size="12" fill="#6b7280">{tick}%</text>'
        )

    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{pad_top + inner_h}" stroke="#111827" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top + inner_h}" x2="{pad_left + inner_w}" y2="{pad_top}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="6 6"/>'
    )
    parts.append(
        f'<text x="{pad_left + inner_w / 2:.2f}" y="{height - 16}" text-anchor="middle" font-size="14" fill="#111827">Sans thinking (%)</text>'
    )
    parts.append(
        f'<text transform="translate(18 {pad_top + inner_h / 2:.2f}) rotate(-90)" text-anchor="middle" font-size="14" fill="#111827">Avec thinking (%)</text>'
    )

    for label, no_thinking, thinking in points:
        x = x_to_px(no_thinking)
        y = y_to_px(thinking)
        parts.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{_stage_color(label)}" stroke="white" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{x + 10:.2f}" y="{y - 10:.2f}" font-size="12" fill="#111827">{_escape(label)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_html(no_thinking_log: pathlib.Path, thinking_log: pathlib.Path, output_name: str):
    no_thinking = _parse_negative_log(no_thinking_log)
    thinking = _parse_negative_log(thinking_log)
    labels = sorted(set(no_thinking) & set(thinking), key=_model_sort_key)
    if not labels:
        raise RuntimeError("No common model labels found between the two logs.")

    rows = []
    for label in labels:
        a = no_thinking[label]
        b = thinking[label]
        rows.append(
            {
                "label": label,
                "no_thinking": a.accuracy_pct,
                "thinking": b.accuracy_pct,
                "delta": b.accuracy_pct - a.accuracy_pct,
                "correct_a": a.correct,
                "correct_b": b.correct,
                "total": a.total,
                "stage": _stage_color(label),
            }
        )

    best_delta = max(rows, key=lambda row: row["delta"])
    worst_delta = min(rows, key=lambda row: row["delta"])
    best_no = max(rows, key=lambda row: row["no_thinking"])
    best_th = max(rows, key=lambda row: row["thinking"])
    base_row = next(row for row in rows if row["label"] == "base")
    final_row = next(row for row in rows if row["label"] == "final")

    def checkpoint_x(label):
        if label == "base":
            return 0.0
        if label.startswith("checkpoint-"):
            try:
                return float(label.split("-", 1)[1])
            except ValueError:
                return float("nan")
        if label == "final":
            return 567.0
        return float("nan")

    line_series_a = [
        (row["label"], checkpoint_x(row["label"]), row["no_thinking"])
        for row in rows
    ]
    line_series_b = [
        (row["label"], checkpoint_x(row["label"]), row["thinking"])
        for row in rows
    ]

    scatter_rows = [(row["label"], row["no_thinking"], row["thinking"]) for row in rows]

    table_rows = []
    for row in rows:
        diff_class = "up" if row["delta"] >= 0 else "down"
        table_rows.append(
            f"""
            <tr>
              <td><span class="tag" style="background:{row['stage']}">{_escape(row['label'])}</span></td>
              <td>{row['no_thinking']:.2f}%</td>
              <td>{row['thinking']:.2f}%</td>
              <td class="delta {diff_class}">{row['delta']:+.2f} pts</td>
              <td>{row['correct_a']}/{row['total']}</td>
              <td>{row['correct_b']}/{row['total']}</td>
            </tr>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Comparaison négative fine-tuning</title>
  <style>
    :root {{
      --bg: #08101d;
      --panel: rgba(15, 23, 42, 0.82);
      --panel-2: rgba(15, 23, 42, 0.94);
      --text: #e5e7eb;
      --muted: #94a3b8;
      --border: #26324f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(37, 99, 235, 0.28), transparent 34%),
        radial-gradient(circle at top right, rgba(239, 68, 68, 0.18), transparent 30%),
        linear-gradient(180deg, #050913 0, var(--bg) 56%, #050913 100%);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .wrap {{
      max-width: 1520px;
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
      max-width: 1160px;
      line-height: 1.55;
      margin-bottom: 24px;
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
    .tag {{
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      color: white;
    }}
    .delta.up {{ color: #86efac; }}
    .delta.down {{ color: #fca5a5; }}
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
      table {{
        display: block;
        overflow-x: auto;
      }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Comparaison des validations négatives</h1>
    <div class="subtitle">
      Le rapport compare <strong>{_escape(no_thinking_log.name)}</strong> et <strong>{_escape(thinking_log.name)}</strong> sur les mêmes checkpoints.
      Le premier a été obtenu sans thinking explicite pendant le fine-tuning, le second avec thinking fourni.
    </div>

    <div class="grid">
      <div class="card">
        <div class="k">Base sans thinking</div>
        <div class="v">{base_row['no_thinking']:.2f}%</div>
      </div>
      <div class="card">
        <div class="k">Base avec thinking</div>
        <div class="v">{base_row['thinking']:.2f}%</div>
      </div>
      <div class="card">
        <div class="k">Meilleur gain</div>
        <div class="v">{best_delta['label']} ({best_delta['delta']:+.2f} pts)</div>
      </div>
      <div class="card">
        <div class="k">Pire écart</div>
        <div class="v">{worst_delta['label']} ({worst_delta['delta']:+.2f} pts)</div>
      </div>
      <div class="card">
        <div class="k">Final sans / avec</div>
        <div class="v">{final_row['no_thinking']:.2f}% / {final_row['thinking']:.2f}%</div>
      </div>
      <div class="card">
        <div class="k">Meilleur absolu</div>
        <div class="v">{best_th['label']} ({best_th['thinking']:.2f}%)</div>
      </div>
    </div>

    <div class="columns">
      <div class="section">
        <h2>Courbes par checkpoint</h2>
        <p>Deux séries sur la même échelle: bleu sans thinking, rouge avec thinking. Le tracé permet de voir immédiatement les ruptures de comportement selon les checkpoints.</p>
        <div class="svg-wrap">
          {_render_line_chart(line_series_a, line_series_b)}
        </div>
      </div>

      <div class="section">
        <h2>Projection 2D</h2>
        <p>Chaque point compare directement les deux versions sur un checkpoint donné. La diagonale matérialise l'égalité parfaite entre les deux runs.</p>
        <div class="svg-wrap">
          {_render_scatter(scatter_rows)}
        </div>
      </div>
    </div>

    <div class="section">
      <h2>Tableau récapitulatif</h2>
      <p>Les deltas sont exprimés en points d'exactitude négative, calculés comme « avec thinking - sans thinking ».</p>
      <table>
        <thead>
          <tr>
            <th>Modèle</th>
            <th>Sans thinking</th>
            <th>Avec thinking</th>
            <th>Delta</th>
            <th>Correct sans</th>
            <th>Correct avec</th>
          </tr>
        </thead>
        <tbody>
          {''.join(table_rows)}
        </tbody>
      </table>
      <div class="footer">
        Valeurs extraites de {_escape(no_thinking_log.name)} et {_escape(thinking_log.name)}.
      </div>
    </div>
  </div>
</body>
</html>
"""
    return html_doc


def main():
    parser = argparse.ArgumentParser(
        description="Generate a comparison report from two negative validation logs."
    )
    parser.add_argument(
        "--no-thinking-log",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-no-thinking-negative.log"),
    )
    parser.add_argument(
        "--thinking-log",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-thinking-negative.log"),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("results-gpt-negative-comparison.html"),
    )
    args = parser.parse_args()

    if not args.no_thinking_log.exists():
        raise SystemExit(f"Missing log: {args.no_thinking_log}")
    if not args.thinking_log.exists():
        raise SystemExit(f"Missing log: {args.thinking_log}")

    html_doc = _build_html(args.no_thinking_log, args.thinking_log, args.output.name)
    args.output.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
