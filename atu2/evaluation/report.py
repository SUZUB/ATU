"""One-page run report (FR-18): cost-sweep tables, gate PASS or FAIL with reasons, the gate hash,
and equity curves as inline SVG (no plotting dependency). Written as Markdown and HTML.

Inputs are plain data (the run's results.json and gate.json content, and the net daily
returns at the central cost per configuration), so the report needs no backtest objects.
"""

import html
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

SVG_W, SVG_H, PAD = 640, 220, 30
COLOURS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#17becf")


def _fmt(x: Any, pct: bool = False) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not np.isfinite(v):
        return "inf" if v > 0 else "-inf" if v < 0 else "nan"
    return f"{v:.1%}" if pct else f"{v:.2f}"


def sweep_table(results: Mapping[str, Any], keys: list[str], levels: list[float], central_bps: float) -> str:
    """Markdown table: net Sharpe per configuration and cost level, plus turnover and break-even."""
    head = (
        "| configuration | "
        + " | ".join(f"{b:g} bps" for b in levels)
        + " | ann. return @central | max DD | turnover/day | break-even bps |"
    )
    sep = "|" + "---|" * (len(levels) + 5)
    rows = [head, sep]
    for k in keys:
        sw = results[k]["sweep"]
        central = sw[f"{central_bps:g}"]
        cells = [_fmt(sw[f"{b:g}"]["sharpe"]) for b in levels]
        rows.append(
            f"| {k} | " + " | ".join(cells) + f" | {_fmt(central['ann_return'], True)} | "
            f"{_fmt(central['max_drawdown'], True)} | {_fmt(central['turnover'])} | {_fmt(central['breakeven_bps'])} |"
        )
    return "\n".join(rows)


def exposure_table(results: Mapping[str, Any], keys: list[str]) -> str:
    """Markdown table: gross exposure (mean, 95th percentile, max) and net Sharpe without borrow."""
    rows = [
        "| configuration | gross mean | gross p95 | gross max | net Sharpe @central, no borrow |",
        "|---|---|---|---|---|",
    ]
    for k in keys:
        r = results[k]
        g = r["gross_exposure"]
        rows.append(
            f"| {k} | {_fmt(g['mean'])} | {_fmt(g['p95'])} | {_fmt(g['max'])} | "
            f"{_fmt(r['net_sharpe_at_central_without_borrow'])} |"
        )
    return "\n".join(rows)


def gate_table(gates: Mapping[str, Any]) -> str:
    """Markdown table of gate verdicts and the first failing reason."""
    rows = ["| configuration | verdict | failed checks |", "|---|---|---|"]
    for k, g in gates.items():
        rows.append(f"| {k} | **{g['verdict']}** | {'; '.join(g['reasons']) or '-'} |")
    return "\n".join(rows)


def equity_svg(curves: Mapping[str, pd.Series], title: str) -> str:
    """Inline SVG line chart of compounded equity (start 1.0) for each series."""
    if not curves:
        return ""
    eq = {k: (1.0 + s.fillna(0.0)).cumprod() for k, s in curves.items()}
    lo = min(float(v.min()) for v in eq.values())
    hi = max(float(v.max()) for v in eq.values())
    span = hi - lo if hi > lo else 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{SVG_W}" height="{SVG_H + 20 * len(eq)}">']
    parts.append(f'<text x="{PAD}" y="16" font-size="13">{html.escape(title)}</text>')
    for i, (k, v) in enumerate(eq.items()):
        n = max(len(v) - 1, 1)
        pts = " ".join(
            f"{PAD + j / n * (SVG_W - 2 * PAD):.1f},{SVG_H - PAD - (float(y) - lo) / span * (SVG_H - 2 * PAD):.1f}"
            for j, y in enumerate(v.to_numpy())
        )
        c = COLOURS[i % len(COLOURS)]
        parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.2" points="{pts}"/>')
        parts.append(f'<text x="{PAD}" y="{SVG_H + 14 + 20 * i}" font-size="12" fill="{c}">{html.escape(k)}</text>')
    parts.append(
        f'<text x="{SVG_W - PAD}" y="{SVG_H - 8}" font-size="10" text-anchor="end">'
        f"min {lo:.2f} / max {hi:.2f} (equity, start 1.0)</text></svg>"
    )
    return "".join(parts)


def render(
    results: Mapping[str, Any],
    gates: Mapping[str, Any] | None,
    curves: Mapping[str, pd.Series],
    main_keys: list[str],
    comparison_keys: list[str],
    *,
    variant_keys: list[str] | None = None,
) -> tuple[str, str]:
    """(markdown, html) of the one-page report."""
    levels = [float(b) for b in results["cost_levels_bps"]]
    md = [
        f"# Run report {results['run_id']} ({results['experiment']})",
        "",
        f"Prices {results['first_price_date']} to {results['last_price_date']}, {len(results['tickers'])} assets, "
        f"data hash `{results['data_hash'][:16]}`. Trials in registry: {results['trial_count']}. "
        f"Central cost {results['central_cost_bps']:g} bps one-way.",
        "",
        "## Net Sharpe by cost (main timing)",
        sweep_table(results["results"], main_keys, levels, results["central_cost_bps"]),
    ]
    md += ["", "## Gross exposure and borrow", exposure_table(results["results"], main_keys)]
    if variant_keys:
        central = results["central_cost_bps"]
        md += ["", "## Variant without the portfolio gross cap"]
        md += [sweep_table(results["results"], variant_keys, levels, central), ""]
        md += [exposure_table(results["results"], variant_keys)]
    if comparison_keys:
        md += [
            "",
            "## Timing comparison (close-to-close, for reference only)",
            sweep_table(results["results"], comparison_keys, levels, results["central_cost_bps"]),
        ]
    if gates is not None:
        md += [
            "",
            f"## Gate (configs/gate.yaml, hash `{gates['gate_hash']}`)",
            f"Trial count used by the deflated Sharpe: {gates['trial_count']}.",
            "",
            gate_table(gates["gates"]),
        ]
    else:
        md += ["", "## Gate", "Not evaluated yet: run `atu2 evaluate --run <id>`."]
    markdown = "\n".join(md) + "\n"
    svg = equity_svg({k: curves[k] for k in main_keys if k in curves}, "Net equity at the central cost")
    page = (
        "<!doctype html><html><head><meta charset='utf-8'><title>ATU 2 run report</title>"
        "<style>body{font-family:sans-serif;max-width:980px;margin:2em auto}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:3px 6px;font-size:13px}</style></head><body>"
        f"<pre style='white-space:pre-wrap'>{html.escape(markdown)}</pre>{svg}</body></html>"
    )
    return markdown, page


_STYLE = (
    "body{font-family:sans-serif;max-width:1100px;margin:2em auto;line-height:1.4}"
    "table{border-collapse:collapse;margin:.6em 0}td,th{border:1px solid #ccc;padding:3px 6px;font-size:13px}"
    "th{background:#f3f3f3}code{background:#f3f3f3;padding:0 3px}"
)


def _inline(text: str) -> str:
    """Escaped text with `code` and **bold** spans."""
    out = html.escape(text)
    parts = out.split("`")
    out = "".join(f"<code>{x}</code>" if i % 2 else x for i, x in enumerate(parts)) if len(parts) % 2 else out
    parts = out.split("**")
    return "".join(f"<b>{x}</b>" if i % 2 else x for i, x in enumerate(parts)) if len(parts) % 2 else out


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown_page(markdown: str, title: str) -> str:
    """
    A standalone HTML page from the report Markdown subset (headings, pipe tables, '- ' lists,
    paragraphs). Every text is escaped, so nothing in a report can inject markup.
    """
    lines = markdown.splitlines()
    body: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 6)
            body.append(f"<h{level}>{_inline(line[level:].strip())}</h{level}>")
        elif line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= {"-", ":"}:
            rows = [f"<tr>{''.join(f'<th>{_inline(c)}</th>' for c in _cells(line))}</tr>"]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(f"<tr>{''.join(f'<td>{_inline(c)}</td>' for c in _cells(lines[i]))}</tr>")
                i += 1
            body.append("<table>" + "".join(rows) + "</table>")
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_inline(lines[i][2:])}</li>")
                i += 1
            body.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            body.append(f"<p>{_inline(line)}</p>")
        i += 1
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
        f"<style>{_STYLE}</style></head><body>{''.join(body)}</body></html>"
    )
