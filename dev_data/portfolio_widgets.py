"""Interactive views for portfolio_valuation.ipynb. Keep widget state local to each view."""

from functools import lru_cache
from html import escape
from math import fsum

import ipywidgets as w
import numpy as np
from dateutil.relativedelta import relativedelta

from fintoolsom.risk import XVACalculator

TEAL, BLUE, ORANGE = "#0d8278", "#2563eb", "#cc6235"


def _panel(render, **controls):
    """Redraw only this panel and restore its initial settings in one step."""
    result = w.HTML(layout=w.Layout(width="100%"))
    reset = w.Button(description="Reset", icon="undo", layout=w.Layout(width="100px"))
    initial = {key: control.value for key, control in controls.items()}

    def update(change=None):
        if not reset.disabled:
            result.value = render(**{k: c.value for k, c in controls.items()})

    def restore(_):
        reset.disabled = True
        try:
            for key, control in controls.items():
                control.value = initial[key]
        finally:
            reset.disabled = False
        update()

    reset.on_click(restore)
    for control in controls.values():
        control.style.description_width = "initial"
        control.observe(update, names="value")
    update()
    bar = w.HBox([*controls.values(), reset], layout=w.Layout(flex_flow="row wrap"))
    return w.VBox([bar, result], layout=w.Layout(width="100%"))


def _metrics(**items):
    cards = "".join(
        f"<div><small>{escape(label)}</small><br><b>{escape(value)}</b></div>"
        for label, value in items.items()
    )
    return f'<div style="display:flex;flex-wrap:wrap;gap:8px 28px;margin:12px 0;font-variant-numeric:tabular-nums">{cards}</div>'


def _table(headers, rows):
    def row(tag, values):
        cells = "".join(
            f'<{tag} style="text-align:{"right" if i else "left"};padding:5px 8px">{escape(str(v))}</{tag}>'
            for i, v in enumerate(values)
        )
        return f"<tr>{cells}</tr>"

    return (
        '<div style="overflow:auto;max-height:345px"><table style="width:100%;white-space:nowrap;font-variant-numeric:tabular-nums">'
        f"<thead>{row('th', headers)}</thead><tbody>"
        + "".join(row("td", values) for values in rows)
        + "</tbody></table></div>"
    )


def _chart(dates, lines, fmt, bands=(), cursor=None):
    """Render levels on calendar time with optional pointwise quantile envelopes."""
    series = [values for _, _, values in lines] + [
        v for _, lo, hi in bands for v in (lo, hi)
    ]
    low, high = np.min(series), np.max(series)
    pad = (high - low) * 0.06 or max(abs(high) * 0.01, 0.001)
    low, high = low - pad, high + pad
    days = np.array([(d - dates[0]).days for d in dates])
    xs = 95 + 695 * days / max(1, days[-1])

    def y(value):
        return 206 - 188 * (value - low) / (high - low)

    def points(values, reverse=False):
        coords = [
            f"{a:.1f},{b:.1f}" for a, b in zip(xs, y(np.asarray(values)), strict=True)
        ]
        return " ".join(reversed(coords) if reverse else coords)

    legend = " &nbsp; ".join(
        f'<span style="color:{color}">━</span> {escape(name)}'
        for name, color, _ in lines
    )
    svg = [
        f'{legend}<svg width="100%" viewBox="0 0 850 240" fill="currentColor" font-size="12" role="img" aria-label="{escape(lines[0][0])}">'
    ]
    for value in np.linspace(low, high, 5):
        svg.append(
            f'<path d="M95 {y(value)}h695" stroke="currentColor" opacity=".15"/>'
            f'<text x="86" y="{y(value) + 4}" text-anchor="end">{format(value, fmt)}</text>'
        )
    for i in np.linspace(0, len(dates) - 1, min(len(dates), 5), dtype=int):
        svg.append(f'<text x="{xs[i]}" y="228" text-anchor="middle">{dates[i]}</text>')
    for color, lo, hi in bands:
        svg.append(
            f'<polygon points="{points(lo)} {points(hi, True)}" fill="{color}" opacity=".16"/>'
        )
    for _, color, values in lines:
        svg.append(
            f'<polyline points="{points(values)}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
    if cursor is not None:
        svg.append(
            f'<path d="M{xs[cursor]} 18v188" stroke="currentColor" stroke-dasharray="3 3"/>'
        )
        for _, color, values in lines:
            svg.append(
                f'<circle cx="{xs[cursor]}" cy="{y(values[cursor])}" r="4" fill="{color}"/>'
            )
    return "".join(svg) + "</svg>"


def history_panel(observations):
    fields = {
        "USDCLP": "usdclp",
        "UFCLP": "uf",
        "TPM": "tpm",
        "SOFR": "sofr",
        "ICP swap 2Y": "spc_clp_2y",
        "ICP swap 5Y": "spc_clp_5y",
    }

    def render(series, months):
        field = fields[series]
        dates = sorted(
            d for d, row in observations.items() if row[field] not in (None, "")
        )
        if months:
            start = dates[-1] - relativedelta(months=months)
            dates = [d for d in dates if d >= start]
        values = np.array([float(observations[d][field]) for d in dates])
        is_rate = field not in ("usdclp", "uf")
        fmt = ".3%" if is_rate else ",.2f"
        change = (
            f"{(values[-1] - values[0]) * 1e4:+,.1f} bp"
            if is_rate
            else f"{values[-1] / values[0] - 1:+.2%}"
        )
        return _metrics(
            **{
                str(dates[0]): format(values[0], fmt),
                str(dates[-1]): format(values[-1], fmt),
                "Change": change,
                "Observations": f"{len(dates):,}",
            }
        ) + _chart(dates, [(series, TEAL, values)], fmt)

    return _panel(
        render,
        series=w.Dropdown(description="Series", options=list(fields)),
        months=w.Dropdown(
            description="Window",
            options={"3 months": 3, "1 year": 12, "3 years": 36, "All dates": 0},
            value=0,
        ),
    )


def positions_panel(details, labels):
    order = {
        "Largest absolute MTM": lambda r: -abs(r["mtm_clp"]),
        "Largest gains": lambda r: -r["mtm_clp"],
        "Largest losses": lambda r: r["mtm_clp"],
        "Earliest maturity": lambda r: r["maturity"],
    }

    def render(product, side, query, sort):
        rows = [
            r
            for r in details
            if (not product or r["product"] == product)
            and (not side or r["side"] == side)
            and query.strip().casefold() in r["trade_id"].casefold()
        ]
        if not rows:
            return "<p>No matching trades. Change the filters or reset the view.</p>"
        rows.sort(key=order[sort])
        marks = [r["mtm_clp"] for r in rows]
        return _metrics(
            **{
                "Positions": str(len(rows)),
                "Net MTM · CLP": f"{fsum(marks):+,.0f}",
                "Positive · CLP": f"{fsum(x for x in marks if x > 0):+,.0f}",
                "Negative · CLP": f"{fsum(x for x in marks if x < 0):+,.0f}",
            }
        ) + _table(
            ("Trade", "Product", "Side", "Maturity", "First notional", "MTM · CLP"),
            [
                (
                    r["trade_id"],
                    labels[r["product"]],
                    r["side"],
                    r["maturity"],
                    f"{float(r['notional']):,.0f} {r['unit']}",
                    f"{r['mtm_clp']:+,.0f}",
                )
                for r in rows
            ],
        )

    return _panel(
        render,
        product=w.Dropdown(
            description="Product",
            options={"All products": "", **{v: k for k, v in labels.items()}},
        ),
        side=w.Dropdown(
            description="Side",
            options=[
                ("All sides", ""),
                *((s, s) for s in sorted({r["side"] for r in details})),
            ],
        ),
        query=w.Text(description="Trade ID", placeholder="Search by ID…"),
        sort=w.Dropdown(description="Order", options=list(order)),
    )


def stress_panel(reprice, labels, subtotals):
    def render(**shocks):
        stressed = reprice(**shocks) if any(shocks.values()) else subtotals
        base, total = fsum(subtotals.values()), fsum(stressed.values())
        return _metrics(
            **{
                "Base MTM · CLP": f"{base:+,.0f}",
                "Stressed MTM · CLP": f"{total:+,.0f}",
                "P&L · CLP": f"{total - base:+,.0f}",
            }
        ) + _table(
            ("Product", "Base · CLP", "Stressed · CLP", "P&L · CLP"),
            [
                (
                    label,
                    f"{subtotals[k]:+,.0f}",
                    f"{stressed[k]:+,.0f}",
                    f"{stressed[k] - subtotals[k]:+,.0f}",
                )
                for k, label in labels.items()
            ],
        )

    def shift(label):
        return w.IntSlider(
            description=label + " (bp)",
            min=-300,
            max=300,
            step=5,
            continuous_update=False,
        )

    return _panel(
        render,
        icp=shift("ICP"),
        sofr=shift("SOFR"),
        basis=shift("USD basis"),
        inflation=shift("Inflation"),
        fx=w.IntSlider(
            description="USDCLP (%)", min=-30, max=30, continuous_update=False
        ),
    )


def paths_panel(series, as_of):
    """Each series supplies dates, deterministic levels, Q paths, unit and divisor."""
    variable = w.Dropdown(description="Series", options=list(series))
    band = w.Dropdown(
        description="Central range",
        options=["50%", "80%", "90%", "95%", "99%"],
        value="90%",
    )
    horizon = w.SelectionSlider(
        description="Date",
        options=series[variable.value][0],
        continuous_update=False,
        layout=w.Layout(width="420px"),
    )
    path = w.IntSlider(
        description="Path (0 hides)",
        min=0,
        max=series[variable.value][2]["Market"].shape[1],
        continuous_update=False,
        layout=w.Layout(width="360px"),
    )

    def change_grid(change=None):
        dates, _, paths, _, _ = series[variable.value]
        target = horizon.value if change else as_of + relativedelta(years=1)
        if tuple(dates) != tuple(horizon.options):
            horizon.options = dates
        horizon.value = min(dates, key=lambda d: abs((d - target).days))
        path.max = paths["Market"].shape[1]

    change_grid()
    variable.observe(change_grid, names="value")

    @lru_cache(maxsize=8)
    def summaries(variable, band):
        _, _, paths, _, divisor = series[variable]
        tail = (100 - float(band[:-1])) / 2
        stats = {}
        for label, sample in paths.items():
            lower, upper = np.percentile(sample, [tail, 100 - tail], axis=1) / divisor
            stats[label] = (sample.mean(axis=1) / divisor, lower, upper)
        return tail, stats

    def render(variable, band, horizon, path):
        dates, deterministic, samples, unit, divisor = series[variable]
        forward = np.asarray(deterministic) / divisor
        tail, stats = summaries(variable, band)
        fmt = ".3%" if unit == "Rate" else ",.2f"
        index = dates.index(horizon)
        lines, bands, rows = [], [], []
        for label, (mean, lo, hi) in stats.items():
            color = TEAL if label == "Market" else BLUE
            lines.append((label + " mean", color, mean))
            bands.append((color, lo, hi))
            values = [mean[index], lo[index], hi[index], mean[index] - forward[index]]
            if path:
                trajectory = samples[label][:, path - 1] / divisor
                lines.append(
                    (
                        f"{label} #{path}",
                        "#9b51b4" if label == "Market" else "#b68415",
                        trajectory,
                    )
                )
                values.append(trajectory[index])
            rows.append([label, *(format(v, fmt) for v in values)])
        lines.append(("Deterministic", ORANGE, forward))
        headers = [
            "Calibration",
            "Q mean",
            f"P{tail:g}",
            f"P{100 - tail:g}",
            "Mean − det.",
        ]
        if path:
            headers.append(f"Path #{path}")
        return (
            _metrics(
                **{
                    "Horizon": str(horizon),
                    "Unit": unit,
                    "Deterministic": format(forward[index], fmt),
                    "Q paths": f"{samples['Market'].shape[1]:,}",
                }
            )
            + _chart(dates, lines, fmt, bands, cursor=index)
            + _table(headers, rows)
        )

    return _panel(render, variable=variable, band=band, horizon=horizon, path=path)


def credit_panel(transitions, profile, clean_mtm, own_rating, cpty_rating, recovery):
    """Rebuild the two P curves while keeping the Q exposure sample fixed."""
    ratings = list(transitions.scale.states[:-1])
    ratings.insert(ratings.index("AA") + 1, "AA-")

    def curve(rating, rr):
        state = {"AA": 2 / 3, "A": 1 / 3} if rating == "AA-" else rating
        return transitions.survival_curve(
            profile.dates[0], state, recovery_rate=rr / 100
        )

    def recovery_slider(label):
        return w.IntSlider(
            description=label,
            min=0,
            max=95,
            step=5,
            value=round(100 * recovery),
            continuous_update=False,
        )

    def render(own, cpty, own_rr, cpty_rr):
        bank, client = curve(own, own_rr), curve(cpty, cpty_rr)
        xva = XVACalculator.calculate(profile, client, bank, allow_mixed=True)
        maturity = profile.dates[-1]
        own_pd, client_pd = bank.get_pd([maturity])[0], client.get_pd([maturity])[0]
        return _metrics(
            **{
                "Clean MTM · CLP": f"{clean_mtm:+,.0f}",
                "Maturity": str(maturity),
                "Own cumulative PD": f"{own_pd:.3%}",
                "Counterparty cumulative PD": f"{client_pd:.3%}",
            }
        ) + _table(
            ("CLP", "−CVA", "+DVA", "DVA − CVA", "Adjusted MTM"),
            [
                (
                    label,
                    f"{-cva:+,.0f}",
                    f"{dva:+,.0f}",
                    f"{dva - cva:+,.0f}",
                    f"{clean_mtm + dva - cva:+,.0f}",
                )
                for label, cva, dva in [
                    ("Unilateral", xva.unilateral_cva, xva.unilateral_dva),
                    ("Bilateral", xva.cva, xva.dva),
                ]
            ],
        )

    return _panel(
        render,
        own=w.Dropdown(description="Own rating", options=ratings, value=own_rating),
        cpty=w.Dropdown(description="Counterparty", options=ratings, value=cpty_rating),
        own_rr=recovery_slider("Own RR (%)"),
        cpty_rr=recovery_slider("Cpty RR (%)"),
    )
