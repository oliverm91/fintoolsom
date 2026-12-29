"""Tablas estáticas para leer el ejemplo de xVA incluso con el kernel apagado."""

from html import escape


def number(x, decimals=0, *, signed=False):
    if round(float(x), decimals) == 0:
        x, signed = 0, False
    sign = "+" if signed else ""
    return f"{x:{sign},.{decimals}f}".translate(str.maketrans(",.", ".,"))


def table(headers, rows, *, total=False, left=1):
    """Tabla autocontenida, con encabezado fijo y desplazamiento horizontal."""

    def row_html(row, tag, style=""):
        cells = "".join(
            f'<{tag} style="text-align:{"left" if j < left else "right"}">{escape(str(value))}</{tag}>'
            for j, value in enumerate(row)
        )
        return f'<tr style="{style}">{cells}</tr>'

    rows = list(rows)
    body = "".join(
        row_html(
            row,
            "td",
            "background:#d5efe9;color:#12493f;font-weight:700"
            if total and i == len(rows) - 1
            else "background:#f0f5f9;color:#172f46"
            if i % 2
            else "background:white;color:#172f46",
        )
        for i, row in enumerate(rows)
    )
    return (
        '<div style="overflow:auto;max-height:470px;margin:6px 0 14px">'
        '<table style="width:100%;font:12px/1.6 system-ui;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse">'
        '<thead style="position:sticky;top:0;background:#193a54;color:white">'
        + row_html(headers, "th", "background:#193a54;color:white")
        + f"</thead><tbody>{body}</tbody></table></div>"
    )


def trades_table(trades, marks):
    def quote(t):
        if t.product.startswith(("Fwd", "NDF")):
            return number(t.quote, 2)
        if t.product.startswith("Basis"):
            return number(t.quote * 1e4, 2) + " pb"
        return number(t.quote * 100, 4) + " %"

    return table(
        [
            "ID",
            "Producto",
            "CSA",
            "Lado",
            "Vence",
            "Nocional",
            "Tasa / precio",
            "PV limpio · CLP",
        ],
        [
            (
                t.trade_id,
                t.product,
                "Sí" if t.with_csa else "No",
                t.side,
                t.maturity,
                f"{number(t.notional)} {t.unit}",
                quote(t),
                number(marks[t.trade_id], signed=True),
            )
            for t in trades
        ],
        left=4,
    )


def ledger(trades, marks, labels):
    blocks = []
    for client, label in labels.items():
        items = [t for t in trades if t.client == client]
        pv = sum(marks[t.trade_id] for t in items)
        blocks.append(
            '<details style="border-bottom:1px solid #aabac7;padding:6px 2px"'
            + (" open" if not blocks else "")
            + ">"
            + '<summary style="font-weight:600;cursor:pointer">'
            + escape(
                f"{client}  ·  {label}  |  {len(items)} operaciones  |  PV limpio {number(pv, signed=True)} CLP"
            )
            + "</summary>"
            + trades_table(items, marks)
            + "</details>"
        )
    return "".join(blocks)


def impacts(title, clean, result):
    """Barras centradas en cero. Cada bloque usa la escala de sus propios importes."""
    components = [
        ("CVA", "Crédito del cliente", -result.cva),
        ("DVA", "Crédito propio", result.dva),
        ("FVA", "Fondeo neto", result.fva),
        ("MVA", "Margen inicial", -result.mva),
        ("KVA", "Capital", -result.kva),
    ]
    scale = max(abs(v) for _, _, v in components) or 1
    bars = []
    for name, label, value in components:
        width = abs(value) * 49 / scale
        start, color = (50 - width, "#b54b2d") if value < 0 else (50, "#08776d")
        bars.append(
            '<div style="display:grid;grid-template-columns:46px 136px 1fr 154px;align-items:center;padding:5px 0">'
            f"<b>{name}</b><span>{label}</span>"
            '<div style="position:relative;height:20px;background:linear-gradient(90deg,#edf2f5 49.8%,#899caa 49.8% 50.2%,#edf2f5 50.2%)">'
            f'<div style="position:absolute;top:4px;height:12px;left:{start:.3f}%;width:{width:.3f}%;background:{color}"></div></div>'
            f'<b style="text-align:right;color:{color}">{number(value, signed=True)}</b></div>'
        )
    totals = [
        ("PV limpio", clean),
        ("xVA total", result.total),
        ("PV ajustado", clean + result.total),
    ]
    cards = "".join(
        f'<div><span style="color:#b8d6e5">{label}</span><br><b style="font-size:17px">{number(v, signed=True)}</b></div>'
        for label, v in totals
    )
    return (
        '<div style="overflow:auto;margin:10px 0"><div style="min-width:590px;max-width:920px;font:13px/1.45 system-ui;font-variant-numeric:tabular-nums;color:#183a52;background:white;border:1px solid #d1dfe7">'
        f'<div style="padding:13px 16px;font-weight:700">{escape(title)} · Impacto en CLP</div>'
        f'<div style="display:flex;justify-content:space-between;background:#193a54;color:white;padding:12px 16px">{cards}</div>'
        f'<div style="padding:10px 16px">{"".join(bars)}'
        f'<div style="border-top:1px solid #d1dfe7;padding-top:8px">FVA = FBA − FCA &nbsp; · &nbsp; Beneficio {number(result.fba)} &nbsp; · &nbsp; Costo {number(result.fca)}</div>'
        "</div></div></div>"
    )
