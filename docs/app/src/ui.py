"""Look & feel for Persona Lens: tokens (light + dark), CSS, HTML pieces and a shared Plotly style."""
from html import escape

import plotly.graph_objects as go
import streamlit as st

FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace"
DISPLAY = "'Syne', Inter, system-ui, sans-serif"

# Categorical slots validated for colour-blind separation (adjacent pairs, both modes). Max 8 clusters.
TOKENS = {
    "light": dict(
        card="#ffffff", border="rgba(6,25,20,0.10)", border_solid="#dfe7e3", text1="#06140f", text2="#3f524b",
        muted="#7d8f88", grid="#e9efec", axis="#c2cec9", brand="#0f9f6e", brand_text="#0b7a55",
        brand_soft="rgba(15,159,110,0.10)", gold="#b7791f", gold_soft="rgba(245,196,81,0.18)",
        series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"],
        seq=["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
        neutral="#c9d3cf", shadow="0 1px 2px rgba(6,20,15,0.04), 0 6px 20px rgba(6,20,15,0.05)",
    ),
    "dark": dict(
        card="#0f1d19", border="rgba(255,255,255,0.09)", border_solid="#21332d", text1="#eaf5f0", text2="#b9cbc4",
        muted="#7f948c", grid="#1d2e28", axis="#2f453d", brand="#3ee6a8", brand_text="#5ff0bb",
        brand_soft="rgba(62,230,168,0.12)", gold="#f5c451", gold_soft="rgba(245,196,81,0.12)",
        series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"],
        seq=["#184f95", "#1c5cab", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"],
        neutral="#2c3f38", shadow="0 1px 2px rgba(0,0,0,0.35)",
    ),
}


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def tokens() -> dict:
    return TOKENS[mode()]


def _md_html(html: str) -> None:
    """Markdown ends an HTML block at a blank line, so drop blank lines before injecting raw HTML/CSS."""
    st.markdown("\n".join(line for line in html.splitlines() if line.strip()), unsafe_allow_html=True)


def inject_css() -> None:
    t = tokens()
    _md_html(f"""
    <link href="https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=IBM+Plex+Mono:wght@500;600&display=swap" rel="stylesheet">
    <style>
    .block-container {{ padding-top: 2rem; max-width: 1260px; }}
    h1, h2, h3 {{ letter-spacing: -0.02em; }}
    .hero {{ position: relative; overflow: hidden; border-radius: 24px; border: 1px solid {t['border']};
             padding: 26px 30px 22px; margin-bottom: 16px; background: {t['card']}; box-shadow: {t['shadow']}; }}
    .hero::before {{ content: ""; position: absolute; inset: 0;
             background: radial-gradient(60% 120% at 100% 0%, {t['brand_soft']}, transparent 60%),
                         radial-gradient(40% 90% at 85% 100%, {t['gold_soft']}, transparent 70%); }}
    .hero svg.stars {{ position: absolute; right: 18px; top: 8px; width: 300px; height: 150px; opacity: .9; }}
    .hero .inner {{ position: relative; max-width: 66%; }}
    .hero .eyebrow {{ color: {t['brand_text']}; font-weight: 700; font-size: .76rem; letter-spacing: .1em; text-transform: uppercase; }}
    .hero h1 {{ font-family: {DISPLAY}; font-weight: 800; font-size: 2.35rem; line-height: 1.05; margin: 4px 0 6px; padding: 0;
               color: {t['text1']}; letter-spacing: -0.01em; }}
    .hero p {{ color: {t['text2']}; margin: 0 0 14px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .chip {{ display: inline-flex; gap: 6px; align-items: center; padding: 5px 11px; border-radius: 999px; font-size: .8rem;
            background: {t['card']}; border: 1px solid {t['border']}; color: {t['text2']}; }}
    .chip b {{ color: {t['text1']}; font-weight: 600; }}
    @media (max-width: 900px) {{ .hero .inner {{ max-width: 100%; }} .hero svg.stars {{ display: none; }} }}
    .insights {{ border-radius: 20px; padding: 18px 22px; margin: 4px 0 16px; border: 1px solid {t['border']};
                background: linear-gradient(135deg, {t['brand_soft']}, transparent 70%), {t['card']}; box-shadow: {t['shadow']}; }}
    .insights .tag {{ font-size: .74rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: {t['brand_text']}; }}
    .insights ul {{ margin: 8px 0 0; padding-left: 0; list-style: none; }}
    .insights li {{ padding: 6px 0 6px 28px; position: relative; color: {t['text2']}; }}
    .insights li::before {{ content: "◆"; position: absolute; left: 4px; top: 6px; color: {t['brand']}; font-size: .8rem; }}
    .insights li b {{ color: {t['text1']}; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 4px 0 16px; }}
    @media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
    .kpi {{ background: {t['card']}; border: 1px solid {t['border']}; border-radius: 16px; padding: 14px 16px; box-shadow: {t['shadow']}; min-width: 0; }}
    .kpi.accent {{ border-color: {t['brand']}; box-shadow: 0 0 0 1px {t['brand']} inset, {t['shadow']}; }}
    .kpi .label {{ color: {t['muted']}; font-size: .72rem; font-weight: 600; letter-spacing: .07em; text-transform: uppercase; }}
    .kpi .value {{ font-family: {MONO}; color: {t['text1']}; font-size: 1.65rem; font-weight: 600; margin-top: 4px; line-height: 1.15;
                  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .kpi .sub {{ color: {t['text2']}; font-size: .82rem; margin-top: 3px; }}
    .section {{ display: flex; align-items: baseline; gap: 8px; margin: 2px 0 6px; flex-wrap: wrap; }}
    .section .t {{ font-weight: 700; font-size: 1.02rem; color: {t['text1']}; }}
    .section .d {{ color: {t['muted']}; font-size: .85rem; }}
    /* RFM map: 5x5 grid of R x F cells, coloured by segment */
    .rfmgrid {{ display: grid; grid-template-columns: 34px repeat(5, minmax(0, 1fr)); gap: 4px; font-size: .78rem; }}
    .rfmgrid .ax {{ display: grid; place-items: center; color: {t['muted']}; font-family: {MONO}; }}
    .rfmgrid .cell {{ border-radius: 10px; padding: 8px 8px 7px; min-height: 64px; display: flex; flex-direction: column;
                     justify-content: space-between; border: 1px solid {t['border']}; color: {t['text1']}; }}
    .rfmgrid .cell .s {{ font-weight: 700; font-size: .72rem; line-height: 1.15; }}
    .rfmgrid .cell .n {{ font-family: {MONO}; font-size: .95rem; font-weight: 600; }}
    .rfmgrid .cell.sel {{ outline: 2px solid {t['text1']}; outline-offset: -1px; }}
    .axis-title {{ color: {t['muted']}; font-size: .78rem; margin-top: 6px; text-align: center; }}
    .play {{ border-radius: 18px; padding: 18px 20px; border: 1px solid {t['border']}; background: {t['card']}; box-shadow: {t['shadow']}; }}
    .play h4 {{ font-family: {DISPLAY}; font-size: 1.35rem; margin: 0 0 4px; padding: 0; color: {t['text1']}; }}
    .play .desc {{ color: {t['text2']}; margin-bottom: 12px; }}
    .play .row {{ display: flex; justify-content: space-between; gap: 12px; border-top: 1px solid {t['border']}; padding: 8px 0; font-size: .9rem; color: {t['text2']}; }}
    .play .row b {{ color: {t['text1']}; text-align: right; }}
    .play .do {{ margin-top: 10px; padding: 12px 14px; border-radius: 12px; background: {t['brand_soft']}; color: {t['text1']}; }}
    .pgrid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; margin: 4px 0 16px; }}
    .pcard {{ position: relative; border-radius: 18px; padding: 16px 18px 14px; border: 1px solid {t['border']}; background: {t['card']};
             box-shadow: {t['shadow']}; overflow: hidden; }}
    .pcard::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--c); }}
    .pcard .top {{ display: flex; align-items: center; gap: 8px; }}
    .pcard .dot {{ width: 10px; height: 10px; border-radius: 50%; background: var(--c); }}
    .pcard .nm {{ font-weight: 800; color: {t['text1']}; }}
    .pcard .sz {{ margin-left: auto; font-family: {MONO}; font-size: .8rem; color: {t['muted']}; }}
    .pcard .desc {{ color: {t['text2']}; font-size: .86rem; margin: 6px 0 8px; }}
    .pcard .bar {{ height: 6px; border-radius: 99px; background: {t['grid']}; overflow: hidden; margin: 2px 0 4px; }}
    .pcard .bar i {{ display: block; height: 100%; background: var(--c); border-radius: 99px; }}
    .pcard .lbl {{ display: flex; justify-content: space-between; font-size: .76rem; color: {t['muted']}; }}
    .pcard .act {{ margin-top: 10px; font-size: .86rem; color: {t['text1']}; padding: 10px 12px; border-radius: 12px; background: {t['brand_soft']}; }}
    .brand {{ display: flex; align-items: center; gap: 10px; margin: -6px 0 8px; }}
    .brand .n {{ font-family: {DISPLAY}; font-weight: 800; font-size: 1.15rem; color: {t['text1']}; line-height: 1.05; }}
    .brand .s {{ font-size: .74rem; color: {t['muted']}; }}
    div[data-testid="stTabs"] button[role="tab"] p {{ font-size: .93rem; font-weight: 600; }}
    </style>""")


STARS = """<svg class="stars" viewBox="0 0 300 150" aria-hidden="true">{lines}{dots}</svg>"""


def _constellation(t: dict) -> str:
    pts = [(40, 40), (78, 62), (60, 104), (128, 30), (170, 70), (150, 118), (220, 44), (262, 86), (238, 128)]
    groups = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
    cols = [t["series"][0], t["series"][1], t["series"][2]]
    lines = "".join(f'<polyline points="{" ".join(f"{pts[i][0]},{pts[i][1]}" for i in g)}" fill="none" '
                    f'stroke="{c}" stroke-opacity=".45" stroke-width="1.5"/>' for g, c in zip(groups, cols))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="{5 if i % 3 == 1 else 3.5}" fill="{cols[i // 3]}"/>'
                   for i, (x, y) in enumerate(pts))
    return STARS.format(lines=lines, dots=dots)


def brand() -> None:
    t = tokens()
    c = t["series"]
    _md_html(f'<div class="brand"><svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">'
             f'<rect width="34" height="34" rx="10" fill="{t["brand_soft"]}"/>'
             f'<circle cx="10" cy="12" r="3.2" fill="{c[0]}"/><circle cx="22" cy="9" r="2.6" fill="{c[1]}"/>'
             f'<circle cx="24" cy="23" r="3.6" fill="{c[2]}"/><circle cx="12" cy="24" r="2.4" fill="{t["gold"]}"/></svg>'
             '<div><div class="n">Persona Lens</div><div class="s">Customer segmentation</div></div></div>')


def hero(eyebrow: str, title: str, text: str, chips: list[tuple[str, str]]) -> None:
    t = tokens()
    chip_html = "".join(f'<span class="chip">{escape(k)} <b>{escape(v)}</b></span>' for k, v in chips)
    _md_html(f'<div class="hero">{_constellation(t)}<div class="inner"><div class="eyebrow">{escape(eyebrow)}</div>'
             f'<h1>{escape(title)}</h1><p>{escape(text)}</p><div class="chips">{chip_html}</div></div></div>')


def insights(lines: list[str]) -> None:
    items = "".join(f"<li>{line}</li>" for line in lines)
    _md_html(f'<div class="insights"><div class="tag">What stands out</div><ul>{items}</ul></div>')


def kpi(label: str, value: str, sub: str = "", accent: bool = False) -> str:
    return (f'<div class="kpi{" accent" if accent else ""}"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div><div class="sub">{escape(sub)}</div></div>')


def kpi_row(cards: list[str]) -> None:
    _md_html(f'<div class="kpis">{"".join(cards)}</div>')


def section(title: str, desc: str = "") -> None:
    d = f'<span class="d">{escape(desc)}</span>' if desc else ""
    _md_html(f'<div class="section"><span class="t">{escape(title)}</span>{d}</div>')


def html(block: str) -> None:
    _md_html(block)


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig: go.Figure, height: int = 320, legend: bool = False) -> go.Figure:
    t = tokens()
    fig.update_layout(
        height=height, margin=dict(l=4, r=14, t=34 if legend else 8, b=4),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=t["text2"], size=13), title=None,
        hoverlabel=dict(bgcolor=t["card"], bordercolor=t["border_solid"], font=dict(family=FONT, color=t["text1"])),
        showlegend=legend, legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(color=t["text2"]), title=None),
        barcornerradius=4, bargap=0.3, bargroupgap=0.12,
    )
    axis = dict(automargin=True, gridcolor=t["grid"], linecolor=t["axis"], zeroline=False,
                tickfont=dict(color=t["muted"]), title=dict(font=dict(color=t["muted"])))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
