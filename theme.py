"""Visual identity for the dashboard: midnight navy, antique gold, serif display type."""
import altair as alt
import streamlit as st

NAVY, PANEL, GOLD = "#0A0F24", "#111936", "#F0C14B"
CORAL, TEAL, VIOLET = "#FF7A8A", "#37D0C2", "#7C5CFF"
CHAMPAGNE, IVORY, MUTED, STEEL = "#F2E6C2", "#EFE9DA", "#8F98B3", "#7C8CF8"

# Same colour for the same smoker status in every chart
SMOKER = alt.Scale(domain=["yes", "no", "unknown"], range=[CORAL, TEAL, "#566082"])

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=Manrope:wght@400;500;600&display=swap');

.stApp { background: radial-gradient(900px 520px at 90% -8%, rgba(124,92,255,.30), transparent 62%),
    radial-gradient(800px 520px at -6% 100%, rgba(55,208,194,.16), transparent 62%), #0A0F24; }
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button,
[data-testid="stMetricLabel"], [data-baseweb="select"] { font-family: 'Manrope', sans-serif; }
h1, h2, h3, .hero-title, .big-number, .stat-value, .brand {
    font-family: 'Cormorant Garamond', Georgia, serif !important; letter-spacing: .01em; }
h2, h3 { color: #F2E6C2; font-weight: 600; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }

[data-testid="stSidebar"] { background: linear-gradient(180deg, #1B1F55 0%, #0A0F24 100%);
    border-right: 1px solid rgba(240,193,75,.22); }
.brand { font-size: 1.9rem; color: #F0C14B; font-weight: 600; line-height: 1; margin-top: .4rem; }
.brand-sub { color: #8F98B3; font-size: .82rem; margin: .35rem 0 1.2rem; }
[data-testid="stSidebar"] hr { border-color: rgba(240,193,75,.22); }

.hero { padding: 2.4rem 0 2.2rem; border-bottom: 1px solid rgba(240,193,75,.28); margin-bottom: 1.8rem; }
.hero-title { font-size: clamp(2.3rem, 5vw, 3.9rem); line-height: 1.04; font-weight: 600;
    color: #F2E6C2; max-width: 17ch; }
.hero-sub { color: #B9C0D6; font-size: 1.05rem; line-height: 1.7; max-width: 62ch; margin-top: 1.1rem; }

.stat-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    border: 1px solid rgba(240,193,75,.28); border-radius: 4px; background: rgba(17,25,54,.7);
    margin: 1.2rem 0 1.6rem; }
.stat { padding: 1.1rem 1.3rem; border-left: 1px solid rgba(240,193,75,.2); }
.stat:first-child { border-left: none; }
.stat-value { font-size: 2.1rem; color: #F0C14B; font-weight: 600; line-height: 1.1; }
.stat-label { color: #8F98B3; font-size: .85rem; margin-top: .25rem; }

.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 2rem; margin-top: .6rem; }
.step { border-top: 2px solid #F0C14B; padding-top: .8rem; }
.step b { font-family: 'Cormorant Garamond', serif; font-size: 1.35rem; color: #F2E6C2; font-weight: 600; }
.step p { color: #B9C0D6; font-size: .95rem; line-height: 1.6; margin: .35rem 0 0; }

.note { border-left: 3px solid #F0C14B; background: rgba(17,25,54,.75); padding: 1rem 1.3rem;
    color: #D8DCEA; line-height: 1.65; border-radius: 0 6px 6px 0; margin: 1rem 0; }
.note b { color: #F2E6C2; }

.result { border: 1px solid rgba(240,193,75,.45); border-radius: 6px; padding: 1.8rem 2rem;
    background: linear-gradient(135deg, rgba(240,193,75,.13), rgba(17,25,54,.85) 60%); }
.result-label { color: #8F98B3; font-size: .9rem; }
.big-number { font-size: 3.8rem; color: #F2E6C2; font-weight: 600; line-height: 1.05; margin: .2rem 0 .5rem; }
.result-note { color: #B9C0D6; font-size: .92rem; }

.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid rgba(240,193,75,.2); }
.stTabs [data-baseweb="tab"] { padding: .5rem 0; color: #8F98B3; }
.stTabs [aria-selected="true"] { color: #F0C14B; }
[data-testid="stDataFrame"] { border: 1px solid rgba(240,193,75,.2); border-radius: 4px; }

.hero { border-bottom: none; padding-bottom: .6rem; margin-bottom: .4rem; }
.chart-title { font-family: 'Cormorant Garamond', serif; font-size: 1.25rem; color: #F2E6C2; margin: 2.6rem 0 -.4rem; }
.lb { border-top: 1px solid rgba(240,193,75,.28); margin-bottom: 1.8rem; }
.lb-row { display: grid; grid-template-columns: 1.6rem 9.5rem 1fr 5rem 6rem; align-items: center; gap: 1rem;
    padding: .75rem .2rem; border-bottom: 1px solid rgba(240,193,75,.14); color: #B9C0D6; }
.lb-rank { font-family: 'Cormorant Garamond', serif; font-size: 1.4rem; color: #8F98B3; }
.lb-name { color: #EFE9DA; font-weight: 500; }
.lb-bar { height: 7px; border-radius: 4px; background: #1D2745; display: block; }
.lb-fill { display: block; height: 100%; border-radius: 4px; background: #4A5390; }
.lb-val { font-family: 'Cormorant Garamond', serif; font-size: 1.4rem; color: #EFE9DA; text-align: right; }
.lb-r2 { font-size: .85rem; color: #8F98B3; text-align: right; }
.lb-best .lb-rank, .lb-best .lb-name, .lb-best .lb-val { color: #F0C14B; }
.lb-best .lb-fill { background: linear-gradient(90deg, #FF7A8A, #F0C14B); }
.stButton button[data-testid="stBaseButton-primary"] { color: #0A0F24; font-weight: 600; border: none; }
.stButton button[data-testid="stBaseButton-secondary"] { background: transparent; color: #F2E6C2;
    border: 1px solid rgba(240,193,75,.5); }
.stButton button[data-testid="stBaseButton-secondary"]:hover { border-color: #F0C14B; color: #F0C14B; }
@media (max-width: 700px) { .lb-row { grid-template-columns: 1.4rem 1fr 4.5rem; } .lb-bar, .lb-r2 { display: none; } }
"""


def inject():
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def polish(chart, height=330):
    """Apply the navy/gold look to an Altair chart."""
    return (chart.properties(height=height)
            .configure(background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#1D2745",
                            domainColor="#2A3558", tickColor="#2A3558",
                            labelFont="Manrope", titleFont="Manrope", titleFontWeight=500)
            .configure_legend(labelColor=IVORY, titleColor=MUTED, labelFont="Manrope",
                              titleFont="Manrope", orient="top"))


def show(chart, height=330):
    st.altair_chart(polish(chart, height), theme=None, width="stretch")


def stat_strip(items):
    cells = "".join(f'<div class="stat"><div class="stat-value">{v}</div>'
                    f'<div class="stat-label">{k}</div></div>' for k, v in items)
    st.markdown(f'<div class="stat-strip">{cells}</div>', unsafe_allow_html=True)


def note(html):
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)



def hero_art(smoker, non):
    """A subtle healthcare illustration blended into the dashboard background."""
    return """
    <svg viewBox="0 0 520 440" xmlns="http://www.w3.org/2000/svg"
         style="width:100%;height:auto;display:block;margin-top:0">

    <defs>
        <radialGradient id="artHalo">
            <stop offset="0%" stop-color="#7C5CFF" stop-opacity=".24"/>
            <stop offset="65%" stop-color="#7C5CFF" stop-opacity=".08"/>
            <stop offset="100%" stop-color="#7C5CFF" stop-opacity="0"/>
        </radialGradient>

        <linearGradient id="artGold" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#FFE6A0"/>
            <stop offset="50%" stop-color="#F0C14B"/>
            <stop offset="100%" stop-color="#C68B35"/>
        </linearGradient>

        <linearGradient id="artShield" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#29275B" stop-opacity=".75"/>
            <stop offset="100%" stop-color="#101832" stop-opacity=".35"/>
        </linearGradient>

        <filter id="artGlow" x="-60%" y="-60%" width="220%" height="220%">
            <feGaussianBlur stdDeviation="7" result="blur"/>
            <feMerge>
                <feMergeNode in="blur"/>
                <feMergeNode in="SourceGraphic"/>
            </feMerge>
        </filter>
    </defs>

    <!-- Soft atmospheric glow -->
    <ellipse cx="290" cy="210" rx="230" ry="205" fill="url(#artHalo)"/>

    <!-- Subtle background data bars -->
    <g fill="#7C5CFF" opacity=".13">
        <rect x="45" y="260" width="15" height="75" rx="4"/>
        <rect x="70" y="225" width="15" height="110" rx="4"/>
        <rect x="95" y="245" width="15" height="90" rx="4"/>
        <rect x="120" y="190" width="15" height="145" rx="4"/>
        <rect x="400" y="245" width="15" height="90" rx="4"/>
        <rect x="425" y="205" width="15" height="130" rx="4"/>
        <rect x="450" y="170" width="15" height="165" rx="4"/>
    </g>

    <!-- Decorative orbit lines -->
    <g fill="none" stroke="#8D82D8" stroke-width="1.2" opacity=".18">
        <ellipse cx="285" cy="205" rx="205" ry="170"/>
        <ellipse cx="285" cy="205" rx="175" ry="145"
                 transform="rotate(-25 285 205)"/>
    </g>

    <!-- Medical shield -->
    <path d="M285 48
             L405 96
             L405 205
             C405 280 352 328 285 360
             C218 328 165 280 165 205
             L165 96 Z"
          fill="url(#artShield)"
          stroke="url(#artGold)"
          stroke-width="4"
          filter="url(#artGlow)"/>

    <path d="M285 69
             L385 109
             L385 205
             C385 266 340 306 285 334
             C230 306 185 266 185 205
             L185 109 Z"
          fill="none" stroke="#F0C14B"
          stroke-opacity=".28" stroke-width="1.5"/>

    <!-- Medical cross -->
    <path d="M267 142 H303 V178 H339 V214 H303 V250 H267 V214 H231 V178 H267 Z"
          fill="url(#artGold)" opacity=".95"/>

    <!-- ECG heartbeat -->
    <path d="M25 225 H145 L178 225
             L204 185 L229 278
             L260 205 L282 225
             H495"
          fill="none"
          stroke="url(#artGold)"
          stroke-width="3.5"
          stroke-linecap="round"
          stroke-linejoin="round"
          filter="url(#artGlow)"/>

    <!-- Stethoscope -->
    <g fill="none" stroke-linecap="round" stroke-linejoin="round">
        <path d="M190 300
                 C190 365 225 390 285 390
                 C345 390 380 365 380 300"
              stroke="#8C91B8" stroke-width="10" opacity=".65"/>

        <path d="M190 300
                 C190 365 225 390 285 390
                 C345 390 380 365 380 300"
              stroke="url(#artGold)" stroke-width="3.5"/>

        <path d="M190 300 C165 300 155 280 155 260"
              stroke="#A7A9C7" stroke-width="8"/>

        <path d="M380 300 C405 300 415 280 415 260"
              stroke="#A7A9C7" stroke-width="8"/>
    </g>

    <!-- Stethoscope earpieces -->
    <circle cx="155" cy="255" r="13" fill="#182344"
            stroke="url(#artGold)" stroke-width="4"/>
    <circle cx="415" cy="255" r="13" fill="#182344"
            stroke="url(#artGold)" stroke-width="4"/>

    <!-- Chest piece -->
    <path d="M285 390 V402" stroke="url(#artGold)" stroke-width="5"/>
    <circle cx="285" cy="412" r="15" fill="#182344"
            stroke="url(#artGold)" stroke-width="4"/>
    <circle cx="285" cy="412" r="5" fill="#F0C14B"/>

    <!-- Small ambient particles -->
    <g fill="#F0C14B">
        <circle cx="100" cy="110" r="2.5" opacity=".65"/>
        <circle cx="440" cy="100" r="3" opacity=".7"/>
        <circle cx="460" cy="350" r="2" opacity=".5"/>
        <circle cx="90" cy="370" r="2" opacity=".5"/>
    </g>
    <circle cx="430" cy="150" r="3" fill="#7C5CFF" opacity=".7"/>
    <circle cx="120" cy="180" r="3" fill="#7C5CFF" opacity=".5"/>

    </svg>
    """
