"""Streamlit interface (futuristic theme).  Run:  streamlit run app_streamlit.py"""
import streamlit as st
from PIL import Image

import pipeline as P

st.set_page_config(page_title="TRAFFIC.AI — CNN · LSTM · RF", page_icon="🛰️", layout="wide")

AMBER, RED, GREEN = "#ffb300", "#ff3b3b", "#2bff88"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, p, label {{ font-family: 'Rajdhani', sans-serif !important; font-size: 1.05rem; }}
h1, h2, h3, .orb {{ font-family: 'Orbitron', sans-serif !important; letter-spacing: .08em; }}

/* animated neon backdrop + grid */
.stApp {{
  background:
    radial-gradient(900px 500px at 12% -5%, rgba(43,255,136,.30), transparent 60%),
    radial-gradient(800px 500px at 92% 8%, rgba(255,179,0,.18), transparent 60%),
    radial-gradient(700px 500px at 50% 110%, rgba(255,59,59,.16), transparent 60%),
    #0a0b0e;
}}
.stApp::before {{
  content:""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background-image: linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: radial-gradient(ellipse at 50% 0%, #000 20%, transparent 75%);
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; max-width: 1280px; }}

/* hero */
.hero {{ padding: 8px 0 18px; }}
.hero .tag {{ color: {AMBER}; font-family:'Orbitron'; font-size:.75rem; letter-spacing:.35em; }}
.hero h1 {{
  margin: 4px 0 0; font-size: 2.9rem; font-weight: 900;
  background: linear-gradient(90deg, {RED}, {AMBER} 50%, {GREEN});
  -webkit-background-clip: text; background-clip: text; color: transparent;
  filter: drop-shadow(0 0 14px rgba(43,255,136,.55));
}}
.hero p {{ color:#b0b3bd; margin: 2px 0 0; letter-spacing:.06em; }}
.pipe {{ display:flex; gap:10px; margin-top:14px; flex-wrap:wrap; }}
.pipe span {{
  font-family:'Orbitron'; font-size:.72rem; letter-spacing:.18em; padding:6px 14px; border-radius:999px;
  border:1px solid rgba(255,179,0,.45); color:{AMBER}; background: rgba(255,179,0,.07);
  box-shadow: 0 0 12px rgba(255,179,0,.18);
}}
.pipe i {{ color:#6b6e78; align-self:center; font-style:normal; }}

/* traffic light + road line */
.herorow {{ display:flex; align-items:center; gap:22px; }}
.tl {{ display:flex; flex-direction:column; gap:7px; padding:10px 9px; border-radius:16px; background:#050506;
  border:2px solid #2c2e35; box-shadow: 0 0 18px rgba(0,0,0,.8), inset 0 0 8px rgba(255,255,255,.04); }}
.tl b {{ width:20px; height:20px; border-radius:50%; display:block; opacity:.18; animation: blink 6s infinite; }}
.tl .r {{ background:{RED}; box-shadow:0 0 14px {RED}; animation-delay:0s; }}
.tl .a {{ background:{AMBER}; box-shadow:0 0 14px {AMBER}; animation-delay:2s; }}
.tl .g {{ background:{GREEN}; box-shadow:0 0 14px {GREEN}; animation-delay:4s; }}
@keyframes blink {{ 0%,30% {{ opacity:1; }} 33%,100% {{ opacity:.18; }} }}
.road {{ height:0; margin-top:16px; border-top:3px dashed rgba(255,179,0,.55); }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid rgba(43,255,136,.25); }}
.stTabs [data-baseweb="tab"] {{
  font-family:'Orbitron'; font-size:.8rem; letter-spacing:.14em; text-transform:uppercase;
  background: transparent; border-radius: 10px 10px 0 0; padding: 10px 18px; color:#a3a6b0;
}}
.stTabs [aria-selected="true"] {{
  color:{AMBER} !important; background: rgba(255,179,0,.08) !important;
  text-shadow: 0 0 10px rgba(255,179,0,.8);
}}
.stTabs [data-baseweb="tab-highlight"] {{ background: linear-gradient(90deg,{RED},{AMBER},{GREEN}); height:3px; box-shadow:0 0 12px {AMBER}; }}

/* glass cards */
.glass {{
  background: linear-gradient(145deg, rgba(30,32,38,.85), rgba(16,18,22,.85));
  border: 1px solid rgba(43,255,136,.35); border-radius: 16px; padding: 18px 20px;
  box-shadow: 0 0 0 1px rgba(255,179,0,.05) inset, 0 10px 40px rgba(0,0,0,.45), 0 0 24px rgba(43,255,136,.12);
  backdrop-filter: blur(10px); height: 100%;
}}
.glass h4 {{ font-family:'Orbitron'; font-size:.78rem; letter-spacing:.22em; color:{AMBER}; margin:0 0 10px; }}
.step {{ color:{RED}; margin-right:8px; }}

/* metric tiles */
.tile {{
  position:relative; overflow:hidden; border-radius:16px; padding:16px 18px;
  background: rgba(16,18,22,.85); border:1px solid rgba(255,179,0,.35);
  box-shadow: 0 0 22px rgba(255,179,0,.14), inset 0 0 30px rgba(255,179,0,.05);
}}
.tile::after {{ content:""; position:absolute; left:0; right:0; top:0; height:2px;
  background: linear-gradient(90deg, transparent, {AMBER}, transparent); animation: scan 3.2s linear infinite; }}
@keyframes scan {{ 0% {{ transform: translateX(-100%); }} 100% {{ transform: translateX(100%); }} }}
.tile .lab {{ font-family:'Orbitron'; font-size:.66rem; letter-spacing:.24em; color:#a3a6b0; }}
.tile .val {{ font-family:'Orbitron'; font-size:2.2rem; font-weight:700; color:#fff; text-shadow:0 0 16px {AMBER}; }}
.tile .val small {{ font-size:.95rem; color:{AMBER}; margin-left:4px; }}
.tile.m {{ border-color: rgba(255,59,59,.45); box-shadow: 0 0 22px rgba(255,59,59,.16), inset 0 0 30px rgba(255,59,59,.05); }}
.tile.m .val {{ text-shadow:0 0 16px {RED}; }}
.tile.v {{ border-color: rgba(43,255,136,.5); box-shadow: 0 0 22px rgba(43,255,136,.2), inset 0 0 30px rgba(43,255,136,.06); }}
.tile.v .val {{ text-shadow:0 0 16px {GREEN}; }}
.delta {{ font-family:'Orbitron'; font-size:.8rem; margin-top:2px; }}
.good {{ color:#39ff9c; text-shadow:0 0 8px #39ff9c; }} .bad {{ color:#ff5577; }}

/* big counter + chips */
.count {{ font-family:'Orbitron'; font-size:3.4rem; font-weight:900; line-height:1;
  background: linear-gradient(90deg,{AMBER},{GREEN}); -webkit-background-clip:text; background-clip:text; color:transparent;
  filter: drop-shadow(0 0 12px rgba(255,179,0,.5)); }}
.chip {{ display:inline-block; margin:4px 6px 0 0; padding:3px 12px; border-radius:999px; font-size:.95rem;
  border:1px solid rgba(255,59,59,.5); color:#ffd0d0; background: rgba(255,59,59,.10); }}
.muted {{ color:#a3a6b0; font-size:.9rem; letter-spacing:.05em; }}

/* inputs */
.stButton > button {{
  font-family:'Orbitron'; letter-spacing:.2em; text-transform:uppercase; font-size:.85rem; font-weight:700;
  color:#0a0b0e; border:none; border-radius:12px; padding:.7rem 1.6rem;
  background: linear-gradient(90deg,{RED},{AMBER} 50%,{GREEN});
  box-shadow: 0 0 22px rgba(43,255,136,.55); transition: all .2s;
}}
.stButton > button:hover {{ transform: translateY(-2px) scale(1.02); box-shadow: 0 0 34px rgba(255,179,0,.8); color:#0a0b0e; }}
.stButton > button:disabled {{ background:#23252c; color:#6b6e78; box-shadow:none; }}
[data-testid="stFileUploaderDropzone"] {{
  background: rgba(16,18,22,.8); border:1.5px dashed rgba(255,179,0,.5); border-radius:14px;
}}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color:{RED}; box-shadow:0 0 20px rgba(255,59,59,.25); }}
div[data-baseweb="select"] > div, .stTextInput input {{
  background: rgba(16,18,22,.85) !important; border:1px solid rgba(43,255,136,.45) !important; border-radius:10px !important;
}}
[data-testid="stImage"] img {{ border-radius: 14px; border:1px solid rgba(255,179,0,.35); box-shadow:0 0 24px rgba(255,179,0,.18); }}
[data-testid="stImageCaption"] {{ color:#a3a6b0; font-family:'Orbitron'; font-size:.7rem; letter-spacing:.15em; }}
hr {{ border-color: rgba(43,255,136,.25); }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initialisation des modèles…")
def get_pipe():
    return P.Pipeline()


def neon_fig(fig):
    """Restyle the pipeline's matplotlib figure for the dark theme."""
    fig.patch.set_facecolor("#101216")
    for ax in fig.axes:
        ax.set_facecolor("#101216")
        ax.tick_params(colors="#a3a6b0")
        ax.title.set_color(AMBER)
        for sp in ax.spines.values():
            sp.set_color("#34363f")
        ax.grid(color="#23252c", linewidth=.6)
        for ln in ax.get_lines():
            ln.set_color(GREEN); ln.set_linewidth(2)
        for coll in ax.collections:
            coll.set_color(RED); coll.set_sizes([70])
        leg = ax.get_legend()
        if leg:
            leg.get_frame().set_facecolor("#101216"); leg.get_frame().set_edgecolor("#34363f")
            for t in leg.get_texts():
                t.set_color("#f2f2f5")
    return fig


def tile(label, value, unit="", kind="", extra=""):
    return (f'<div class="tile {kind}"><div class="lab">{label}</div>'
            f'<div class="val">{value}<small>{unit}</small></div>{extra}</div>')


def detection_card(title, r):
    chips = "".join(f'<span class="chip">{k} · {v}</span>' for k, v in r["by_class"].most_common()) \
        or '<span class="muted">aucun véhicule</span>'
    return (f'<div class="glass"><h4>{title}</h4><div class="count">{r["count"]}</div>'
            f'<div class="muted">VÉHICULES DÉTECTÉS · POIDS LOURDS {r["heavy"]:.0%}</div>{chips}</div>')


pipe = get_pipe()
J = pipe.junctions
EXT = ["jpg", "jpeg", "png", "bmp", "webp"]

st.markdown(
    '<div class="hero"><div class="herorow"><div class="tl"><b class="r"></b><b class="a"></b><b class="g"></b></div>'
    '<div><div class="tag">// URBAN MOBILITY INTELLIGENCE</div><h1>TRAFFIC.AI</h1>'
    '<p>Détection · Prévision · Régulation des feux en temps réel</p></div></div>'
    '<div class="road"></div>'
    '<div class="pipe"><span>01 CNN · YOLOv8</span><i>▸</i><span>02 RNN · LSTM</span><i>▸</i>'
    '<span>03 RANDOM FOREST</span><i>▸</i><span>04 PLAN DE FEUX</span></div></div>',
    unsafe_allow_html=True)

tab_all, tab_cnn, tab_res = st.tabs(["Chaîne complète", "CNN seul", "Résultats"])

with tab_all:
    c1, c2 = st.columns(2)
    f_m = c1.file_uploader("▸ AXE PRINCIPAL — photo", type=EXT, key="m")
    f_c = c2.file_uploader("▸ AXE SECONDAIRE — photo", type=EXT, key="c")
    a, b, c = st.columns(3)
    j_m = a.selectbox("Carrefour · axe principal", J, index=0)
    j_c = b.selectbox("Carrefour · axe secondaire", J, index=1)
    lo, hi = pipe.valid_range(j_m, j_c)
    when = c.text_input(f"Heure à prévoir ({lo:%Y-%m-%d %H:%M} → {hi:%Y-%m-%d %H:%M})",
                        str(pipe.last_time))
    go = st.button("⚡ Lancer l'analyse", disabled=not (f_m and f_c))
    if not (f_m and f_c):
        st.markdown('<p class="muted">En attente des deux images…</p>', unsafe_allow_html=True)
    if go:
        if j_m == j_c:
            st.error("Choisissez deux carrefours différents.")
        else:
            with st.spinner("Analyse en cours — la première exécution entraîne le Random Forest…"):
                try:
                    r = pipe.run(Image.open(f_m).convert("RGB"), Image.open(f_c).convert("RGB"), j_m, j_c, when)
                except ValueError as e:
                    st.error(str(e))
                    st.stop()

            st.markdown('<h3><span class="step">01</span>DÉTECTION CNN</h3>', unsafe_allow_html=True)
            d1, d2 = st.columns(2)
            with d1:
                st.image(r["main"]["image"], caption="AXE PRINCIPAL")
                st.markdown(detection_card("AXE PRINCIPAL", r["main"]), unsafe_allow_html=True)
            with d2:
                st.image(r["cross"]["image"], caption="AXE SECONDAIRE")
                st.markdown(detection_card("AXE SECONDAIRE", r["cross"]), unsafe_allow_html=True)

            st.markdown('<h3><span class="step">02</span>PRÉVISION LSTM</h3>', unsafe_allow_html=True)
            l1, l2 = st.columns(2)
            l1.markdown(tile("DÉBIT PRÉVU · PRINCIPAL", f"{r['forecast_main']:.0f}", "véh/h",
                             extra=f'<div class="muted">{r["flow_main"]:.0f} véh/h par voie</div>'),
                        unsafe_allow_html=True)
            l2.markdown(tile("DÉBIT PRÉVU · SECONDAIRE", f"{r['forecast_cross']:.0f}", "véh/h", "v",
                             extra=f'<div class="muted">{r["flow_cross"]:.0f} véh/h par voie</div>'),
                        unsafe_allow_html=True)
            st.pyplot(neon_fig(r["figure"]))

            st.markdown('<h3><span class="step">03</span>PLAN DE FEUX · RANDOM FOREST</h3>', unsafe_allow_html=True)
            change = 100 * (r["delay_ai"] / max(r["delay_fixed"], 1e-6) - 1)
            cls = "good" if change <= 0 else "bad"
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(tile("CYCLE", f"{r['cycle']:.0f}", "s"), unsafe_allow_html=True)
            m2.markdown(tile("VERT PRINCIPAL", f"{r['green_main']:.0f}", "s", "v"), unsafe_allow_html=True)
            m3.markdown(tile("VERT SECONDAIRE", f"{r['green_cross']:.0f}", "s", "v"), unsafe_allow_html=True)
            m4.markdown(tile("ATTENTE ESTIMÉE", f"{r['delay_ai']:.0f}", "s/véh", "",
                             f'<div class="delta {cls}">{change:+.0f} % vs plan fixe ({r["delay_fixed"]:.0f} s)</div>'),
                        unsafe_allow_html=True)

with tab_cnn:
    f = st.file_uploader("▸ IMAGE À ANALYSER", type=EXT, key="solo")
    if f:
        r = pipe.detect(Image.open(f).convert("RGB"))
        s1, s2 = st.columns([3, 2])
        s1.image(r["image"])
        s2.markdown(detection_card("RÉSULTAT CNN", r), unsafe_allow_html=True)

with tab_res:
    st.markdown(f'<div class="glass"><h4>MÉTRIQUES DES MODÈLES</h4></div>', unsafe_allow_html=True)
    st.markdown(P.metrics_md())
    imgs = P.results_gallery()
    cols = st.columns(2)
    for i, (path, cap) in enumerate(imgs):
        cols[i % 2].image(str(path), caption=cap.upper())
