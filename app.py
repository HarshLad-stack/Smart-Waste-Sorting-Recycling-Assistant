"""
app.py — Smart Waste Sorting & Recycling Assistant
====================================================
Multi-tab Streamlit application with:
  Tab 1 — 🔍 Classifier   : Upload image → AI prediction → disposal guidance
  Tab 2 — 📊 Analytics    : Session-wide waste distribution dashboard
  Tab 3 — ℹ️  About        : Project info & training instructions

Run:
    streamlit run app.py
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

# Add project root so utils imports work regardless of CWD
sys.path.insert(0, str(Path(__file__).parent))

from utils.predictor import WastePredictor
from utils.session_store import (
    add_scan, get_history, get_category_counts,
    get_total_scans, get_most_common, get_avg_confidence,
    clear_history, seed_demo_data,
)


# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="♻️ WasteSorter AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@400;500;600&display=swap');

  /* ── Reset / Base ── */
  html, body, [class*="css"] {
      font-family: 'Outfit', 'Inter', sans-serif;
  }
  
  /* Cyberpunk deep space background */
  .stApp {
      background: radial-gradient(circle at 50% 0%, #0d1222 0%, #05070d 100%);
      color: #e2eef5;
  }
  
  /* Animated stars background effect (pseudo-element wrapper) */
  .stApp::before {
      content: "";
      position: absolute;
      top: 0; left: 0; right: 0; bottom: 0;
      background-image: 
        radial-gradient(2px 2px at 20px 30px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 40px 70px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 50px 160px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 90px 40px, #ffffff, rgba(0,0,0,0));
      background-repeat: repeat;
      background-size: 200px 200px;
      opacity: 0.15;
      animation: twinkle 5s infinite alterante;
      pointer-events: none;
      z-index: -1;
  }

  /* ── Hero Header ── */
  .hero {
      background: rgba(10, 15, 30, 0.4);
      border: 1px solid rgba(0, 240, 255, 0.3);
      border-radius: 24px;
      padding: 2.5rem 3rem 2rem;
      margin-bottom: 2rem;
      position: relative;
      overflow: hidden;
      backdrop-filter: blur(20px);
      box-shadow: 0 0 40px rgba(0, 240, 255, 0.1), inset 0 0 20px rgba(0, 240, 255, 0.05);
      transition: box-shadow 0.4s ease, transform 0.4s ease;
  }
  .hero:hover {
      box-shadow: 0 0 60px rgba(0, 240, 255, 0.2), inset 0 0 30px rgba(0, 240, 255, 0.1);
      transform: translateY(-2px);
  }
  .hero::after {
      content: "";
      position: absolute;
      top: -50%; left: -50%;
      width: 200%; height: 200%;
      background: linear-gradient(
          to bottom right,
          rgba(255,255,255,0) 0%,
          rgba(255,255,255,0.03) 40%,
          rgba(255,255,255,0) 50%
      );
      transform: rotate(30deg);
      animation: shine 8s infinite linear;
      pointer-events: none;
  }
  
  @keyframes shine {
      0% { transform: rotate(30deg) translateY(-100%); }
      100% { transform: rotate(30deg) translateY(100%); }
  }

  .hero-title {
      font-size: 3.2rem; font-weight: 800;
      background: linear-gradient(135deg, #00f0ff 0%, #ff00f0 100%);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      margin: 0; line-height: 1.1;
      text-shadow: 0 0 30px rgba(0, 240, 255, 0.4);
      letter-spacing: -1px;
  }
  .hero-sub {
      color: #94a3b8; font-size: 1.1rem; margin-top: 0.8rem; font-weight: 400;
      letter-spacing: 0.5px;
  }

  /* ── Glassmorphism Card ── */
  .glass-card {
      background: rgba(15, 23, 42, 0.6);
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-top: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 20px;
      padding: 1.8rem 2rem;
      backdrop-filter: blur(16px);
      margin-bottom: 1.2rem;
      box-shadow: 0 10px 30px rgba(0,0,0,0.2);
      transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
  }
  .glass-card:hover {
      box-shadow: 0 15px 40px rgba(0,0,0,0.4), 0 0 15px rgba(0, 240, 255, 0.1);
      border-color: rgba(0, 240, 255, 0.2);
      transform: translateY(-4px);
  }

  /* ── Metric Cards ── */
  .metric-row { display: flex; gap: 1rem; margin-bottom: 1rem; }
  .metric-card {
      flex: 1;
      background: linear-gradient(145deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.9));
      border: 1px solid rgba(255, 255, 255, 0.05);
      border-radius: 16px;
      padding: 1.5rem;
      text-align: center;
      position: relative;
      overflow: hidden;
      transition: transform 0.3s ease, box-shadow 0.3s ease;
  }
  .metric-card::before {
      content: ''; position: absolute; top:0; left:0; width: 100%; height: 2px;
      background: linear-gradient(90deg, transparent, #00f0ff, transparent);
      opacity: 0; transition: opacity 0.3s ease;
  }
  .metric-card:hover {
      transform: translateY(-5px) scale(1.02);
      box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5);
      border-color: rgba(0, 240, 255, 0.3);
  }
  .metric-card:hover::before { opacity: 1; }
  
  .metric-val {
      font-size: 2.2rem; font-weight: 800;
      background: linear-gradient(90deg, #ffffff, #94a3b8);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      line-height: 1.2;
  }
  .metric-card:hover .metric-val {
      background: linear-gradient(90deg, #00f0ff, #ff00f0);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      text-shadow: 0 0 15px rgba(0, 240, 255, 0.5);
  }
  .metric-label { font-size: 0.85rem; color: #64748b; margin-top: 0.4rem; font-weight: 500; text-transform: uppercase; letter-spacing: 1px; }

  /* ── Prediction Badge ── */
  .pred-badge {
      display: inline-block;
      background: linear-gradient(135deg, #00f0ff, #0051ff);
      color: #ffffff;
      font-weight: 800; font-size: 1.5rem;
      padding: 0.6rem 2rem;
      border-radius: 999px;
      letter-spacing: 0.05em;
      margin-bottom: 0.5rem;
      box-shadow: 0 0 20px rgba(0, 240, 255, 0.4);
      text-shadow: 0 2px 4px rgba(0,0,0,0.3);
      animation: pulse-glow 2s infinite;
  }
  
  @keyframes pulse-glow {
      0% { box-shadow: 0 0 15px rgba(0, 240, 255, 0.4); }
      50% { box-shadow: 0 0 30px rgba(0, 240, 255, 0.8), 0 0 10px rgba(255, 0, 240, 0.4); }
      100% { box-shadow: 0 0 15px rgba(0, 240, 255, 0.4); }
  }

  /* ── Confidence Rows ── */
  .conf-row {
      display: flex; align-items: center; gap: 0.8rem;
      margin: 0.6rem 0;
      padding: 0.4rem;
      border-radius: 8px;
      transition: background 0.2s ease;
  }
  .conf-row:hover { background: rgba(255,255,255,0.03); }
  .conf-name  { font-size: 0.9rem; font-weight: 500; color: #e2e8f0; width: 120px; }
  .conf-bar-outer {
      flex: 1; background: rgba(15, 23, 42, 0.8);
      border-radius: 999px; height: 10px; overflow: hidden;
      box-shadow: inset 0 2px 4px rgba(0,0,0,0.3);
  }
  .conf-bar-inner {
      height: 100%; border-radius: 999px;
      background: linear-gradient(90deg, #00f0ff, #ff00f0);
      box-shadow: 0 0 10px rgba(0, 240, 255, 0.5);
      transition: width 1s cubic-bezier(0.1, 0.8, 0.2, 1);
  }
  .conf-pct { font-size: 0.9rem; color: #00f0ff; font-weight: 700; width: 50px; text-align: right; }

  /* ── Disposal Card ── */
  .disposal-card {
      background: rgba(30, 41, 59, 0.5);
      border: 1px solid rgba(0, 240, 255, 0.15);
      border-left: 4px solid #00f0ff;
      border-radius: 12px;
      padding: 1.5rem;
      margin-top: 1rem;
      position: relative;
      overflow: hidden;
  }
  .disposal-card::before {
      content: "💡"; position: absolute; top: -10px; right: -10px;
      font-size: 80px; opacity: 0.05; transform: rotate(15deg);
  }
  .disposal-title { font-size: 1.1rem; font-weight: 700; color: #00f0ff; margin-bottom: 0.6rem; letter-spacing: 0.5px; }
  .disposal-tip   { font-size: 0.95rem; color: #cbd5e1; line-height: 1.6; }

  /* ── Category Badge ── */
  .cat-badge {
      display: inline-flex; align-items: center; justify-content: center;
      padding: 0.3rem 0.9rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 600;
      margin: 0.2rem;
      box-shadow: 0 2px 8px rgba(0,0,0,0.2);
      transition: transform 0.2s ease, box-shadow 0.2s ease;
  }
  .cat-badge:hover {
      transform: translateY(-2px);
      box-shadow: 0 5px 15px rgba(0,0,0,0.3);
  }

  /* ── Upload area ── */
  .stFileUploader > div:first-child { 
      border: 2px dashed rgba(0, 240, 255, 0.3) !important;
      border-radius: 20px !important; 
      background: rgba(15, 23, 42, 0.4) !important;
      transition: all 0.3s ease !important;
  }
  .stFileUploader > div:first-child:hover {
      border-color: #00f0ff !important;
      background: rgba(0, 240, 255, 0.05) !important;
      box-shadow: 0 0 20px rgba(0, 240, 255, 0.1);
  }

  /* ── Section labels ── */
  .section-label {
      font-family: 'Outfit', sans-serif;
      font-size: 0.8rem; font-weight: 700; letter-spacing: 0.15em;
      color: #64748b; text-transform: uppercase; margin-bottom: 0.8rem;
      display: flex; align-items: center;
  }
  .section-label::after {
      content: ""; flex: 1; height: 1px; background: linear-gradient(90deg, rgba(255,255,255,0.05), transparent);
      margin-left: 10px;
  }

  /* ── Table styling ── */
  .scan-table { width: 100%; border-collapse: separate; border-spacing: 0 4px; font-size: 0.9rem; }
  .scan-table th {
      color: #64748b; font-size: 0.75rem; letter-spacing: 0.1em;
      text-transform: uppercase; padding: 0.6rem 0.8rem;
      font-weight: 600; text-align: left;
  }
  .scan-table td {
      padding: 0.8rem; color: #e2e8f0;
      background: rgba(30, 41, 59, 0.4);
  }
  .scan-table tr td:first-child { border-top-left-radius: 8px; border-bottom-left-radius: 8px; }
  .scan-table tr td:last-child { border-top-right-radius: 8px; border-bottom-right-radius: 8px; }
  .scan-table tr { transition: all 0.2s ease; cursor: default; }
  .scan-table tr:hover td { 
      background: rgba(0, 240, 255, 0.08); 
      transform: scale(1.01);
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab-list"] {
      background: rgba(15, 23, 42, 0.6);
      border-radius: 12px;
      padding: 6px;
      gap: 8px;
      border: 1px solid rgba(255,255,255,0.05);
      box-shadow: 0 4px 6px rgba(0,0,0,0.1);
  }
  .stTabs [data-baseweb="tab"] {
      border-radius: 8px !important;
      color: #94a3b8 !important;
      font-weight: 500;
      font-family: 'Outfit', sans-serif;
      letter-spacing: 0.5px;
      transition: all 0.3s ease;
      padding: 10px 16px !important;
  }
  .stTabs [data-baseweb="tab"]:hover {
      background: rgba(255,255,255,0.04) !important;
      color: #ffffff !important;
  }
  .stTabs [aria-selected="true"] {
      background: linear-gradient(135deg, rgba(0, 240, 255, 0.15), rgba(255, 0, 240, 0.15)) !important;
      color: #ffffff !important;
      font-weight: 700 !important;
      border: 1px solid rgba(0, 240, 255, 0.3) !important;
      box-shadow: 0 0 15px rgba(0, 240, 255, 0.1) !important;
  }

  /* ── Hide default header ── */
  header[data-testid="stHeader"] { display: none; }

  h2, h3 { color: #ffffff !important; font-family: 'Outfit', sans-serif; font-weight: 700 !important; }
</style>

""", unsafe_allow_html=True)


# ── Constants ──────────────────────────────────────────────────────────────────
CATEGORY_META: dict[str, dict] = {
    "plastic":    {"emoji": "🧴", "color": "#2196f3", "bg": "rgba(33,150,243,0.15)"},
    "paper":      {"emoji": "📄", "color": "#ffc107", "bg": "rgba(255,193,7,0.15)"},
    "metal":      {"emoji": "🥫", "color": "#9e9e9e", "bg": "rgba(158,158,158,0.15)"},
    "glass":      {"emoji": "🍶", "color": "#4dd0e1", "bg": "rgba(77,208,225,0.15)"},
    "cardboard":  {"emoji": "📦", "color": "#a1887f", "bg": "rgba(161,136,127,0.15)"},
    "trash":      {"emoji": "🗑️",  "color": "#ef5350", "bg": "rgba(239,83,80,0.15)"},
    "organic":    {"emoji": "🌱", "color": "#66bb6a", "bg": "rgba(102,187,106,0.15)"},
    "clothes":    {"emoji": "👕", "color": "#ab47bc", "bg": "rgba(171,71,188,0.15)"},
    "shoes":      {"emoji": "👟", "color": "#ff7043", "bg": "rgba(255,112,67,0.15)"},
    "batteries":  {"emoji": "🔋", "color": "#ffca28", "bg": "rgba(255,202,40,0.15)"},
    "e-waste":    {"emoji": "💻", "color": "#26c6da", "bg": "rgba(38,198,218,0.15)"},
    "medical":    {"emoji": "💊", "color": "#f06292", "bg": "rgba(240,98,146,0.15)"},
}

DISPOSAL_GUIDE: dict[str, dict] = {
    "plastic": {
        "tip":   "Rinse containers thoroughly before recycling. Remove caps and labels where possible.",
        "steps": ["✅ Rinse clean", "✅ Place in recycling bin", "❌ Avoid greasy/dirty plastic", "♻️ Reduces ocean pollution"],
    },
    "paper": {
        "tip":   "Flatten and keep dry — wet paper cannot be recycled. Remove any plastic windows from envelopes.",
        "steps": ["✅ Keep dry & flat", "✅ Paper recycling bin", "❌ No waxed/coated paper", "♻️ Saves 17 trees per ton"],
    },
    "metal": {
        "tip":   "Aluminium is infinitely recyclable! Rinse cans and tins before placing in metal recycling.",
        "steps": ["✅ Rinse cans clean", "✅ Metal recycling bin", "✅ Aluminium foil OK", "♻️ Saves 95% energy vs new"],
    },
    "glass": {
        "tip":   "Rinse bottles and jars. Do NOT include broken glass or ceramics in glass recycling.",
        "steps": ["✅ Rinse glass clean", "✅ Glass recycling bin", "❌ No broken glass", "❌ No ceramics/pyrex"],
    },
    "cardboard": {
        "tip":   "Flatten boxes to save space. Remove tape, staples, and plastic inserts.",
        "steps": ["✅ Flatten all boxes", "✅ Remove tape/staples", "✅ Cardboard recycling", "❌ No greasy pizza boxes"],
    },
    "trash": {
        "tip":   "This item cannot be recycled. Try to reduce this type of waste by choosing reusable alternatives.",
        "steps": ["🗑️ General waste bin", "❌ Not recyclable", "💡 Consider alternatives", "🌍 Minimize this waste"],
    },
    "organic": {
        "tip":   "Perfect for composting! Organic waste creates rich soil conditioner for gardens.",
        "steps": ["✅ Compost bin/pile", "✅ Green waste bin", "♻️ Becomes compost", "🌱 Reduces methane in landfill"],
    },
    "clothes": {
        "tip":   "If still wearable, donate to charity. Otherwise use textile recycling drop-off points.",
        "steps": ["✅ Donate if wearable", "✅ Textile recycling", "❌ Not general waste", "💙 Extend item's life"],
    },
    "shoes": {
        "tip":   "Many shoe brands have recycling programs. Check local charity shops first.",
        "steps": ["✅ Donate if wearable", "✅ Shoe recycling program", "✅ Check brand programs", "❌ Not general waste"],
    },
    "batteries": {
        "tip":   "⚠️ HAZARDOUS — Never put in household bins! Take to designated battery recycling points.",
        "steps": ["⚠️ Hazardous material", "✅ Battery recycling only", "❌ Never in general waste", "🏪 Supermarkets accept them"],
    },
    "e-waste": {
        "tip":   "⚠️ HAZARDOUS — Contains toxic metals. Take to an e-waste collection centre or retailer.",
        "steps": ["⚠️ Hazardous material", "✅ E-waste collection", "✅ Retailer take-back", "❌ Never in general waste"],
    },
    "medical": {
        "tip":   "⚠️ HAZARDOUS — Return medications and sharps to a pharmacy for safe disposal.",
        "steps": ["⚠️ Hazardous material", "✅ Return to pharmacy", "✅ Sharps containers", "❌ Never in household bins"],
    },
}


def get_meta(class_name: str) -> dict:
    name = class_name.lower()
    for key, meta in CATEGORY_META.items():
        if key in name or name in key:
            return meta
    return {"emoji": "🔍", "color": "#78909c", "bg": "rgba(120,144,156,0.15)"}


def get_guide(class_name: str) -> dict | None:
    name = class_name.lower()
    for key, guide in DISPOSAL_GUIDE.items():
        if key in name or name in key:
            return guide
    return None


# ── Load Predictor ──────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_predictor():
    return WastePredictor()


predictor = load_predictor()

# Seed demo data on first load (so Analytics tab is non-empty)
seed_demo_data()


# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">♻️ WasteSorter AI</div>
  <div class="hero-sub">
    Zero-Shot Neural Vision · Cyberpunk Layout · Real-time Analytics
  </div>
</div>
""", unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_cls, tab_ana, tab_about = st.tabs([
    "🔍  Classifier",
    "📊  Analytics Dashboard",
    "ℹ️   About & Training",
])


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════════════
with tab_cls:

    col_up, col_res = st.columns([1, 1], gap="large")

    # ── Upload Panel ──────────────────────────────────────────────────────────
    with col_up:
        st.markdown('<div class="section-label">📤 Upload Image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            label="Upload waste image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
        )

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption=f"📎 {uploaded.name}", use_container_width=True)

            w, h    = image.size
            size_kb = uploaded.size / 1024
            st.markdown(f"""
<div class="glass-card" style="margin-top:0.8rem; padding:0.8rem 1.2rem;">
  <small>
    🖼️ <b>Size:</b> {w}×{h}px &nbsp;|&nbsp;
    💾 <b>File:</b> {size_kb:.1f} KB &nbsp;|&nbsp;
    🎨 <b>Mode:</b> {image.mode}
  </small>
</div>""", unsafe_allow_html=True)

    # ── Results Panel ─────────────────────────────────────────────────────────
    with col_res:
        st.markdown('<div class="section-label">🤖 Prediction Results</div>', unsafe_allow_html=True)

        if uploaded is None:
            st.markdown("""
<div class="glass-card" style="text-align:center; padding:3rem 2rem; color:#4a90aa;">
  <div style="font-size:3rem;">⬆️</div>
  <div style="margin-top:0.8rem; font-size:1rem;">Upload an image to get started</div>
  <div style="font-size:0.8rem; margin-top:0.4rem;">Supports JPEG, PNG, WebP, BMP</div>
</div>""", unsafe_allow_html=True)

        else:
            with st.spinner("🧠 Analysing…"):
                try:
                    results = predictor.predict(image, top_k=6)
                except Exception as e:
                    st.error(f"❌ Prediction failed: {e}")
                    results = []

            if results:
                top       = results[0]
                top_class = top["class"]
                top_conf  = top["confidence"]
                meta      = get_meta(top_class)

                # Log to analytics
                add_scan(
                    filename   = uploaded.name,
                    category   = top_class,
                    confidence = top_conf,
                    top_results= results,
                )

                # Top prediction badge
                st.markdown(f"""
<div class="glass-card" style="border-left: 4px solid {meta['color']};">
  <div class="section-label">Top Prediction</div>
  <div style="text-align: center; margin: 1.5rem 0;">
    <span class="pred-badge" style="background: linear-gradient(135deg, {meta['color']}, {meta['color']}88); box-shadow: 0 0 25px {meta['color']}66;">
        {meta['emoji']} {top_class.upper()}
    </span>
  </div>
  <div style="text-align: center; color:#aad4e0; font-size:1rem;">
    Confidence: <strong style="color:#00f0ff; font-size:1.4rem; text-shadow: 0 0 10px rgba(0,240,255,0.5);">{top_conf*100:.1f}%</strong>
  </div>
</div>""", unsafe_allow_html=True)
                
                # Dynamic Streamlit effects for high confidence
                if top_conf > 0.90:
                    st.toast(f"Boom! 🎯 High confidence match for **{top_class.title()}**!", icon=meta['emoji'])
                    st.balloons()

                # Confidence breakdown
                st.markdown('<div class="section-label" style="margin-top:0.8rem;">All Class Scores</div>', unsafe_allow_html=True)
                bars_html = ""
                for r in results:
                    pct  = r["confidence"] * 100
                    name = r["class"]
                    rm   = get_meta(name)
                    bars_html += f"""
<div class="conf-row">
  <span class="conf-name">{rm['emoji']} {name}</span>
  <div class="conf-bar-outer">
    <div class="conf-bar-inner" style="width:{pct:.1f}%;
         background:linear-gradient(90deg,{rm['color']},{rm['color']}88);"></div>
  </div>
  <span class="conf-pct">{pct:.1f}%</span>
</div>"""
                st.markdown(f'<div class="glass-card">{bars_html}</div>', unsafe_allow_html=True)

                # Disposal guidance
                guide = get_guide(top_class)
                if guide:
                    steps_html = "".join(
                        f'<div style="font-size:0.85rem; color:#cde9f2; margin:0.2rem 0;">{s}</div>'
                        for s in guide["steps"]
                    )
                    st.markdown(f"""
<div class="disposal-card">
  <div class="disposal-title">💡 Disposal Guidance — {meta['emoji']} {top_class.title()}</div>
  <div class="disposal-tip">{guide['tip']}</div>
  <div style="margin-top:0.8rem;">{steps_html}</div>
</div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — ANALYTICS DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ana:
    import plotly.express as px
    import plotly.graph_objects as go
    import pandas as pd

    total       = get_total_scans()
    most_common = get_most_common()
    avg_conf    = get_avg_confidence()
    cat_counts  = get_category_counts()
    history     = get_history()

    PLOTLY_BG   = "rgba(0,0,0,0)"
    PLOTLY_FONT = dict(family="Inter, sans-serif", color="#c0d8e4")

    # ── KPI Metrics ──────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(f"""
<div class="metric-card">
  <div class="metric-val">{total}</div>
  <div class="metric-label">Total Scans</div>
</div>""", unsafe_allow_html=True)

    with m2:
        num_cats = len(cat_counts)
        st.markdown(f"""
<div class="metric-card">
  <div class="metric-val">{num_cats}</div>
  <div class="metric-label">Unique Categories</div>
</div>""", unsafe_allow_html=True)

    with m3:
        mc_meta  = get_meta(most_common) if most_common else {"emoji": "—"}
        mc_label = f"{mc_meta['emoji']} {most_common.title()}" if most_common else "—"
        st.markdown(f"""
<div class="metric-card">
  <div class="metric-val" style="font-size:1.6rem;">{mc_label}</div>
  <div class="metric-label">Most Common</div>
</div>""", unsafe_allow_html=True)

    with m4:
        avg_str = f"{avg_conf*100:.1f}%" if avg_conf else "—"
        st.markdown(f"""
<div class="metric-card">
  <div class="metric-val">{avg_str}</div>
  <div class="metric-label">Avg Confidence</div>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts ────────────────────────────────────────────────────────────────
    col_pie, col_bar = st.columns([1, 1], gap="large")

    with col_pie:
        st.markdown('<div class="section-label">Waste Distribution</div>', unsafe_allow_html=True)

        if cat_counts:
            labels = list(cat_counts.keys())
            values = list(cat_counts.values())
            colors = [get_meta(l)["color"] for l in labels]
            emojis = [get_meta(l)["emoji"] for l in labels]

            fig_pie = go.Figure(go.Pie(
                labels=[f"{e} {l.title()}" for e, l in zip(emojis, labels)],
                values=values,
                hole=0.5,
                marker=dict(colors=colors, line=dict(color="rgba(0,0,0,0.3)", width=2)),
                textfont=dict(size=12, color="white"),
                hovertemplate="<b>%{label}</b><br>%{value} scans (%{percent})<extra></extra>",
            ))
            fig_pie.update_layout(
                paper_bgcolor=PLOTLY_BG,
                plot_bgcolor=PLOTLY_BG,
                showlegend=True,
                font=PLOTLY_FONT,
                legend=dict(
                    bgcolor="rgba(0,0,0,0.2)",
                    bordercolor="rgba(255,255,255,0.08)",
                    borderwidth=1,
                    font=dict(size=11, color="#c0d8e4"),
                ),
                margin=dict(t=10, b=10, l=10, r=10),
                height=340,
                annotations=[dict(
                    text=f"<b>{total}</b><br>scans",
                    x=0.5, y=0.5, font=dict(size=16, color="#92fe9d"),
                    showarrow=False,
                )],
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No scan data yet — classify some images first.")

    with col_bar:
        st.markdown('<div class="section-label">Category Breakdown</div>', unsafe_allow_html=True)

        if cat_counts:
            sorted_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)
            bar_labels  = [f"{get_meta(c)['emoji']} {c.title()}" for c, _ in sorted_cats]
            bar_values  = [v for _, v in sorted_cats]
            bar_colors  = [get_meta(c)["color"] for c, _ in sorted_cats]

            fig_bar = go.Figure(go.Bar(
                x=bar_values,
                y=bar_labels,
                orientation="h",
                marker=dict(
                    color=bar_colors,
                    opacity=0.85,
                    line=dict(color="rgba(0,0,0,0.2)", width=1),
                ),
                hovertemplate="<b>%{y}</b>: %{x} scans<extra></extra>",
            ))
            fig_bar.update_layout(
                paper_bgcolor=PLOTLY_BG,
                plot_bgcolor=PLOTLY_BG,
                font=PLOTLY_FONT,
                xaxis=dict(
                    gridcolor="rgba(255,255,255,0.05)",
                    title="Scans",
                    title_font=dict(size=11),
                ),
                yaxis=dict(autorange="reversed"),
                margin=dict(t=10, b=10, l=10, r=10),
                height=340,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ── Trend Line Over Session ───────────────────────────────────────────────
    if history:
        st.markdown('<div class="section-label" style="margin-top:0.5rem;">Session Scan Timeline</div>', unsafe_allow_html=True)

        df_hist = pd.DataFrame(history)
        df_hist["timestamp_dt"] = pd.to_datetime(df_hist["timestamp"])
        df_hist = df_hist.sort_values("timestamp_dt")

        # Cumulative scan count
        df_hist["scan_num"] = range(1, len(df_hist) + 1)

        cat_color_map = {cat: get_meta(cat)["color"] for cat in df_hist["category"].unique()}

        fig_time = px.scatter(
            df_hist,
            x="timestamp_dt",
            y="confidence",
            color="category",
            color_discrete_map=cat_color_map,
            symbol="category",
            hover_data={"filename": True, "timestamp_dt": False, "timestamp": True},
            labels={"confidence": "Confidence", "timestamp_dt": "Time", "category": "Category"},
        )
        fig_time.update_traces(marker=dict(size=10, opacity=0.85))
        fig_time.update_layout(
            paper_bgcolor=PLOTLY_BG,
            plot_bgcolor=PLOTLY_BG,
            font=PLOTLY_FONT,
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", range=[0, 1.05]),
            legend=dict(bgcolor="rgba(0,0,0,0.2)", bordercolor="rgba(255,255,255,0.08)", borderwidth=1),
            height=280,
            margin=dict(t=10, b=10, l=10, r=10),
        )
        st.plotly_chart(fig_time, use_container_width=True)

    # ── Recent Scans Table ────────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:0.5rem;">Recent Scan History</div>', unsafe_allow_html=True)

    if history:
        rows_html = ""
        for rec in history[:20]:
            m    = get_meta(rec["category"])
            rows_html += f"""
<tr>
  <td style="color:#7fb8cc;">{rec['timestamp']}</td>
  <td>{rec['filename']}</td>
  <td>
    <span class="cat-badge" style="background:{m['bg']}; color:{m['color']}; border:1px solid {m['color']}40;">
      {m['emoji']} {rec['category'].title()}
    </span>
  </td>
  <td style="color:#92fe9d; font-weight:600;">{rec['confidence']*100:.1f}%</td>
</tr>"""

        st.markdown(f"""
<div class="glass-card" style="overflow-x:auto;">
  <table class="scan-table">
    <thead>
      <tr>
        <th>Timestamp</th><th>File</th><th>Category</th><th>Confidence</th>
      </tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
</div>""", unsafe_allow_html=True)
    else:
        st.info("No scan history yet. Use the Classifier tab to analyse images.")

    # Clear button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🗑️ Clear Session History", type="secondary"):
        clear_history()
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — ABOUT & TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
with tab_about:
    c1, c2 = st.columns([1.1, 1], gap="large")

    with c1:
        st.markdown("""
### 🧠 Model Architecture

<div class="glass-card">

**Backbone:** EfficientNetB0 (ImageNet pretrained)  
**Framework:** TensorFlow / Keras  
**Input:** 224 × 224 × 3 RGB images  
**Output:** Softmax over N waste categories  

**Two-phase Transfer Learning:**

**Phase 1 — Head Training** *(backbone frozen)*
- GlobalAveragePooling2D
- BatchNormalization
- Dense(256, ReLU) + Dropout(0.4)
- Dense(N, Softmax)
- Optimizer: Adam (LR=1e-3), 20 epochs

**Phase 2 — Fine-tuning** *(top 30 backbone layers)*
- Adam (LR=1e-4), 30 epochs
- EarlyStopping, ReduceLROnPlateau

**Data Augmentation** *(baked into model graph)*
- Random horizontal flip
- Random rotation ±15°
- Random zoom ±15%
- Random contrast & brightness

</div>
""", unsafe_allow_html=True)

    with c2:
        st.markdown("""
### 🚀 Setup & Training

<div class="glass-card">

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Get the dataset**

Download [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) from Kaggle and extract into:
```
waste-classifier/
└── dataset/
    ├── plastic/
    ├── paper/
    ├── metal/
    ├── glass/
    ├── cardboard/
    ├── trash/
    └── organic/
```

**3. Train the model**
```bash
python train.py
# Optional flags:
# --epochs_phase1 20
# --epochs_phase2 30
# --batch_size 32
```

**4. Launch the app**
```bash
streamlit run app.py
```

</div>
""", unsafe_allow_html=True)

        st.markdown("""
### 📂 Supported Categories

<div class="glass-card">
""", unsafe_allow_html=True)

        badges = ""
        for key, meta in CATEGORY_META.items():
            badges += (
                f'<span class="cat-badge" style="background:{meta["bg"]}; '
                f'color:{meta["color"]}; border:1px solid {meta["color"]}40;">'
                f'{meta["emoji"]} {key.title()}</span> '
            )
        st.markdown(f"{badges}</div>", unsafe_allow_html=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#2a5060; font-size:0.78rem; margin-top:2rem; padding-top:1rem;
            border-top:1px solid rgba(255,255,255,0.05);">
  WasteSorter AI &nbsp;·&nbsp; EfficientNetB0 Transfer Learning &nbsp;·&nbsp;
  Built with TensorFlow &amp; Streamlit &nbsp;·&nbsp; Garbage Classification V2 Dataset
</div>
""", unsafe_allow_html=True)
