# ══════════════════════════════════════════════════════════════════════════════
# ALL LIBRARIES
# ══════════════════════════════════════════════════════════════════════════════
# Standard Python
import os, base64, hashlib, html, random, tempfile, warnings
from datetime import datetime
from typing import TypedDict

warnings.filterwarnings("ignore")

# Required
import requests
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import pytz
from PIL import Image, ImageDraw

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Optional: each feature is switched off if its library is missing
try:                                    # .env file
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:                                    # PDF analysis (Financial Report AI)
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    from langchain_core.prompts import ChatPromptTemplate
    PDF_RAG_AVAILABLE = True
except ImportError:
    PDF_RAG_AVAILABLE = False

try:                                    # AI Trade Plan agent
    from langgraph.graph import StateGraph, START
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

try:                                    # CNN (AI Pattern Detection)
    import tensorflow as tf
except ImportError:
    tf = None

try:                                    # News sentiment (VADER)
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    NLP_AVAILABLE = True
except ImportError:
    NLP_AVAILABLE = False

try:                                    # News sentiment (FinBERT)
    from transformers import pipeline as hf_pipeline
except Exception:
    hf_pipeline = None


class TradeState(TypedDict):            # used by the AI Trade Plan agents
    stock: str
    ml: dict                                # ML result from predict_price()
    facts: dict
    risk: str
    plan: str


APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ── LOAD .env ─────────────────────────────────────────────────────────────────
if load_dotenv is not None:
    load_dotenv()

# ── API KEYS — loaded from environment only, no hardcoded keys ────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
FINNHUB_KEY  = os.environ.get("FINNHUB_API_KEY", "")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY", "")

st.set_page_config(
    page_title="ChartLine",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_DEFAULTS = {
    "chat_history": list,
    "scan_results": lambda: None,
    "active_stock": lambda: "",
    "stock_data_loaded": lambda: False,
    "ai_results": lambda: None,
    "watchlist": list,
    "active_page": lambda: "Dashboard",
    "theme": lambda: "dark",
}
for k, fac in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = fac()

def get_logo_b64():
    logo_path = os.path.join(APP_DIR, "logo2.png")
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;0,700;1,300;1,400&family=DM+Mono:wght@300;400;500&family=Bebas+Neue&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --ink:       #000000;
  --paper:     #ffffff;
  --glass-bg:  rgba(255,255,255,0.04);
  --glass-border: rgba(255,255,255,0.09);
  --green:     #22c55e;
  --green-dim: rgba(34,197,94,0.15);
  --red:       #ef4444;
  --red-dim:   rgba(239,68,68,0.15);
  --gold:      #d4af37;
  --font-display: 'Cormorant Garamond', serif;
  --font-mono:    'DM Mono', monospace;
  --font-hero:    'Bebas Neue', cursive;
  --font-num:     'Inter', sans-serif;
  --r: 12px;
  --r-sm: 8px;
  --ease: cubic-bezier(0.4, 0, 0.2, 1);
  --ease-spring: cubic-bezier(0.34, 1.56, 0.64, 1);
}

*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
  background: #000 !important;
  color: rgba(255,255,255,0.88) !important;
  font-family: var(--font-mono) !important;
  font-size: 15px !important;
  letter-spacing: 0.01em;
}

[data-testid="stAppViewContainer"]::before {
  content: '';
  position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='300' height='300'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.75' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='300' height='300' filter='url(%23n)' opacity='0.03'/%3E%3C/svg%3E");
  opacity: 0.5;
}

#MainMenu, footer, header,
[data-testid="stDecoration"],
[data-testid="stToolbar"],
[data-testid="stStatusWidget"] { display: none !important; }

[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }

[data-testid="stMainBlockContainer"], .main .block-container {
  padding: 0.8rem 2rem 4rem !important;
  max-width: 100% !important;
  width: 100% !important;
}

h1, h2, h3 {
  font-family: var(--font-display) !important;
  color: #fff !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em !important;
}

[data-testid="stMetric"] {
  background: rgba(255,255,255,0.03) !important;
  border: 1px solid rgba(255,255,255,0.07) !important;
  border-radius: var(--r) !important;
  padding: 1.1rem 1.3rem !important;
  transition: all 0.28s var(--ease) !important;
  position: relative !important; overflow: hidden !important;
}
[data-testid="stMetric"]::before {
  content: ''; position: absolute; top: 0; left: 0;
  width: 100%; height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
}
[data-testid="stMetric"]:hover {
  background: rgba(255,255,255,0.06) !important;
  border-color: rgba(255,255,255,0.15) !important;
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 32px rgba(0,0,0,0.5) !important;
}
[data-testid="stMetricLabel"] {
  font-family: var(--font-mono) !important;
  font-size: 0.72rem !important; letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  color: rgba(255,255,255,0.4) !important;
}
[data-testid="stMetricValue"] {
  font-family: var(--font-num) !important;
  font-size: 1.45rem !important; font-weight: 700 !important;
  color: #fff !important;
  letter-spacing: -0.02em !important;
}
[data-testid="stMetricDelta"] {
  font-family: var(--font-num) !important; font-size: 0.82rem !important;
  font-weight: 600 !important;
}

.main [data-testid="stButton"] > button,
[data-testid="stVerticalBlock"] > [data-testid="stHorizontalBlock"] [data-testid="stButton"] > button {
  background: #fff !important; color: #000 !important;
  border: none !important; border-radius: var(--r-sm) !important;
  font-family: var(--font-mono) !important; font-size: 0.82rem !important;
  font-weight: 500 !important; letter-spacing: 0.08em !important;
  text-transform: uppercase !important;
  padding: 0.6rem 1.4rem !important;
  transition: all 0.22s var(--ease-spring) !important;
  position: relative !important; overflow: hidden !important;
}
.main [data-testid="stButton"] > button:hover {
  transform: translateY(-2px) scale(1.01) !important;
  box-shadow: 0 6px 28px rgba(255,255,255,0.2) !important;
}
.main [data-testid="stButton"] > button:active {
  transform: translateY(0) scale(0.99) !important;
}

[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
  background: rgba(255,255,255,0.03) !important;
  border: 1px solid rgba(255,255,255,0.1) !important;
  border-radius: var(--r-sm) !important;
  color: #fff !important; font-family: var(--font-mono) !important;
  font-size: 0.9rem !important; letter-spacing: 0.03em;
  transition: all 0.22s var(--ease) !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus {
  border-color: rgba(255,255,255,0.35) !important;
  background: rgba(255,255,255,0.06) !important;
  box-shadow: 0 0 0 3px rgba(255,255,255,0.05) !important;
}
[data-testid="stTextInput"] label,
[data-testid="stNumberInput"] label {
  font-family: var(--font-mono) !important; font-size: 0.72rem !important;
  text-transform: uppercase; letter-spacing: 0.1em;
  color: rgba(255,255,255,0.4) !important;
}

/* every tab / option button uses the 1M 3M 6M 1Y style */
[data-testid="stTabs"] [role="tablist"] {
  background: transparent !important; border: none !important; box-shadow: none !important;
  padding: 0 !important; gap: 0.35rem !important; flex-wrap: wrap;
}
[data-testid="stTabs"] [role="tab"] {
  height: auto !important; border: 1px solid #333 !important; border-radius: 6px !important;
  padding: 0.45rem 1.2rem !important; margin: 0 !important; background: transparent !important;
}
[data-testid="stTabs"] [role="tab"] p {
  font-family: var(--font-mono) !important; font-size: 0.95rem !important; color: #aaa !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: #fff !important; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #000 !important; }
/* remove the underline below the selected tab */
[data-testid="stTabs"] [role="tablist"]::after,
[data-testid="stTabs"] .react-aria-SelectionIndicator,
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none !important; }

[data-testid="stRadio"] [role="radiogroup"] { flex-direction: row; gap: 0.35rem; flex-wrap: wrap; }
[data-testid="stRadio"] [role="radiogroup"] label {
  border: 1px solid #333 !important; border-radius: 6px; padding: 0.45rem 1.1rem !important;
  margin: 0 !important; cursor: pointer; justify-content: center;
}
[data-testid="stRadio"] [role="radiogroup"] label > div:first-child:not(:has(p)),
[data-testid="stRadio"] [role="radiogroup"] label > div > div:not(:has(p)):not([data-testid="stMarkdownContainer"]) { display: none !important; }
[data-testid="stRadio"] [role="radiogroup"] label p {
  font-family: var(--font-mono) !important; font-size: 0.95rem !important; color: #aaa !important;
}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) { background: #fff !important; }
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) p { color: #000 !important; }

[data-testid="stExpander"] {
  background: rgba(255,255,255,0.02) !important;
  border: 1px solid rgba(255,255,255,0.07) !important;
  border-radius: var(--r) !important; transition: all 0.22s var(--ease) !important;
}
[data-testid="stExpander"]:hover { border-color: rgba(255,255,255,0.14) !important; }
[data-testid="stExpander"] summary {
  font-family: var(--font-mono) !important; font-size: 0.86rem !important;
  color: rgba(255,255,255,0.75) !important; padding: 0.7rem 1rem !important;
}

[data-testid="stDataFrame"] {
  border: 1px solid rgba(255,255,255,0.07) !important;
  border-radius: var(--r) !important; overflow: hidden;
}
[data-testid="stDataFrame"] th {
  background: rgba(255,255,255,0.05) !important;
  color: rgba(255,255,255,0.5) !important;
  font-family: var(--font-mono) !important; font-size: 0.72rem !important;
  text-transform: uppercase; letter-spacing: 0.1em;
}
[data-testid="stDataFrame"] td {
  color: rgba(255,255,255,0.8) !important;
  font-family: var(--font-num) !important; font-size: 0.86rem !important;
  font-weight: 500 !important;
  border-bottom: 1px solid rgba(255,255,255,0.04) !important;
}
[data-testid="stDataFrame"] tr:hover td { background: rgba(255,255,255,0.04) !important; }

[data-testid="stInfo"], [data-testid="stSuccess"],
[data-testid="stWarning"], [data-testid="stError"] {
  border-radius: var(--r-sm) !important;
  font-family: var(--font-mono) !important; font-size: 0.84rem !important;
}
[data-testid="stInfo"]    { background: rgba(255,255,255,0.04) !important; border: 1px solid rgba(255,255,255,0.1) !important; }
[data-testid="stSuccess"] { background: rgba(34,197,94,0.08) !important; border: 1px solid rgba(34,197,94,0.2) !important; }
[data-testid="stWarning"] { background: rgba(212,175,55,0.08) !important; border: 1px solid rgba(212,175,55,0.2) !important; }
[data-testid="stError"]   { background: rgba(239,68,68,0.08) !important; border: 1px solid rgba(239,68,68,0.2) !important; }

[data-testid="stProgress"] p { color: #fff !important; font-weight: 700; }
[data-testid="stProgressBarTrack"] { background: rgba(255,255,255,0.15) !important; border-radius: 4px; }
[data-testid="stProgressBarTrack"] > div { background: #fff !important; border-radius: 4px; }

[data-testid="stChatMessage"] {
  background: rgba(255,255,255,0.03) !important;
  border: 1px solid rgba(255,255,255,0.07) !important;
  border-radius: var(--r) !important; font-family: var(--font-mono) !important;
  font-size: 0.9rem !important; transition: all 0.2s !important;
}
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: #000 !important; }
/* white text inside chat bubbles */
[data-testid="stChatMessage"] :is(p, li, span, strong, em, h1, h2, h3, h4, h5, h6, th, td, a, code) {
  color: #fff !important; -webkit-text-fill-color: #fff !important;
}
[data-testid="stChatMessage"] :is(pre, code) { background: #111 !important; }
[data-testid="stChatInput"] {
  background: rgba(255,255,255,0.03) !important;
  border: 1px solid rgba(255,255,255,0.1) !important; border-radius: var(--r) !important;
}
[data-testid="stChatInput"] input {
  background: transparent !important; color: #fff !important;
  font-family: var(--font-mono) !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: rgba(255,255,255,0.25) !important;
  box-shadow: 0 0 0 3px rgba(255,255,255,0.04) !important;
}

[data-testid="stFileUploader"] {
  background: rgba(255,255,255,0.02) !important;
  border: 1px dashed rgba(255,255,255,0.15) !important;
  border-radius: var(--r) !important; transition: all 0.22s !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: rgba(255,255,255,0.3) !important;
  background: rgba(255,255,255,0.04) !important;
}

[data-testid="stSelectbox"] > div > div {
  background: rgba(255,255,255,0.04) !important;
  border: 1px solid rgba(255,255,255,0.1) !important;
  border-radius: var(--r-sm) !important; color: #fff !important;
  font-family: var(--font-mono) !important;
}

::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.15); border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.3); }

hr { border-color: rgba(255,255,255,0.07) !important; margin: 1.5rem 0 !important; }

@keyframes fadeUp     { from { opacity:0; transform:translateY(18px); } to { opacity:1; transform:translateY(0); } }
@keyframes fadeIn     { from { opacity:0; } to { opacity:1; } }
@keyframes tickerScroll {
  0%   { transform: translateX(0); }
  100% { transform: translateX(-50%); }
}
@keyframes countUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes shimmer {
  0%   { background-position: -200% 0; }
  100% { background-position: 200% 0; }
}

.lux-card {
  background: rgba(255,255,255,0.025);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: var(--r);
  backdrop-filter: blur(20px) saturate(180%);
  -webkit-backdrop-filter: blur(20px) saturate(180%);
  padding: 1.5rem;
  transition: all 0.3s var(--ease);
  position: relative; overflow: hidden;
  animation: fadeUp 0.5s var(--ease) both;
}
.lux-card::before {
  content: ''; position: absolute; top: 0; left: -100%;
  width: 100%; height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.25), transparent);
  transition: left 0.5s var(--ease);
}
.lux-card:hover::before { left: 100%; }
.lux-card:hover {
  background: rgba(255,255,255,0.04);
  border-color: rgba(255,255,255,0.14);
  transform: translateY(-2px);
  box-shadow: 0 12px 48px rgba(0,0,0,0.5), 0 0 0 1px rgba(255,255,255,0.06);
}

.sec-label {
  font-family: var(--font-mono);
  font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.18em;
  color: rgba(255,255,255,0.3);
  margin-bottom: 0.6rem; display: flex; align-items: center; gap: 0.6rem;
}
.sec-label::after {
  content: ''; flex: 1; height: 1px;
  background: linear-gradient(90deg, rgba(255,255,255,0.12), transparent);
}

.lux-title {
  font-family: var(--font-hero) !important;
  font-size: clamp(2.4rem, 4.5vw, 3.8rem) !important;
  letter-spacing: 0.06em !important;
  background: linear-gradient(135deg, #39ff14 0%, #00ff7f 30%, #32cd32 55%, #00cc66 80%, #66ff99 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  color: transparent !important;
  animation: fadeUp 0.7s var(--ease) both;
  line-height: 1.05 !important;
}
.lux-subtitle {
  font-family: var(--font-mono); font-size: 0.82rem;
  color: rgba(255,255,255,0.38); letter-spacing: 0.06em;
  animation: fadeUp 0.7s 0.1s var(--ease) both;
}

.sym-chip {
  display: inline-flex; align-items: center;
  background: rgba(255,255,255,0.07);
  border: 1px solid rgba(255,255,255,0.12);
  border-radius: 4px; padding: 0.12rem 0.5rem;
  font-family: var(--font-num); font-size: 0.78rem;
  font-weight: 700; color: rgba(255,255,255,0.7);
  letter-spacing: 0.04em;
}

.skeleton {
  background: linear-gradient(90deg, rgba(255,255,255,0.04) 25%, rgba(255,255,255,0.09) 50%, rgba(255,255,255,0.04) 75%);
  background-size: 200% 100%;
  animation: shimmer 1.5s infinite;
  border-radius: 6px;
}

.stat-row {
  display: flex; align-items: baseline; gap: 0.5rem;
  animation: countUp 0.4s var(--ease) both;
}
.stat-val { font-family: var(--font-num); font-size: 1.4rem; font-weight: 700; color: #fff; letter-spacing: -0.02em; }
.stat-lbl { font-family: var(--font-mono); font-size: 0.72rem; color: rgba(255,255,255,0.35); letter-spacing: 0.1em; text-transform: uppercase; }

.js-plotly-plot .plotly { border-radius: var(--r) !important; }

.mm-stock-row {
  cursor: pointer;
  transition: background 0.15s;
}
.mm-stock-row:hover {
  background: rgba(255,255,255,0.06) !important;
}

.news-card {
  background: rgba(255,255,255,0.025);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 12px;
  padding: 1.2rem 1.4rem;
  margin-bottom: 0.75rem;
  transition: background 0.22s ease, border-color 0.22s ease, transform 0.22s ease;
  position: relative;
  overflow: hidden;
}
.news-card::after {
  content: '';
  position: absolute; top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,0.12), transparent);
}
.news-card:hover {
  background: rgba(255,255,255,0.045);
  border-color: rgba(255,255,255,0.16);
  transform: translateY(-2px);
  box-shadow: 0 8px 32px rgba(0,0,0,0.45);
}
.news-card-headline {
  font-family: 'Cormorant Garamond', serif;
  font-size: 1.05rem;
  font-weight: 600;
  color: rgba(255,255,255,0.92);
  line-height: 1.45;
  margin-bottom: 0.45rem;
  letter-spacing: -0.01em;
}
.news-card-meta {
  font-family: 'DM Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: rgba(255,255,255,0.28);
  margin-bottom: 0.55rem;
  display: flex;
  align-items: center;
  gap: 0.6rem;
}
.news-card-meta::before {
  content: '';
  display: inline-block;
  width: 5px; height: 5px;
  background: rgba(255,255,255,0.2);
  border-radius: 50%;
}
.news-card-summary {
  font-family: 'DM Mono', monospace;
  font-size: 0.8rem;
  color: rgba(255,255,255,0.38);
  line-height: 1.75;
  margin-bottom: 0.65rem;
}
.news-card-link {
  font-family: 'DM Mono', monospace;
  font-size: 0.72rem;
  color: rgba(255,255,255,0.35);
  text-decoration: none;
  letter-spacing: 0.07em;
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  transition: color 0.18s ease;
}
.news-card-link:hover { color: rgba(255,255,255,0.75); }

.wl-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  background: rgba(255,255,255,0.025);
  border: 1px solid rgba(255,255,255,0.07);
  border-radius: 10px;
  padding: 0.7rem 0.95rem;
  margin-bottom: 0.5rem;
  transition: background 0.2s ease, border-color 0.2s ease;
  gap: 0.5rem;
}
.wl-row:hover {
  background: rgba(255,255,255,0.045);
  border-color: rgba(255,255,255,0.13);
}
.wl-ticker {
  font-family: 'Inter', sans-serif;
  font-weight: 700;
  font-size: 0.9rem;
  color: #fff;
  letter-spacing: 0.03em;
  min-width: 90px;
}
.wl-price {
  font-family: 'Inter', sans-serif;
  font-weight: 600;
  font-size: 0.9rem;
  color: rgba(255,255,255,0.82);
  letter-spacing: -0.01em;
  flex: 1;
  text-align: right;
  padding-right: 1rem;
}
.wl-chg {
  font-family: 'Inter', sans-serif;
  font-weight: 600;
  font-size: 0.82rem;
  min-width: 80px;
  text-align: right;
  padding-right: 1rem;
}
.wl-meta {
  font-family: 'DM Mono', monospace;
  font-size: 0.7rem;
  color: rgba(255,255,255,0.3);
  min-width: 60px;
  text-align: right;
  padding-right: 1rem;
}

.greeting-block { animation: fadeUp 0.6s ease both; }
.greeting-time {
  font-family: 'DM Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: rgba(255,255,255,0.25);
  margin-bottom: 0.3rem;
}
.greeting-text {
  font-family: 'Cormorant Garamond', serif;
  font-size: clamp(1.4rem, 2.5vw, 1.9rem);
  font-weight: 600;
  color: rgba(255,255,255,0.88);
  letter-spacing: -0.01em;
  margin-bottom: 0.15rem;
}

.chartline-footer {
  position: fixed;
  bottom: 0;
  left: 0;
  right: 0;
  z-index: 990;
  background: rgba(4, 4, 4, 0.97);
  border-top: 1px solid rgba(255,255,255,0.06);
  padding: 0.55rem 2rem;
  display: flex;
  align-items: center;
  justify-content: center;
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
}
.chartline-footer span {
  font-family: 'DM Mono', monospace;
  font-size: 0.72rem;
  font-weight: 500;
  color: rgba(255,255,255,0.28);
  letter-spacing: 0.08em;
  white-space: nowrap;
}

.scan-progress-text {
  font-family: 'DM Mono', monospace;
  font-size: 0.76rem;
  color: rgba(255,255,255,0.45);
  letter-spacing: 0.1em;
  text-align: center;
  margin-top: 0.5rem;
  animation: fadeIn 0.3s ease both;
}

div.st-key-topnav [data-testid="stButton"] button[data-testid^="stBaseButton"] {
  background: rgba(255,255,255,0.05) !important; color: rgba(255,255,255,0.78) !important;
  border: 1px solid rgba(255,255,255,0.12) !important; border-radius: 10px !important;
  font-family: var(--font-mono) !important; font-size: 0.82rem !important;
  padding: 0.55rem 0.8rem !important; white-space: nowrap;
  text-transform: none !important; letter-spacing: 0.03em !important;
}
div.st-key-topnav [data-testid="stButton"] button[data-testid^="stBaseButton"]:hover {
  background: rgba(255,255,255,0.13) !important; color: #fff !important;
}
div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
  background: #fff !important; color: #000 !important; font-weight: 700 !important;
}
div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-primary"] p { color: #000 !important; }
div.st-key-topnav { margin-top: 0.75rem; }   /* breathing room below the logo */

/* ── READABLE WIDGET TEXT ── */
:root { color-scheme: dark; }
.stApp [data-testid="stButton"] button:not([data-testid*="primary"]):not(:disabled) { -webkit-text-fill-color: currentColor; }
.stApp :is([data-testid="stButton"], [data-testid="stFormSubmitButton"], [data-testid="stDownloadButton"]) button :is(p, span, div) {
  color: inherit !important; -webkit-text-fill-color: currentColor !important; }
.stApp [data-testid="stButton"] button, .stApp [data-testid="stFormSubmitButton"] button, .stApp [data-testid="stDownloadButton"] button,
[data-testid="stFileUploader"] button {
  background: #fff !important; color: #000 !important; -webkit-text-fill-color: #000 !important; }
.stApp div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-secondary"] {
  background: #111 !important; color: #fff !important; -webkit-text-fill-color: #fff !important; }
.stApp div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:hover { background: #2a2a2a !important; }
[data-testid="stFileUploader"] button * { color: #000 !important; }
[data-testid="stSelectbox"] > div > div, [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [role="group"], [data-baseweb="input"], [data-baseweb="base-input"],
[data-testid="stChatInput"] > div, [data-testid="stFileUploaderDropzone"] {
  background-color: #111 !important; }
[data-testid="stSelectbox"] *, [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button, [data-testid="stChatInput"] textarea {
  color: #fff !important; -webkit-text-fill-color: #fff !important; }
[data-testid="stSelectbox"] input { background: transparent !important; }
[data-testid="stTextInput"] :is(div, input), [data-testid="stNumberInput"] :is(div, input),
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"] { background-color: #111 !important; }
.stApp div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
.stApp div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
  background: #fff !important; color: #000 !important; -webkit-text-fill-color: #000 !important; }
.stApp input::placeholder, .stApp textarea::placeholder {
  color: rgba(255,255,255,0.6) !important; -webkit-text-fill-color: rgba(255,255,255,0.6) !important; }
[data-baseweb="popover"] ul, [data-baseweb="menu"], [data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxPopover"], [role="listbox"] { background: #111 !important; }
[role="option"], [role="option"] * { color: #fff !important; -webkit-text-fill-color: #fff !important; }
[role="option"]:hover, [role="option"][aria-selected="true"], [role="option"][data-focused="true"] { background: #2a2a2a !important; }
[data-testid="stFileUploader"] :is(small, span, p), [data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label p { color: rgba(255,255,255,0.75) !important; }
[data-testid="stFileUploader"] button :is(span, p) { color: #000 !important; }

/* ── BRUTALIST MENU BUTTONS ── */
.stApp div.st-key-topnav { flex-wrap: nowrap !important; gap: 0.65rem !important; overflow-x: auto; padding: 4px 6px 8px 0; }
.stApp div.st-key-topnav > div { flex: 1 0 auto !important; width: auto !important; min-width: 0 !important; }
html body .stApp div.st-key-topnav [data-testid="stButton"] button[data-testid^="stBaseButton"] {
  width: 100% !important; min-height: 36px !important; padding: 0.2rem 0.55rem !important;
  background: #fff !important; border: 2px solid #fff !important; border-radius: 0 !important;
  box-shadow: 5px 5px 0 #ef4444 !important; transform: none !important; animation: none !important;
  color: #000 !important; -webkit-text-fill-color: #000 !important; text-transform: none !important; }
html body .stApp div.st-key-topnav [data-testid="stButton"] button[data-testid^="stBaseButton"] p {
  font-family: 'Inter', sans-serif !important; font-weight: 800 !important; letter-spacing: 0 !important;
  font-size: clamp(0.6rem, 0.7vw, 0.78rem) !important; white-space: nowrap !important;
  color: #000 !important; -webkit-text-fill-color: #000 !important; }
html body .stApp div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-secondary"]:is(:hover, :focus-visible) { background: #fef08a !important; border-color: #fef08a !important; }
html body .stApp div.st-key-topnav [data-testid="stButton"] button[data-testid="stBaseButton-primary"] { background: #facc15 !important; border-color: #facc15 !important; }
</style>
""", unsafe_allow_html=True)


def flat_html(s):
    """Remove indentation and blank lines so Streamlit never shows HTML as text."""
    return " ".join(line.strip() for line in s.splitlines() if line.strip())


# ── HELPERS ────────────────────────────────────────────────────────────────────
def finished_days(df):
    """Drop today's candle while it is still forming (before 3:45 PM IST)."""
    now = datetime.now(pytz.timezone("Asia/Kolkata"))
    if not df.empty and df.index[-1].date() == now.date() and now.strftime("%H:%M") < "15:45":
        return df.iloc[:-1]
    return df


# ── ML PRICE PREDICTION (same logic as fast.py) ────────────────────────────────
def predict_price(df):
    """Train 5 models on 5 years of daily prices and forecast the next close."""
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    # ── Feature engineering ──
    df["MA7"]   = df["Close"].rolling(window=7).mean()
    df["MA21"]  = df["Close"].rolling(window=21).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["Return"]     = df["Close"].pct_change()
    df["Range"]      = df["High"] - df["Low"]
    df["Volatility"] = df["Close"].rolling(window=7).std()

    def calculate_rsi(close, period=14):
        change = close.diff()
        gain = change.clip(lower=0)
        loss = -change.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    df["RSI"] = calculate_rsi(df["Close"])

    features = ["Open", "High", "Low", "Close", "Volume", "MA7", "MA21",
                "EMA20", "Return", "Range", "Volatility", "RSI"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=features)
    # newest day's row: used to predict the NEXT trading day
    latest_features = df[features].iloc[[-1]]
    tc = float(df["Close"].iloc[-1])

    # target = next trading day's % change (0.01 = 1%), so tree and KNN
    # models are not stuck inside the old price range
    df["Target"] = df["Close"].shift(-1) / df["Close"] - 1
    df = df.dropna(subset=["Target"])
    X = df[features]
    y = df["Target"]

    # ── Chronological 80/20 split ──
    split_index = int(len(X) * 0.80)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    if len(X_train) < 10 or len(X_test) == 0:
        raise ValueError("Not enough historical data to train and test the models.")

    tscv = TimeSeriesSplit(n_splits=3)

    def tuned(model, grid):
        return GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("model", model)]),
            grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)

    models = {
        "Linear Regression": Pipeline([("scaler", StandardScaler()),
                                       ("model", LinearRegression())]),
        "Decision Tree": tuned(DecisionTreeRegressor(random_state=42), {
            "model__max_depth": [5, 10, 15],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2]}),
        "Random Forest": tuned(RandomForestRegressor(random_state=42), {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10],
            "model__min_samples_split": [2, 5]}),
        "Gradient Boosting": tuned(GradientBoostingRegressor(random_state=42), {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5]}),
        "KNN": tuned(KNeighborsRegressor(), {
            "model__n_neighbors": [3, 5, 7],
            "model__weights": ["uniform", "distance"]}),
    }

    # ── Train and evaluate ──
    def scores(name, predicted, next_price):
        mse = mean_squared_error(y_test, predicted)
        return {"Model": name,
                "R2 Score": round(r2_score(y_test, predicted), 4),
                "MAE": round(mean_absolute_error(y_test, predicted), 6),
                "MSE": round(mse, 6),
                "RMSE": round(np.sqrt(mse), 6),
                "Predicted Price": round(float(next_price), 2)}

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        row = scores(name, model.predict(X_test),
                     tc * (1 + model.predict(latest_features)[0]))
        # validation MAE: time-ordered folds inside the training data only
        if isinstance(model, GridSearchCV):
            val_mae = -model.best_score_
        else:   # Linear Regression has no grid search
            val_mae = -cross_val_score(model, X_train, y_train, cv=tscv,
                                       scoring="neg_mean_absolute_error").mean()
        row["Validation MAE"] = round(val_mae, 6)
        results.append(row)
    results_df = pd.DataFrame(results)

    # Baseline: tomorrow's close = today's close (0% change)
    baseline = scores("Baseline (today's close)", np.zeros(len(y_test)), tc)
    baseline["Validation MAE"] = round(np.mean(
        [y_train.iloc[fold].abs().mean() for _, fold in tscv.split(X_train)]), 6)

    # Best model = lowest validation MAE (test data is kept for reporting only)
    best_index = results_df["Validation MAE"].idxmin()
    best_n = results_df.loc[best_index, "Model"]

    price = results_df.loc[best_index, "Predicted Price"]
    return {
        # used by the AI Trade Plan (same names as fast.py)
        "facts": {"best_model": best_n, "price": round(tc, 2), "forecast": float(price),
                  "r2": float(results_df.loc[best_index, "R2 Score"]),
                  "model_mae": float(results_df.loc[best_index, "MAE"]),
                  "baseline_mae": float(baseline["MAE"])},
        # used by the AI Predict page
        "tc": tc, "results": results, "baseline": baseline,
    }


# ── AI TRADE PLAN AGENTS (LangChain + LangGraph, sequential) ───────────────────
@st.cache_resource
def get_trade_agent():
    """START -> ml -> market -> decision -> risk_agent -> planner_agent"""
    llm = ChatGroq(model="openai/gpt-oss-120b", api_key=GROQ_API_KEY)

    # 1. ML result: best_model, price, forecast, r2, model_mae, baseline_mae
    def ml_node(state: TradeState):
        return {"facts": state["ml"]}

    # 2. Market data: trend (SMA), momentum (RSI) and volatility (ATR)
    def market_node(state: TradeState):
        df = finished_days(get_stock_data_robust(state["stock"], "1y", "1d")).dropna(subset=["Close"])
        close = df["Close"]
        sma = close.tail(20).mean()                      # average price of last 20 days
        change = close.diff()                            # RSI(14), same as the other pages
        gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        loss = -change.clip(upper=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        rsi = 100 * gain / (gain + loss) if gain + loss else 50
        previous = close.shift(1)                        # ATR = average daily price movement
        movement = (df["High"] - df["Low"]).combine((df["High"] - previous).abs(), max)
        movement = movement.combine((df["Low"] - previous).abs(), max)
        atr = movement.tail(14).mean()

        if close.iloc[-1] > sma and rsi >= 50:
            trend = "Bullish"
        elif close.iloc[-1] < sma and rsi < 50:
            trend = "Bearish"
        else:
            trend = "Mixed"

        return {"facts": {**state["facts"], "sma20": round(float(sma), 2),
                          "rsi": round(float(rsi), 1), "atr": round(float(atr), 2), "trend": trend}}

    # 3. Decision (made by Python, not by AI)
    def decision_node(state: TradeState):
        f = state["facts"]
        change = (f["forecast"] / f["price"] - 1) * 100

        if f["model_mae"] >= f["baseline_mae"]:
            decision = "NO TRADE - model is not reliable"
        elif change > 0.3 and f["trend"] == "Bullish":
            decision = "POTENTIAL BUY"
        elif change < -0.3 and f["trend"] == "Bearish":
            decision = "AVOID ENTRY"
        else:
            decision = "WAIT"

        f = {**f, "decision": decision}
        if decision == "POTENTIAL BUY":                  # risk 1.5 ATR to gain 3 ATR (1:2)
            f["stop_loss"] = round(f["price"] - 1.5 * f["atr"], 2)
            f["target"] = round(f["price"] + 3 * f["atr"], 2)
        return {"facts": f}

    # AGENT 1: checks the model
    def risk_agent(state: TradeState):
        prompt = f"In 2 simple sentences, say how reliable this model is (lower MAE is better): {state['facts']}"
        return {"risk": llm.invoke(prompt).content}

    # AGENT 2: explains the plan
    def planner_agent(state: TradeState):
        prompt = ("Explain this trade plan to a beginner in under 100 words. Do not change the decision or "
                  f"invent numbers. Say it is not financial advice. {state['facts']} Risk: {state['risk']}")
        return {"plan": llm.invoke(prompt).content}

    graph = StateGraph(TradeState)
    graph.add_sequence([ml_node, market_node, decision_node, risk_agent, planner_agent])
    graph.add_edge(START, "ml_node")
    return graph.compile()


# ── CANDLESTICK PATTERNS: shared helpers (from patterns.py) ────────────────────
# the folder of your pattern files is used for the model if it exists
MODEL_DIR = os.path.join(APP_DIR, "PATTERN") if os.path.isdir(os.path.join(APP_DIR, "PATTERN")) else APP_DIR
DATASET_FILE = os.path.join(MODEL_DIR, "dataset.npz")
MODEL_FILE = os.path.join(MODEL_DIR, "pattern_cnn.keras")

names = ["No Pattern", "Doji", "Bearish Engulfing", "Bullish Engulfing",
         "Morning Star", "Evening Star", "Hammer", "Shooting Star"]
PATTERN_COLORS = {
    "Morning Star": "#22c55e", "Bullish Engulfing": "#22c55e", "Hammer": "#22c55e",
    "Evening Star": "#ef4444", "Bearish Engulfing": "#ef4444", "Shooting Star": "#ef4444",
    "Doji": "#d4af37",
}


# pattern: (example candles as (open, high, low, close), simple explanation)
PATTERN_INFO = {
    "Doji": ([(50, 80, 20, 51)],
             "Price opened and closed almost at the same level. Buyers and sellers are unsure, "
             "so wait for the next candle."),
    "Hammer": ([(72, 80, 20, 78)],
               "Price fell a lot, but buyers pushed it back up. After a fall, this can mean the price may go up."),
    "Shooting Star": ([(28, 80, 20, 22)],
                      "Price rose a lot, but sellers pushed it back down. After a rise, this can mean "
                      "the price may go down."),
    "Bullish Engulfing": ([(60, 66, 40, 45), (42, 74, 38, 70)],
                          "A big green candle covers the red one before it. Buyers took control, "
                          "so the price may go up."),
    "Bearish Engulfing": ([(40, 60, 34, 55), (58, 62, 26, 30)],
                          "A big red candle covers the green one before it. Sellers took control, "
                          "so the price may go down."),
    "Morning Star": ([(80, 85, 35, 40), (32, 36, 26, 30), (42, 75, 40, 72)],
                     "A big fall, a small pause, then a strong rise. The fall may be ending "
                     "and the price may go up."),
    "Evening Star": ([(30, 75, 25, 70), (78, 84, 74, 80), (68, 70, 35, 38)],
                     "A big rise, a small pause, then a strong fall. The rise may be ending "
                     "and the price may go down."),
}


def pattern_card(row, is_latest):
    """Drawing and simple explanation of one pattern."""
    candles, text = PATTERN_INFO[row["pattern"]]
    drawing, x = "", 100 - 22 * (len(candles) - 1)
    for o, h, l, c in candles:
        colour = "#22c55e" if c >= o else "#ef4444"
        drawing += (f'<line x1="{x}" y1="{100 - h}" x2="{x}" y2="{100 - l}" stroke="{colour}" stroke-width="3"/>'
                    f'<rect x="{x - 13}" y="{100 - max(o, c)}" width="26" height="{max(abs(c - o), 3)}" '
                    f'rx="2" fill="{colour}"/>')
        x += 44
    when = "Latest candle" if is_latest else "Last pattern seen"
    return flat_html(f"""
<div style="background:#0c0c0c;border:1px solid #262626;border-radius:12px;padding:0.9rem 1rem;margin-top:0.8rem;">
  <div style="font:0.68rem 'DM Mono',monospace;color:#999;text-transform:uppercase;">{when} · {row["date"]:%d %b} · {len(candles)} candle{"s" if len(candles) > 1 else ""}</div>
  <div style="font:700 1.15rem 'Inter',sans-serif;color:{PATTERN_COLORS[row["pattern"]]};">{row["pattern"]}</div>
  <svg viewBox="0 0 200 100" style="width:100%;height:130px;margin:0.6rem 0;">{drawing}</svg>
  <div style="font:0.88rem/1.5 'Inter',sans-serif;color:#ddd;">{text}</div>
  <div style="font:0.7rem 'DM Mono',monospace;color:#777;margin-top:0.5rem;">Example drawing · not a sure signal</div>
</div>""")


def clean(df):
    """Remove missing, zero, flat (holiday) and impossible candles."""
    if df.empty:
        return df
    df = df[["Open", "High", "Low", "Close"]].dropna()
    good = ((df > 0).all(axis=1) & (df["High"] > df["Low"])
            & (df["High"] >= df[["Open", "Close"]].max(axis=1) * 0.999)
            & (df["Low"] <= df[["Open", "Close"]].min(axis=1) * 1.001))
    return df[good]


def find_pattern(c):
    """c = 5 candles of [Open, High, Low, Close]. Returns a number from 0 to 7."""
    open1, high1, low1, close1 = c[-3]
    open2, high2, low2, close2 = c[-2]
    open3, high3, low3, close3 = c[-1]

    body1, body2, body3 = abs(close1 - open1), abs(close2 - open2), abs(close3 - open3)
    total1, total3 = high1 - low1, high3 - low3
    upper = high3 - max(open3, close3)      # upper wick of last candle
    lower = min(open3, close3) - low3       # lower wick of last candle

    going_down = close2 < c[0][3]           # simple trend check
    going_up = close2 > c[0][3]
    middle1 = (open1 + close1) / 2
    star = body1 >= 0.5 * total1 and body2 <= 0.3 * body1
    small = body3 >= 0.1 * total3           # body is small but not a doji

    if close1 < open1 and star and close3 > open3 and close3 > middle1 and going_down:
        return 4    # Morning Star
    if close1 > open1 and star and close3 < open3 and close3 < middle1 and going_up:
        return 5    # Evening Star
    if (close2 < open2 and close3 > open3 and open3 <= close2
            and close3 >= open2 and body3 > body2 and going_down):
        return 3    # Bullish Engulfing
    if (close2 > open2 and close3 < open3 and open3 >= close2
            and close3 <= open2 and body3 > body2 and going_up):
        return 2    # Bearish Engulfing
    if small and lower >= 2 * body3 and upper <= 0.5 * body3 and going_down:
        return 6    # Hammer
    if small and upper >= 2 * body3 and lower <= 0.5 * body3 and going_up:
        return 7    # Shooting Star
    if body3 <= 0.05 * total3:
        return 1    # Doji
    return 0


def draw_picture(c):
    """Draw 5 candles as a picture (96 high, 40 wide) for the CNN."""
    picture = Image.new("RGB", (40, 96), "black")
    highest = max(candle[1] for candle in c)
    lowest = min(candle[2] for candle in c)
    draw = ImageDraw.Draw(picture)
    for i, candle in enumerate(c):
        o_y, h_y, l_y, c_y = [round((highest - p) / (highest - lowest) * 95) for p in candle]
        color = "green" if candle[3] >= candle[0] else "red"
        x = 3 + i * 8
        draw.line((x, h_y, x, l_y), fill=color)
        draw.rectangle((x - 2, min(o_y, c_y), x + 2, max(o_y, c_y)), fill=color)
    return np.array(picture)


# ── STEP 1: make dataset.npz (from dataset.py) ─────────────────────────────────
def make_dataset():
    MAX_PER_PATTERN = 4000      # limit for learning pictures only

    symbols = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BSE BAJAJ-AUTO BAJFINANCE BAJAJFINSV
    BEL BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK
    HDFCLIFE HINDALCO HINDUNILVR ICICIBANK ITC INFY INDIGO JSWSTEEL JIOFIN KOTAKBANK LT M&M
    MARUTI MAXHEALTH NTPC NESTLEIND ONGC POWERGRID RELIANCE SBILIFE SHRIRAMFIN SBIN
    SUNPHARMA TCS TATACONSUM TMPV TATASTEEL TECHM TITAN TRENT ULTRACEMCO""".split()

    groups = {"train": [], "val": [], "test": []}
    bar = st.progress(0.0, "Downloading prices…")
    for number, symbol in enumerate(symbols, 1):
        bar.progress(number / len(symbols), f"Downloading {symbol}…")
        try:
            df = clean(yf.Ticker(symbol + ".NS").history(period="max", auto_adjust=False))
        except Exception:
            continue
        if len(df) < 100:
            continue

        prices = df.values
        a, b = int(len(prices) * 0.7), int(len(prices) * 0.8)
        # oldest 70% = learning, next 10% = checking, newest 20% = exam (no overlap)
        for part, block in [("train", prices[:a]), ("val", prices[a:b]), ("test", prices[b:])]:
            groups[part] += [block[i:i + 5] for i in range(len(block) - 4)]
    bar.empty()

    if not groups["train"]:
        st.error("No data downloaded. Check your internet.")
        return

    random.seed(42)
    random.shuffle(groups["train"])
    saved, counts = {}, {}
    with st.spinner("Drawing pictures…"):
        for part in groups:
            X, y, count = [], [], [0] * 8
            for group in groups[part]:
                answer = find_pattern(group)
                limit = 30000 if answer == 0 else MAX_PER_PATTERN
                if part == "train" and count[answer] >= limit:
                    continue
                count[answer] += 1
                X.append(draw_picture(group))
                y.append(answer)
            counts[part] = count
            saved["X_" + part] = np.array(X)
            saved["y_" + part] = np.array(y)
        np.savez_compressed(DATASET_FILE, **saved)

    st.dataframe(pd.DataFrame(counts, index=names), width="stretch")
    st.success("Saved dataset.npz")


# ── STEP 2: make pattern_cnn.keras (from train.py) ─────────────────────────────
def train_model():
    layers, callbacks = tf.keras.layers, tf.keras.callbacks
    tf.keras.utils.set_random_seed(42)

    # 1. LOAD THE PICTURES
    data = np.load(DATASET_FILE)
    if "X_val" not in data.files:
        st.warning("This dataset.npz is old. Run Step 1 again.")
        return
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    st.write(f"Learning: {len(X_train):,} · Checking: {len(X_val):,} · Exam: {len(X_test):,}")

    # 2. BUILD THE CNN
    cnn = tf.keras.Sequential([layers.Input(shape=(96, 40, 3)), layers.Rescaling(1 / 255)])
    for filters in [32, 64, 128]:
        cnn.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        cnn.add(layers.BatchNormalization())
        cnn.add(layers.MaxPooling2D(2))
    cnn.add(layers.Flatten())
    cnn.add(layers.Dense(128, activation="relu"))
    cnn.add(layers.Dropout(0.4))
    cnn.add(layers.Dense(8, activation="softmax"))
    cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    # 3. TRAIN
    stop = [callbacks.ReduceLROnPlateau(factor=0.5, patience=2),
            callbacks.EarlyStopping(patience=6, restore_best_weights=True)]
    with st.spinner("Training… see progress in the terminal"):
        cnn.fit(X_train, y_train, validation_data=(X_val, y_val),
                epochs=40, batch_size=64, callbacks=stop, verbose=2)

        # 4. EXAM ON THE NEWEST DATA (real mix of patterns)
        predicted = np.argmax(cnn.predict(X_test, batch_size=256, verbose=0), axis=1)

    st.success(f"Accuracy: {float(np.mean(predicted == y_test)) * 100:.1f}%")
    report = classification_report(y_test, predicted, labels=list(range(8)), target_names=names,
                                   zero_division=0, output_dict=True)
    st.write("Score of each pattern")
    st.dataframe(pd.DataFrame([report[n] for n in names], index=names).round(2), width="stretch")
    st.write("Confusion matrix (rows = true, columns = CNN)")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, predicted, labels=list(range(8))),
                              index=names, columns=names), width="stretch")

    # 5. SAVE
    cnn.save(MODEL_FILE)
    load_pattern_model.clear()
    st.success("Saved pattern_cnn.keras")


# ── STEP 3: predict (from predict.py) ──────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pattern_model():
    try:
        return tf.keras.models.load_model(MODEL_FILE)
    except Exception:
        return None


def get_candles(stock):
    """1 year of finished daily candles (for scanning) and the chart data."""
    raw = yf.Ticker(stock).history(period="1y", auto_adjust=False)
    df = clean(raw)
    if df.empty:
        return df, df
    chart = df.assign(Volume=raw.loc[df.index, "Volume"])   # the chart also needs volume
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    if df.index[-1].date() == now.date() and now.strftime("%H:%M") < "15:45":
        df = df.iloc[:-1]       # today's candle is not finished
    if chart.index.tz is not None:
        chart.index = chart.index.tz_localize(None)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df, chart


def scan_patterns(df, cnn=None):
    """Pattern of each of the last 60 candles (newest is last)."""
    windows = [df.values[i - 4:i + 1] for i in range(len(df) - 60, len(df))]
    chances = None
    if cnn is not None:
        chances = cnn.predict(np.array([draw_picture(w) for w in windows]), verbose=0)

    rows = []
    for n, window in enumerate(windows):
        row = {"date": df.index[len(df) - 60 + n], "pattern": names[find_pattern(window)],
               "cnn": "Not trained", "sure": 0}
        if chances is not None:
            row["cnn"] = names[int(np.argmax(chances[n]))]
            row["sure"] = round(float(chances[n].max()) * 100)
        rows.append(row)
    return rows


@st.cache_resource(show_spinner=False)
def load_finbert():
    if hf_pipeline is None:
        raise ImportError("transformers is not installed")
    return hf_pipeline("sentiment-analysis", model="ProsusAI/finbert")


# ── CONSTANTS ──────────────────────────────────────────────────────────────────
NIFTY50_STOCKS = [
    "ADANIENT.NS","ADANIPORTS.NS","APOLLOHOSP.NS","ASIANPAINT.NS","AXISBANK.NS",
    "BAJAJ-AUTO.NS","BAJAJFINSV.NS","BAJFINANCE.NS","BEL.NS","BHARTIARTL.NS",
    "BSE.NS","CIPLA.NS","COALINDIA.NS","DRREDDY.NS","EICHERMOT.NS",
    "ETERNAL.NS","GRASIM.NS","HCLTECH.NS","HDFCBANK.NS","HDFCLIFE.NS",
    "HINDALCO.NS","HINDUNILVR.NS","ICICIBANK.NS","INDIGO.NS","INFY.NS",
    "ITC.NS","JIOFIN.NS","JSWSTEEL.NS","KOTAKBANK.NS","LT.NS",
    "M&M.NS","MARUTI.NS","MAXHEALTH.NS","NESTLEIND.NS","NTPC.NS",
    "ONGC.NS","POWERGRID.NS","RELIANCE.NS","SBILIFE.NS","SBIN.NS",
    "SHRIRAMFIN.NS","SUNPHARMA.NS","TATACONSUM.NS","TATASTEEL.NS","TCS.NS",
    "TECHM.NS","TITAN.NS","TMPV.NS","TRENT.NS","ULTRACEMCO.NS",
]

TICKER_MAP = {
    "NIFTY 50": "^NSEI",
    "SENSEX":   "^BSESN",
    **{s.replace(".NS",""): s for s in NIFTY50_STOCKS},
}


# ── DATA FETCHERS ──────────────────────────────────────────────────────────────
# Current Nifty 50 (after the 30 Sep 2026 change), grouped by the industry column
# of NSE's official ind_nifty50list.csv.
# Used by the dashboard and ticker. Update this when the index is reshuffled.
NIFTY50_SECTORS = {
    "Financial Services": ["AXISBANK", "BAJAJFINSV", "BAJFINANCE", "BSE", "HDFCBANK", "HDFCLIFE", "ICICIBANK",
                   "JIOFIN", "KOTAKBANK", "SBILIFE", "SBIN", "SHRIRAMFIN"],
    "Information Technology":         ["HCLTECH", "INFY", "TCS", "TECHM"],
    "Oil Gas & Consumable Fuels":  ["COALINDIA", "ONGC", "RELIANCE"],
    "Automobile and Auto Components":       ["BAJAJ-AUTO", "EICHERMOT", "M&M", "MARUTI", "TMPV"],
    "Fast Moving Consumer Goods":       ["HINDUNILVR", "ITC", "NESTLEIND", "TATACONSUM"],
    "Healthcare": ["APOLLOHOSP", "CIPLA", "DRREDDY", "MAXHEALTH", "SUNPHARMA"],
    "Metals & Mining":     ["ADANIENT", "HINDALCO", "JSWSTEEL", "TATASTEEL"],
    "Consumer Durables":   ["ASIANPAINT", "TITAN"],
    "Consumer Services": ["ETERNAL", "TRENT"],
    "Construction": ["LT"],
    "Construction Materials":     ["GRASIM", "ULTRACEMCO"],
    "Capital Goods": ["BEL"],
    "Power":      ["NTPC", "POWERGRID"],
    "Services":   ["ADANIPORTS", "INDIGO"],
    "Telecommunication":    ["BHARTIARTL"],
}
NIFTY50_CURRENT = sorted(n for names in NIFTY50_SECTORS.values() for n in names)
assert len(NIFTY50_CURRENT) == len(set(NIFTY50_CURRENT)) == 50, "Nifty 50 list must hold 50 different stocks"
SECTOR_LABELS = {
    "Financial Services": "Financials", "Information Technology": "IT", "Oil Gas & Consumable Fuels": "Oil & Gas",
    "Automobile and Auto Components": "Auto", "Fast Moving Consumer Goods": "FMCG", "Metals & Mining": "Metals",
    "Consumer Durables": "Durables", "Consumer Services": "Consumer Svc", "Construction Materials": "Cement",
    "Capital Goods": "Cap. Goods", "Telecommunication": "Telecom",
}


def fetch_daily(symbol, period):
    """Daily rows with a valid close, from the shared price table. None if unavailable."""
    h = get_stock_data_robust(symbol, period, "1d")
    return h if len(h) >= 2 else None


@st.cache_data(ttl=60)
def get_market_snapshot():
    quotes, nifty, day = {}, [], None
    symbols = [("NIFTY 50", "^NSEI"), ("SENSEX", "^BSESN")] + [(n, f"{n}.NS") for n in NIFTY50_CURRENT]
    for name, sym in symbols:
        h = fetch_daily(sym, "2y" if sym == "^NSEI" else "5d")
        if h is None:
            continue
        prev, last = float(h["Close"].iloc[-2]), float(h["Close"].iloc[-1])
        quotes[name] = (last, (last / prev - 1) * 100, h.index[-1].date())
        if sym == "^NSEI":
            closes = [float(v) for v in h["Close"]]
            nifty = [(d.date(), c, (c / p - 1) * 100)
                     for d, p, c in zip(h.index[1:], closes, closes[1:])]
            if "High" in h and "Low" in h:
                day = (float(h["High"].iloc[-1]), float(h["Low"].iloc[-1]))
    # second attempt, with a longer window, for stocks that are missing or out of date
    latest = max((q[2] for q in quotes.values()), default=None)
    for name in NIFTY50_CURRENT:
        if name not in quotes or quotes[name][2] != latest:
            h = fetch_daily(f"{name}.NS", "1mo")
            if h is not None:
                prev, last = float(h["Close"].iloc[-2]), float(h["Close"].iloc[-1])
                quotes[name] = (last, (last / prev - 1) * 100, h.index[-1].date())
    try:
        fetched_at = load_daily("^NSEI")[1]   # when the prices were actually downloaded
    except Exception:
        fetched_at = datetime.now(pytz.timezone("Asia/Kolkata"))
    return {"quotes": quotes, "nifty": nifty, "day": day, "fetched_at": fetched_at}


def get_ticker_data():
    return [(name, q[0], q[1]) for name, q in get_market_snapshot()["quotes"].items()]

# ── SAFE yfinance FETCH ────────────────────────────────────────────────────────
def safe_fetch(ticker_obj, period, interval):
    """
    Safely fetch yfinance history. Flattens MultiIndex columns.
    Falls back gracefully on Render where some intervals are blocked.
    """
    try:
        df = ticker_obj.history(period=period, interval=interval, auto_adjust=False, timeout=20)
        if df is None or (hasattr(df, 'empty') and df.empty):
            return pd.DataFrame()
        # Flatten MultiIndex columns (common with newer yfinance on Render)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        # Drop duplicate column names if any
        df = df.loc[:, ~df.columns.duplicated()]
        return df
    except Exception:
        return pd.DataFrame()


def safe_fetch_download(sym, period, interval):
    """
    Use yf.download as fallback with proper MultiIndex handling.
    Returns cleaned DataFrame or empty DataFrame.
    """
    try:
        df = yf.download(sym, period=period, interval=interval,
                         auto_adjust=False, progress=False, timeout=20)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        return df
    except Exception:
        return pd.DataFrame()


def safe_info(ticker_obj):
    """Safely fetch ticker info, returns empty dict on error."""
    try:
        info = ticker_obj.info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def _fetch_prices(sym, period, interval):
    """Raw yfinance request. Unadjusted prices, the same as quoted on the exchange."""
    df = safe_fetch(yf.Ticker(sym), period, interval)
    if df.empty:
        df = safe_fetch_download(sym, period, interval)
    rename_map = {c: c.title() for c in df.columns
                  if c.lower() in ('open', 'high', 'low', 'close', 'volume')}
    if rename_map:
        df = df.rename(columns=rename_map)
    if 'Close' in df.columns:
        df = df.dropna(subset=['Close'])
    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_daily(sym):
    """5 years of daily prices: the ONE price table that every page reads."""
    df = _fetch_prices(sym, "5y", "1d")
    if df.empty:
        raise ValueError(f"No price data for {sym}.")   # failures are not cached
    return df, datetime.now(pytz.timezone("Asia/Kolkata"))


def get_stock_data_robust(sym, period, interval):
    """
    Single entry point for price data.
    Daily, weekly and monthly candles are all cut from load_daily(), so every
    page shows the same numbers. Only intraday and "max" are requested separately.
    """
    if interval not in ("1d", "1wk", "1mo") or period == "max":
        return _fetch_prices(sym, period, interval)
    try:
        df, _ = load_daily(sym)
    except Exception:
        return pd.DataFrame()
    if period == "5d":
        df = df.tail(5)
    elif period != "5y":
        offset = {"1mo": pd.DateOffset(months=1), "3mo": pd.DateOffset(months=3), "6mo": pd.DateOffset(months=6),
                  "1y": pd.DateOffset(years=1), "2y": pd.DateOffset(years=2)}[period]
        df = df[df.index > df.index[-1] - offset]
    if interval != "1d":
        rule = {"rule": "W-MON", "label": "left", "closed": "left"} if interval == "1wk" else {"rule": "MS"}
        df = df.resample(**rule).agg({"Open": "first", "High": "max", "Low": "min",
                                      "Close": "last", "Volume": "sum"}).dropna(subset=["Close"])
    return df


def candle_chart(data, title, last=None, interval="1d", prev_close=None):
    """Investing.com style candlestick chart built from real yfinance candles."""
    if data is None or data.empty: return None
    needed = ['Open','High','Low','Close','Volume']
    missing = [c for c in needed if c not in data.columns]
    if missing:
        return None
    d = data[needed].copy()
    d.index = pd.to_datetime(d.index)
    if hasattr(d.index, 'tz') and d.index.tz is not None:
        d.index = d.index.tz_convert("Asia/Kolkata").tz_localize(None)   # show Indian time
    # Drop rows where OHLC are all NaN
    d.dropna(subset=['Open','High','Low','Close'], inplace=True)
    if d.empty: return None
    if prev_close is None:
        prev_close = float(d['Close'].iloc[-2] if len(d) > 1 else d['Open'].iloc[-1])
    if last:
        d = d.tail(last)

    intraday = interval in ('1m', '5m', '15m', '30m')
    o, h, l, c = (float(d[k].iloc[-1]) for k in ('Open', 'High', 'Low', 'Close'))
    change = c - prev_close
    pct = change / prev_close * 100 if prev_close else 0.0
    tone = "#0a9e01" if change >= 0 else "#e8140c"
    name = {"1d": "1D", "1wk": "1W", "1mo": "1M"}.get(interval, interval)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    # thin dark wicks (low to high)
    wick_x, wick_y = [], []
    for x, lo, hi in zip(d.index, d['Low'], d['High']):
        wick_x += [x, x, None]
        wick_y += [lo, hi, None]
    # faint volume along the bottom
    fig.add_trace(go.Bar(x=d.index, y=d['Volume'], hoverinfo="skip",
                         marker_color=['#45d321' if cl >= op else '#f2140c'
                                       for cl, op in zip(d['Close'], d['Open'])],
                         opacity=0.18), secondary_y=True)
    fig.add_trace(go.Scatter(x=wick_x, y=wick_y, mode="lines", hoverinfo="skip",
                             line=dict(color="#333333", width=1)), secondary_y=False)
    # solid candle bodies
    top = d[['Open', 'Close']].max(axis=1)
    bottom = d[['Open', 'Close']].min(axis=1)
    fig.add_trace(go.Candlestick(
        x=d.index, open=d['Open'], high=top, low=bottom, close=d['Close'], hoverinfo="skip",
        increasing=dict(line=dict(color='#1d7a0c', width=1), fillcolor='#45d321'),
        decreasing=dict(line=dict(color='#9e0b05', width=1), fillcolor='#f2140c'),
        whiskerwidth=0), secondary_y=False)
    # invisible points that give the hover box the real values
    when = "%d %b %Y, %H:%M" if intraday else "%d %b %Y"
    fig.add_trace(go.Scatter(
        x=d.index, y=d['Close'], mode="markers", marker=dict(size=8, opacity=0),
        customdata=[[x.strftime(when), r.Open, r.High, r.Low, r.Close, r.Volume]
                    for x, r in zip(d.index, d.itertuples())],
        hovertemplate=("<b>%{customdata[0]}</b><br>Open: %{customdata[1]:,.2f}<br>"
                       "High: %{customdata[2]:,.2f}<br>Low: %{customdata[3]:,.2f}<br>"
                       "Close: %{customdata[4]:,.2f}<br>Volume: %{customdata[5]:,.0f}<extra></extra>")),
        secondary_y=False)

    # dotted line and price tag at the latest price
    tag = "#2e9e1f" if change >= 0 else "#f0605a"
    fig.add_shape(type="line", xref="x domain", yref="y", x0=0, x1=1, y0=c, y1=c,
                  line=dict(color=tag, width=1, dash="dot"))
    fig.add_annotation(xref="x domain", yref="y", x=1, y=c, xanchor="left", showarrow=False,
                       text=f"<b>{c:,.2f}</b>", bgcolor=tag, borderpad=3,
                       font=dict(color="#ffffff", size=11))

    header = (f"<b>{title}</b>  <span style='color:{tone}'>{change:+,.2f} ({pct:+.2f}%)</span>"
              f"  <span style='color:#777'>· {name}</span><br>"
              f"<span style='font-size:12px;color:#777'>O: <span style='color:{tone}'>{o:,.2f}</span>"
              f"  H: <span style='color:{tone}'>{h:,.2f}</span>"
              f"  L: <span style='color:{tone}'>{l:,.2f}</span>"
              f"  C: <span style='color:{tone}'>{c:,.2f}</span></span>")
    fig.update_layout(
        height=540, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", showlegend=False,
        margin=dict(l=10, r=70, t=70, b=30), dragmode="pan", hovermode="x",
        hoverdistance=50, spikedistance=-1, bargap=0.3,
        title=dict(text=header, x=0.01, xanchor="left", y=0.96,
                   font=dict(family="Inter, sans-serif", size=15, color="#232526")),
        font=dict(family="Inter, sans-serif", color="#8a8f98", size=11),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#c9ccd1", font=dict(color="#232526", size=11)),
        modebar=dict(bgcolor="rgba(255,255,255,0)", color="#8a8f98", activecolor="#232526"),
        xaxis_rangeslider_visible=False)
    cross = dict(showspikes=True, spikemode="across", spikesnap="cursor", spikedash="dash",
                 spikethickness=1, spikecolor="#8a8f98")
    fig.update_xaxes(gridcolor="#eef0f3", showline=True, linecolor="#d9dce1", zeroline=False, **cross)
    fig.update_yaxes(gridcolor="#eef0f3", showline=True, linecolor="#d9dce1", zeroline=False,
                     side="right", tickformat=",.2f", secondary_y=False, **cross)
    fig.update_yaxes(range=[0, max(float(d['Volume'].max()), 1.0) * 6], visible=False, secondary_y=True)

    # remove empty space for weekends, market holidays and (intraday) night hours
    if intraday or interval == '1d':
        days = d.index.normalize().unique()
        holidays = pd.bdate_range(days.min(), days.max()).difference(days)
        breaks = [dict(bounds=["sat", "mon"])]
        if len(holidays):
            breaks.append(dict(values=list(holidays.strftime("%Y-%m-%d"))))
        if intraday:
            breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
        fig.update_xaxes(rangebreaks=breaks)
    return fig


def nse_market_open():
    now = datetime.now(pytz.timezone("Asia/Kolkata"))
    return now.weekday() < 5 and 9 * 60 + 15 <= now.hour * 60 + now.minute <= 15 * 60 + 30


# ── UTILS ──────────────────────────────────────────────────────────────────────
def get_greeting():
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    hour = now.hour
    if 5 <= hour < 12:
        return "Good Morning, Trader ☀️", now.strftime("%A, %d %B %Y · %H:%M IST")
    elif 12 <= hour < 17:
        return "Good Afternoon, Trader 🌤️", now.strftime("%A, %d %B %Y · %H:%M IST")
    else:
        return "Good Evening, Trader 🌙", now.strftime("%A, %d %B %Y · %H:%M IST")

def render_ticker_bar():
    items = get_ticker_data()
    if not items: return
    def item_html(name, price, chg):
        col   = "#22c55e" if chg >= 0 else "#ef4444"
        arrow = "▲" if chg >= 0 else "▼"
        sign  = "+" if chg >= 0 else ""
        return (f'<span class="tk-item">'
                f'<span class="tk-name">{name}</span>'
                f'<span class="tk-price">&#8377;{price:,.2f}</span>'
                f'<span class="tk-chg" style="color:{col}">{arrow}{sign}{chg:.2f}%</span>'
                f'</span>')
    cells = [f'<div class="tk-cell">{item_html(*i)}</div>' for i in items]
    n = len(cells)
    step = 3                                    # seconds to move one stock
    looped = cells + [cells[i % n] for i in range(7)]   # repeat the start for a seamless loop
    track = "".join(c.replace('class="tk-cell"', f'class="tk-cell" style="--i:{i}"')
                    for i, c in enumerate(looped))

    def layout(per_view):
        """CSS for showing `per_view` stocks at once."""
        inside = (per_view - 1) / n * 100       # share of the loop a stock spends fully visible
        fade = min(0.35 / n * 100, inside / 3)
        return (f".ticker-track {{ --cell: {100 / per_view:.4f}cqw; }} "
                f".tk-cell {{ animation-name: tickerShow{per_view}; "
                f"animation-delay: calc((var(--i) - {per_view - 1 + 2 * n}) * {step}s); }} "
                f"@keyframes tickerShow{per_view} {{ 0% {{ opacity:0; }} {fade:.3f}% {{ opacity:1; }} "
                f"{inside - fade:.3f}% {{ opacity:1; }} {inside:.3f}%, 100% {{ opacity:0; }} }}")

    sizes = layout(2) + "".join(
        f" @media (min-width: {width}px) {{ {layout(count)} }}"
        for width, count in ((900, 3), (1250, 4), (1600, 5), (1900, 6)))
    label = ""
    dates = [q[2] for q in get_market_snapshot()["quotes"].values()]
    if dates and not data_status(max(dates)).startswith("Intraday"):
        label = f'<div class="ticker-label">{session_name(max(dates))} prices<b>{max(dates):%d %b}</b></div>'
    st.markdown(flat_html(f"""
<style>
.ticker-wrap {{
  position: sticky; top: 0; z-index: 999; background: rgba(4,4,4,0.96); display: flex;
  border-bottom: 1px solid rgba(255,255,255,0.07); margin: 0 -2rem 0.6rem;
}}
.ticker-bar {{ flex: 1; min-width: 0; height: 36px; overflow: hidden; container-type: inline-size; }}
.ticker-label {{ display: flex; align-items: center; gap: 0.5rem; padding: 0 0.9rem; white-space: nowrap;
  border-right: 1px solid rgba(255,255,255,0.12); color: #d4af37; text-transform: uppercase;
  font: 0.62rem 'DM Mono', monospace; letter-spacing: 0.08em; }}
.ticker-label b {{ color: #fff; }}
.ticker-track {{ display: flex; height: 36px; white-space: nowrap; animation: tickerRoll {n * step}s linear infinite; }}
.tk-cell {{ flex: 0 0 var(--cell); display: flex; justify-content: center; align-items: center; overflow: hidden;
  animation-duration: {n * step}s; animation-timing-function: linear; animation-iteration-count: infinite; }}
@keyframes tickerRoll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(calc(var(--cell) * -{n})); }} }}
{sizes}
.ticker-bar:hover .ticker-track, .ticker-bar:hover .tk-cell {{ animation-play-state: paused; }}
.tk-item  {{ display: inline-flex; align-items: center; gap: 0.5rem; }}
.tk-name  {{ font-family:'DM Mono',monospace; font-size:0.66rem; color:rgba(255,255,255,0.45); text-transform:uppercase; letter-spacing:0.08em; }}
.tk-price {{ font-family:'Inter',sans-serif; font-size:0.85rem; font-weight:700; color:rgba(255,255,255,0.88); }}
.tk-chg   {{ font-family:'Inter',sans-serif; font-size:0.72rem; font-weight:600; }}
</style>
<div class="ticker-wrap">{label}<div class="ticker-bar"><div class="ticker-track">{track}</div></div></div>
"""), unsafe_allow_html=True)


# ── DASHBOARD PANELS ──────────────────────────────────────────────────────────
def data_status(data_date):
    """Honest label for how fresh the prices are."""
    now = datetime.now(pytz.timezone("Asia/Kolkata"))
    if data_date != now.date():
        return f"Previous close · {data_date:%d %b %Y}"
    minutes = now.hour * 60 + now.minute
    if 9 * 60 + 15 <= minutes <= 15 * 60 + 30:
        return "Intraday · may be delayed"
    return f"Today's close · {data_date:%d %b %Y}"


def session_name(data_date):
    """"Today's session" or "Previous session", based on the date of the prices."""
    today = datetime.now(pytz.timezone("Asia/Kolkata")).date()
    return "Today's session" if data_date == today else "Previous session"


def nifty_chart_html(points):
    """Line chart with a hover tooltip on every day (CSS only)."""
    if len(points) < 2:
        return '<div class="d-na">Data unavailable right now</div>'
    closes = [p[1] for p in points]
    low, high = min(closes), max(closes)
    span = (high - low) or 1
    last = len(points) - 1
    ys = [180 - (c - low) / span * 150 for c in closes]
    line = " ".join(f"{i * 1000 / last:.1f},{y:.1f}" for i, y in enumerate(ys))
    colour = "#22c55e" if closes[-1] >= closes[0] else "#ef4444"
    hovers = ""
    for i, ((day, close, chg), y) in enumerate(zip(points, ys)):
        left = max(i - 0.5, 0) / last * 100
        right = min(i + 0.5, last) / last * 100
        x = (i / last * 100 - left) / (right - left) * 100
        side = "d-tip-left" if i > last / 2 else "d-tip-right"
        cls = "d-up" if chg >= 0 else "d-dn"
        hovers += (f'<div class="d-hit" style="left:{left:.3f}%;width:{right - left:.3f}%;">'
                   f'<i style="left:{x:.1f}%;"></i><em style="left:{x:.1f}%;top:{y / 2:.2f}%;background:{colour};"></em>'
                   f'<div class="d-tip {side}" style="left:{x:.1f}%;">{day:%d %b %Y}<b>&#8377;{close:,.2f}</b>'
                   f'<span class="{cls}">{chg:+.2f}%</span></div></div>')
    return (f'<div class="d-plot"><svg viewBox="0 0 1000 200" preserveAspectRatio="none">'
            f'<path d="M0 30H1000M0 105H1000M0 180H1000" stroke="#1c1c1c" fill="none" vector-effect="non-scaling-stroke"/>'
            f'<polygon points="0,200 {line} 1000,200" fill="{colour}" fill-opacity="0.1"/>'
            f'<polyline points="{line}" fill="none" stroke="{colour}" stroke-width="3" vector-effect="non-scaling-stroke"/>'
            f'</svg>{hovers}</div>')


CHART_RANGES = (("1M", 1), ("3M", 3), ("6M", 6), ("1Y", 12))


def chart_ranges_html(points):
    """1M / 3M / 6M / 1Y buttons over the Nifty chart (no page reload)."""
    if len(points) < 2:
        return nifty_chart_html(points)
    buttons, plots = "", ""
    for label, months in CHART_RANGES:
        start = (pd.Timestamp(points[-1][0]) - pd.DateOffset(months=months)).date()
        part = [p for p in points if p[0] > start]
        change = (part[-1][1] / (part[0][1] / (1 + part[0][2] / 100)) - 1) * 100
        cls = "d-up" if change >= 0 else "d-dn"
        buttons += f'<label><input type="radio" name="d-range" class="d-r{label}">{label}</label>'
        plots += (f'<div class="d-range d-p{label}"><div class="d-change {cls}">{label} change {change:+.2f}%</div>'
                  f'{nifty_chart_html(part)}</div>')
    return f'<div class="d-buttons">{buttons}</div>{plots}'


def dashboard_html():
    """Index cards, market breadth, Nifty chart, sector heatmap and top movers."""
    snap = get_market_snapshot()
    quotes = snap["quotes"]
    na = '<div class="d-na">Data unavailable right now</div>'
    dates = [quotes[n][2] for n in NIFTY50_CURRENT if n in quotes]
    market_date = max(dates) if dates else None
    # only stocks priced on the latest session count towards today's figures
    changes = {n: quotes[n][1] for n in NIFTY50_CURRENT
               if n in quotes and quotes[n][2] == market_date}

    def pct_class(v):
        return "d-up" if v >= 0 else "d-dn"

    # Nifty 50 price, day high and day low
    body = na
    if "NIFTY 50" in quotes:
        price, chg, _ = quotes["NIFTY 50"]
        body = f'<div class="d-value">{price:,.2f} <span class="{pct_class(chg)}">{chg:+.2f}%</span></div>'
    cards = f'<div class="d-card d-index"><div class="d-head">Nifty 50</div>{body}</div>'
    market_open = bool(market_date) and data_status(market_date).startswith("Intraday")
    names = ("Day high", "Day low") if market_open else (f"{session_name(market_date)} high", f"{session_name(market_date)} low")
    for i, (label, cls) in enumerate(zip(names, ("d-up", "d-dn"))):
        body = f'<div class="d-value"><b class="{cls}">{snap["day"][i]:,.2f}</b></div>' if snap["day"] else na
        cards += f'<div class="d-card d-index"><div class="d-head">{label}</div>{body}</div>'

    # market breadth: the four counts always add up to 50
    ups = sum(1 for v in changes.values() if round(v, 2) > 0)
    downs = sum(1 for v in changes.values() if round(v, 2) < 0)
    flat = len(changes) - ups - downs
    missing = len(NIFTY50_CURRENT) - len(changes)
    total = len(NIFTY50_CURRENT)
    gaps = {n: (f"last price {quotes[n][2]:%d %b}" if n in quotes else "no price returned")
            for n in NIFTY50_CURRENT if n not in changes}
    gap_names = ", ".join(list(gaps)[:3]) + (f" +{len(gaps) - 3} more" if len(gaps) > 3 else "")
    gap_tip = html.escape("; ".join(f"{n}: {why}" for n, why in gaps.items()))
    labels = (f'<span class="d-up">{ups} up</span><span class="d-flat">{flat} unchanged</span>'
              + (f'<span class="d-flat" title="{gap_tip}">{missing} no data: {html.escape(gap_names)}</span>' if missing else "")
              + f'<span class="d-dn">{downs} down</span>')
    bar = "".join(f'<div style="width:{v / total * 100:.2f}%;background:{c};"></div>'
                  for v, c in ((ups, "#22c55e"), (flat, "#777"), (missing, "#2a2a2a"), (downs, "#ef4444")))
    breadth = f'<div class="d-split">{labels}</div><div class="d-bar">{bar}</div>' if changes else na
    cards += f'<div class="d-card d-breadth"><div class="d-head">Market breadth · Nifty 50</div>{breadth}</div>'

    session = ""
    if market_date and not market_open:
        session = f' · <span class="d-session">{session_name(market_date)} data ({market_date:%d %b})</span>'
    cards += (f'<div class="d-card d-chart"><div class="d-head">Nifty 50 · hover for details{session}</div>'
              f'{chart_ranges_html(snap["nifty"])}</div>')

    # sector heatmap: equal-weighted average of the stocks in each sector
    tiles = ""
    for sector, names in NIFTY50_SECTORS.items():
        values = [changes[n] for n in names if n in changes]
        short = html.escape(SECTOR_LABELS.get(sector, sector))
        used = str(len(names)) if len(values) == len(names) else f"{len(values)}/{len(names)}"
        value, colour = "N/A", "#141414"
        if values:
            avg = round(sum(values) / len(values), 1) + 0.0   # avoids showing -0.0%
            value = f"{avg:+.1f}%"
            rgb = "34,197,94" if avg >= 0 else "239,68,68"
            colour = f"rgba({rgb},{min(0.25 + abs(avg) * 0.35, 0.85):.2f})"
        rows = ""
        for n in sorted(names, key=lambda n: changes.get(n, -1e9), reverse=True):
            if n in changes:
                cls = pct_class(changes[n])
                rows += (f'<div><span>{html.escape(n)}</span><span>&#8377;{quotes[n][0]:,.2f}</span>'
                         f'<span class="{cls}">{changes[n]:+.2f}%</span></div>')
            else:
                rows += f'<div><span>{html.escape(n)}</span><span></span><span class="d-flat">no data</span></div>'
        tiles += (f'<details name="d-sector"><summary style="background:{colour};">'
                  f'<span>{short} ({used})</span><b>{value}</b><u>&#10005; Close</u></summary>'
                  f'<div class="d-stocks">{rows}</div></details>')
    cards += (f'<div class="d-card d-heat"><div class="d-head">Sector heatmap · click a sector{session}</div>'
              f'<div class="d-tiles">{tiles}</div>'
              f'</div>')

    # top 3 up and down
    movers = list(changes.items())
    up = sorted([x for x in movers if x[1] > 0], key=lambda x: x[1], reverse=True)[:3]
    down = sorted([x for x in movers if x[1] < 0], key=lambda x: x[1])[:3]
    for title, cls, rows in (("Top 3 up", "d-up", up), ("Top 3 down", "d-dn", down)):
        body = "".join(f'<div class="d-row"><span>{html.escape(n)}</span><span class="{cls}">{c:+.2f}%</span></div>'
                       for n, c in rows) or na
        cards += f'<div class="d-card d-movers"><div class="d-head {cls}">{title}</div>{body}</div>'

    status = data_status(market_date) if market_date else "Market data unavailable"
    fresh = (f'<div class="d-fresh"><span>{status}</span>'
             f'<span>Last updated: {snap["fetched_at"]:%d %b, %I:%M %p} IST · Source: Yahoo Finance</span></div>')
    return f'{fresh}<div class="d-grid">{cards}</div>'


DASH_CSS = """
<style>
[data-testid="stMainBlockContainer"], .main .block-container { padding: 0.4rem 2rem 2.4rem !important; }
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: 0.45rem !important; }
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
.ticker-bar { margin-bottom: 0 !important; }
div[style*="border-radius: 100px"] { line-height: 1.5 !important; margin-bottom: 0 !important; font-size: clamp(0.66rem, 0.8vw, 0.8rem) !important; }
.d-grid { display:grid; grid-template-columns:repeat(24, minmax(0,1fr)); gap:clamp(0.5rem,1.6vh,1rem);
  height:calc(100vh - 21.1rem); height:calc(100dvh - 21.1rem); min-height:318px;
  grid-template-rows:minmax(62px,0.8fr) minmax(132px,2.3fr) minmax(100px,1.35fr); margin-top:0.25rem; }
.d-fresh { display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; font:0.7rem/1.3 'DM Mono',monospace; color:#999; }
.d-card { background:#090909; border:1px solid #222; border-radius:14px; padding:clamp(0.45rem,1.4vh,1.1rem) 1.2rem;
  display:flex; flex-direction:column; min-height:0; min-width:0; overflow:hidden; }
.d-index { grid-column:span 4; }
.d-breadth { grid-column:span 12; }
.d-chart { grid-column:1 / span 14; grid-row:2; }
.d-heat { grid-column:15 / span 10; grid-row:2 / span 2; }
.d-movers { grid-column:span 7; grid-row:3; }
.d-head { font-family:'DM Mono',monospace; font-size:clamp(0.66rem,1.5vh,0.9rem); letter-spacing:0.1em;
  text-transform:uppercase; color:#888; }
.d-grid .d-up { color:#22c55e; }
.d-grid .d-dn { color:#ef4444; }
.d-value { margin:auto 0; font:700 clamp(0.95rem,min(3.4vh,1.55vw),2.2rem) 'Inter',sans-serif; color:#fff; white-space:nowrap; }
.d-value span { font-size:0.55em; white-space:nowrap; }
.d-split { display:flex; gap:0.6rem; justify-content:space-between; margin:auto 0 0.35rem; font:700 clamp(0.9rem,2.2vh,1.3rem) 'Inter',sans-serif; }
.d-bar { display:flex; height:clamp(8px,1.3vh,13px); border-radius:8px; margin-bottom:auto; overflow:hidden; flex-shrink:0; }
.d-grid .d-flat { color:#999; }
.d-session { color:#d4af37; }
.d-plot { flex:1; position:relative; min-height:0; margin-top:0.5rem; }
.d-plot svg { position:absolute; inset:0; width:100%; height:100%; }
.d-hit { position:absolute; top:0; bottom:0; }
.d-hit i, .d-hit em, .d-tip { display:none; position:absolute; pointer-events:none; }
.d-hit:hover i, .d-hit:hover em { display:block; }
.d-hit i { top:0; bottom:0; border-left:1px dashed #666; }
.d-hit em { width:9px; height:9px; border-radius:50%; margin:-4.5px 0 0 -4.5px; }
.d-hit:hover .d-tip { display:flex; }
.d-tip { top:4px; z-index:5; flex-direction:column; white-space:nowrap; background:#161616; border:1px solid #444;
  border-radius:8px; padding:0.35rem 0.65rem; font:0.72rem/1.45 'DM Mono',monospace; color:#aaa; }
.d-tip b { font:700 0.95rem 'Inter',sans-serif; color:#fff; }
.d-tip-right { margin-left:10px; }
.d-tip-left { transform:translateX(-100%); margin-left:-10px; }
.d-tiles { flex:1; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); grid-auto-rows:minmax(0,1fr); gap:0.35rem; margin-top:0.5rem; min-height:0; }
.d-heat { position:relative; }
.d-tiles details { display:flex; min-height:0; min-width:0; }
.d-tiles summary { flex:1; min-width:0; cursor:pointer; list-style:none; border-radius:8px; display:flex; flex-direction:column;
  align-items:center; justify-content:center; overflow:hidden; color:#fff; text-align:center;
  font:600 clamp(0.66rem,min(2vh,1.1vw),1.25rem)/1.25 'Inter',sans-serif; }
.d-tiles summary::-webkit-details-marker { display:none; }
.d-tiles summary:hover { outline:1px solid #fff; outline-offset:-1px; }
.d-tiles summary b { font-size:1.15em; }
.d-tiles summary u { display:none; }
.d-tiles details[open] summary { position:absolute; z-index:7; left:0.6rem; right:0.6rem; top:0.5rem; height:2.3rem;
  flex:none; flex-direction:row; gap:0.8rem; border:1px solid #555; }
.d-tiles details[open] summary u { display:inline; margin-left:1.2rem; text-decoration:none; font-size:0.8em; }
.d-stocks { position:absolute; z-index:6; inset:0; padding:3.3rem 0.9rem 0.6rem; background:#0c0c0c; overflow:auto;
  display:grid; grid-template-columns:1fr; align-content:start; }
.d-stocks > div { display:grid; grid-template-columns:1.4fr 1fr 0.8fr; gap:0.5rem; border-top:1px solid #1c1c1c;
  padding:clamp(0.1rem,0.6vh,0.45rem) 0; color:#fff; font:600 clamp(0.68rem,1.7vh,0.95rem) 'Inter',sans-serif; }
.d-stocks > div span + span { text-align:right; }
.d-buttons { display:flex; gap:0.3rem; justify-content:flex-end; margin-top:0.3rem; }
.d-buttons label { cursor:pointer; border:1px solid #333; border-radius:6px; padding:0.2rem 0.9rem;
  font:0.85rem/1.6 'DM Mono',monospace; color:#aaa; }
.d-buttons input { position:absolute; opacity:0; width:0; height:0; }
.d-buttons label:has(input:checked),
.d-chart:not(:has(input:checked)) .d-buttons label:first-child { background:#fff; color:#000; }
.d-range { display:none; flex:1; flex-direction:column; min-height:0; }
.d-change { font:600 0.72rem 'Inter',sans-serif; margin-top:-1.3rem; align-self:flex-start; }
.d-chart:not(:has(input:checked)) .d-p1M, .d-chart:has(.d-r1M:checked) .d-p1M, .d-chart:has(.d-r3M:checked) .d-p3M,
.d-chart:has(.d-r6M:checked) .d-p6M, .d-chart:has(.d-r1Y:checked) .d-p1Y { display:flex; }
.d-row { flex:1; display:flex; justify-content:space-between; align-items:center; border-top:1px solid #1c1c1c;
  color:#fff; font:700 clamp(0.78rem,2vh,1.15rem) 'Inter',sans-serif; min-height:0; }
.d-head + .d-row { margin-top:0.35rem; }
.d-na { margin:auto; font-family:'DM Mono',monospace; font-size:0.75rem; color:#666; }
@media (max-height: 700px) {
  .d-card { padding-top:0.35rem; padding-bottom:0.35rem; }
  .d-row { font-size:0.75rem; line-height:1.1; }
  .d-head { line-height:1.3; }
  .d-tiles { gap:0.2rem; margin-top:0.25rem; }
  .d-tiles summary { line-height:1.1; }
  .d-stocks { padding-top:2.9rem; }
  .d-stocks > div { padding:0; font-size:0.66rem; line-height:1.45; }
}
@media (max-width: 900px) {
  .d-grid { height:auto; grid-template-rows:none; grid-auto-rows:minmax(130px,auto); }
  .d-grid > div { grid-column:1 / -1; grid-row:auto; }
  .d-chart { height:240px; }
  .d-heat { height:420px; }
}
</style>
"""


# ── TOP NAVIGATION ────────────────────────────────────────────────────────────────────
# (page name used in code, Material icon, name shown on button)
PAGES = [
    ("Dashboard", "dashboard", "Dashboard"), ("Analysis", "candlestick_chart", "Stock Analysis"),
    ("AI Predict", "online_prediction", "AI Prediction"), ("Make Money", "radar", "Stock Scanner"),
    ("AI Chat", "smart_toy", "AI Stock Assistant"), ("Watchlist", "star", "Watchlist"),
    ("News", "newspaper", "Market News"), ("Financial Report AI", "description", "Financial Reports AI"),
    ("AI Vision", "image_search", "AI Pattern Detection"),
]

def render_top_nav():
    now = datetime.now(pytz.timezone("Asia/Kolkata"))
    is_open = now.weekday() < 5 and 9*60+15 <= now.hour*60+now.minute <= 15*60+30
    colour, status = ("#22c55e", "OPEN") if is_open else ("#ef4444", "CLOSED")
    logo_b64 = get_logo_b64()
    brand = (f'<img src="data:image/png;base64,{logo_b64}" style="height:66px;border-radius:8px;" />'
             if logo_b64 else
             "<span style=\"font-family:'Bebas Neue',cursive;font-size:2.1rem;letter-spacing:0.12em;color:#fff;\">ChartLine</span>")
    st.markdown(flat_html(f"""
<div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;">
  {brand}
  <span style="font-family:'DM Mono',monospace;font-size:0.72rem;color:{colour};border:1px solid rgba(255,255,255,0.1);border-radius:8px;padding:0.35rem 0.7rem;">
    ● NSE {status} · {now.strftime('%H:%M IST')}</span>
</div>"""), unsafe_allow_html=True)

    with st.container(horizontal=True, key="topnav", gap="small"):
        for label, icon, name in PAGES:
            active = st.session_state.active_page == label
            if st.button(name, key=f"nav_{label}", width="content",
                         type="primary" if active else "secondary"):
                st.session_state.active_page = label
                st.rerun()


# ── UI HELPERS ─────────────────────────────────────────────────────────────────
def page_title(title, sub=None, tag=None):
    tag_html = (f'<span style="font-family:\'DM Mono\',monospace;font-size:0.68rem;letter-spacing:0.1em;'
                f'text-transform:uppercase;color:rgba(255,255,255,0.3);border:1px solid rgba(255,255,255,0.1);'
                f'border-radius:4px;padding:0.15rem 0.5rem;">{tag}</span>') if tag else ""
    sub_html = f'<p class="lux-subtitle" style="margin-top:0.35rem;">{sub}</p>' if sub else ""
    st.markdown(f"""
<div style="padding:1.2rem 0 0.8rem;animation:fadeUp 0.5s cubic-bezier(0.4,0,0.2,1) both;">
  <div style="display:flex;align-items:center;gap:1rem;flex-wrap:wrap;">
    <h1 class="lux-title">{title}</h1>{tag_html}
  </div>{sub_html}
</div>""", unsafe_allow_html=True)

def sec(text):
    st.markdown(f'<div class="sec-label" style="margin:1.3rem 0 0.65rem;">{text}</div>', unsafe_allow_html=True)

def empty_state(icon, msg):
    st.markdown(f"""
<div class="lux-card" style="text-align:center;padding:3.5rem 2rem;">
  <div style="font-size:2.5rem;margin-bottom:0.8rem;opacity:0.15;filter:grayscale(1);">{icon}</div>
  <div style="font-family:'DM Mono',monospace;font-size:0.88rem;color:rgba(255,255,255,0.3);">{msg}</div>
</div>""", unsafe_allow_html=True)


# ── RENDER ─────────────────────────────────────────────────────────────────────
render_top_nav()
render_ticker_bar()
page = st.session_state.active_page


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.markdown(flat_html(DASH_CSS), unsafe_allow_html=True)
    st.markdown(flat_html(dashboard_html()), unsafe_allow_html=True)

    st.markdown("""
<div style="background:rgba(212,175,55,0.05);border:1px solid rgba(212,175,55,0.15);
            border-radius:100px;padding:0.4rem 1.1rem;font-family:'DM Mono',monospace;
            font-size:0.78rem;color:rgba(212,175,55,0.7);line-height:1.8;margin-bottom:0.5rem;">
  &#9888; &nbsp;Disclaimer: AI signals are for educational purposes only. Consult a SEBI-registered advisor before investing.
  Past performance does not guarantee future results. Capital at risk.
</div>""", unsafe_allow_html=True)

    st.markdown("""
<div class="chartline-footer"><span>Copyright &copy; Chartline By Ayush More</span></div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ANALYSIS  — FULLY FIXED FOR RENDER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Analysis":
    page_title("Stock Analysis", "Stock overview · Today snapshot · Candlestick charts")

    lc, rc = st.columns([1, 3], gap="large")
    with lc:
        sec("Select Stock")
        sel_opts  = ["— type or pick below —"] + NIFTY50_STOCKS
        sel_idx   = 0
        cur_active = st.session_state.get("active_stock", "")
        if cur_active in NIFTY50_STOCKS:
            sel_idx = NIFTY50_STOCKS.index(cur_active) + 1
        selected_ns = st.selectbox("Nifty 50 Stock", options=sel_opts, index=sel_idx,
                                   key="analysis_select_ns", label_visibility="collapsed")
        run = st.button("Analyse →", width="stretch", key="analysis_run_btn")
        st.markdown("""
<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.07);
            border-radius:8px;padding:0.65rem 0.8rem;margin-top:0.8rem;
            font-family:'DM Mono',monospace;font-size:0.68rem;color:rgba(255,255,255,0.28);line-height:2;">
  &#9679; All 50 Nifty stocks supported<br>&#9679; NSE Exchange only<br>&#9679; yFinance data (may be delayed)
</div>""", unsafe_allow_html=True)

    if run:
        if selected_ns == "— type or pick below —":
            st.error("Please select a stock from the dropdown.")
        else:
            st.session_state.active_stock      = selected_ns
            st.session_state.stock_data_loaded = True

    with rc:
        cs = st.session_state.get("active_stock", "")
        if not st.session_state.get("stock_data_loaded") or not cs:
            empty_state("◉", "Select a stock from the dropdown and click Analyse →")
        else:
            with st.spinner(f"Fetching {cs}…"):
                info = safe_info(yf.Ticker(cs))

            def load(period, interval):
                d = yf.download(cs, period=period, interval=interval, auto_adjust=False, progress=False)
                # fix multi-level columns
                if isinstance(d.columns, pd.MultiIndex):
                    d.columns = d.columns.get_level_values(0)
                if d.empty:
                    return d
                for col in ["Open", "High", "Low", "Close", "Volume"]:
                    d[col] = pd.to_numeric(d[col], errors="coerce")
                d = d.dropna(subset=["Open", "High", "Low", "Close"])
                if d.index.tz is not None:          # show Indian time
                    d.index = d.index.tz_convert("Asia/Kolkata")
                return d

            def show(value, style="{:,.2f}"):
                return style.format(value) if isinstance(value, (int, float)) else "N/A"

            # ── STOCK OVERVIEW ────────────────────────────────────────────────
            sec("Stock Overview")
            st.markdown(f"**{html.escape(info.get('longName', cs))}**")
            a, b, c, d_ = st.columns(4)
            mc = info.get("marketCap")
            a.metric("Market Cap", f"Rs.{mc/1e9:,.1f}B" if mc else "N/A")
            b.metric("P/E", show(info.get("trailingPE")))
            c.metric("Dividend Yield", show(info.get("dividendYield"), "{:.2f}%"))
            d_.metric("Beta", show(info.get("beta")))
            a, b, c, d_ = st.columns(4)
            a.metric("52W High", show(info.get("fiftyTwoWeekHigh"), "Rs.{:,.2f}"))
            b.metric("52W Low", show(info.get("fiftyTwoWeekLow"), "Rs.{:,.2f}"))

            # ── TODAY SNAPSHOT ────────────────────────────────────────────────
            sec("Today Snapshot")
            d = load("1d", "1m")
            if d.empty:
                st.info("No market data available for this stock right now. Please try again later.")
            else:
                st.caption(f"Session: {d.index[-1]:%d %b %Y}")
                a, b, c = st.columns(3)
                a.metric("Open", f"Rs.{float(d['Open'].iloc[0]):,.2f}")
                b.metric("Current", f"Rs.{float(d['Close'].iloc[-1]):,.2f}")
                c.metric("Volume", f"{int(d['Volume'].sum()):,}")
                a, b, c = st.columns(3)
                a.metric("High", f"Rs.{float(d['High'].max()):,.2f}")
                b.metric("Low", f"Rs.{float(d['Low'].min()):,.2f}")

            # ── CANDLESTICK CHARTS ────────────────────────────────────────────
            sec("Candlestick Charts")
            charts = {                       # button: (period, interval, name)
                "1D": ("1d", "1m", "1 Day"),
                "1W": ("5d", "5m", "1 Week"),
                "1M": ("1mo", "30m", "1 Month"),
                "6M": ("6mo", "1d", "6 Months"),
                "1Y": ("1y", "1d", "1 Year"),
            }
            choice = st.radio("Chart range", list(charts), horizontal=True,
                              key="analysis_range", label_visibility="collapsed")
            p, i, n = charts[choice]
            daily = load("5d", "1d")
            prev_close = float(daily["Close"].iloc[-2]) if len(daily) > 1 else None
            # same chart design as AI Pattern Detection
            fig = candle_chart(load(p, i), f"{cs.replace('.NS', '')} - {n}",
                               interval=i, prev_close=prev_close)
            if fig is None:
                st.info(f"No data available for {n}.")
            else:
                st.plotly_chart(fig, width="stretch", key=f"analysis_{p}", theme=None,
                                config={"scrollZoom": True, "displaylogo": False})


# ══════════════════════════════════════════════════════════════════════════════
# AI PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "AI Predict":
    page_title("AI Prediction", "5 ML models trained on 5Y data · Next-day price forecast · AI trade plan")

    lc, rc = st.columns([1, 3], gap="large")
    with lc:
        sec("Select Stock")
        ai_sel_opts   = ["— select a stock —"] + NIFTY50_STOCKS
        ai_sel_idx    = 0
        cur_ai        = st.session_state.get("ai_results") or {}
        cur_ai_ticker = cur_ai.get("ticker", "")
        if cur_ai_ticker in NIFTY50_STOCKS:
            ai_sel_idx = NIFTY50_STOCKS.index(cur_ai_ticker) + 1
        ai_sel_ns = st.selectbox("Nifty 50 Stock", options=ai_sel_opts, index=ai_sel_idx,
                                 key="ai_select_ns", label_visibility="collapsed")
        ai_run = st.button("Run AI Analysis →", width="stretch", key="ai_run_btn")
        st.markdown("""
<div style="background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);
            border-radius:8px;padding:0.7rem;margin-top:0.8rem;
            font-family:'DM Mono',monospace;font-size:0.72rem;color:rgba(255,255,255,0.28);line-height:2.1;">
  &#9702; Linear Regression<br>&#9702; Decision Tree<br>&#9702; Random Forest<br>
  &#9702; Gradient Boosting<br>&#9702; KNN Regressor
</div>""", unsafe_allow_html=True)

    with rc:
        if ai_run:
            if ai_sel_ns == "— select a stock —":
                st.error("Please select a stock from the dropdown.")
                st.stop()
            AISTOCK = ai_sel_ns
            with st.spinner(f"Training 5 ML models on {AISTOCK}…"):
                try:
                    df = finished_days(get_stock_data_robust(AISTOCK, '5y', '1d'))
                    if df.empty: st.error("No data."); st.stop()
                    ml = predict_price(df)
                    tc, results, baseline = ml["tc"], ml["results"], ml["baseline"]
                    best_n = ml["facts"]["best_model"]
                    preds  = {row["Model"]: float(row["Predicted Price"]) for row in results}
                    bp     = preds[best_n]
                    ch     = bp - tc; pct = (ch / tc) * 100
                    metrics = {row["Model"]: (row["MSE"], row["R2 Score"]) for row in results}
                    st.session_state.ai_results = {
                        "metrics": metrics,
                        "table": results + [baseline],
                        "facts": ml["facts"],
                        "ticker": AISTOCK, "preds": preds, "best": best_n,
                        "tc": tc, "bp": bp, "ch": ch, "pct": pct,
                        "date": df.index[-1].date(),
                        "dir": "UP ▲" if pct > 0.3 else ("DOWN ▼" if pct < -0.3 else "FLAT ➖")}
                except Exception as e:
                    st.error(f"Error: {e}")

        r = st.session_state.get("ai_results")
        if r:
            st.markdown(f'<span class="sym-chip" style="margin-bottom:1rem;display:inline-block;">'
                        f'{r["ticker"]}</span>', unsafe_allow_html=True)
            live = get_stock_data_robust(r["ticker"], '5d', '1d')
            live_text = "N/A"
            if not live.empty and "Close" in live.columns and not live["Close"].dropna().empty:
                live_text = f"Rs.{float(live['Close'].dropna().iloc[-1]):,.2f}"
            c0, c1, c2, c3 = st.columns(4)
            c0.metric("Latest Price", live_text)
            data_date = r.get("date")
            is_today = data_date == datetime.now(pytz.timezone("Asia/Kolkata")).date()
            close_name = "Today's Close" if is_today else "Previous Close"
            if data_date:
                close_name += f" · {data_date:%d %b}"
            c1.metric(close_name, f"Rs.{r['tc']:.2f}")
            c2.metric("Best Forecast", f"Rs.{r['bp']:.2f}", delta=f"{r['ch']:+.2f} ({r['pct']:+.2f}%)")
            c3.metric("Direction",     r['dir'])
            st.caption(f"Best forecast is from {r['best']}, chosen by lowest validation MAE. "
                       "FLAT means a predicted change within ±0.3%. "
                       "The forecast is for the next close after the date shown; an unfinished day is not used.")
            st.divider(); sec("All Model Predictions")
            pc = st.columns(5)
            for i, (n, p) in enumerate(r['preds'].items()):
                pc[i].metric(n, f"Rs.{p:,.2f}", delta=f"{p - r['tc']:+.2f}")
                if n in r.get('metrics', {}):
                    mse, r2 = r['metrics'][n]
                    pc[i].markdown(
                        f'<div style="font-family:\'DM Mono\',monospace;font-size:0.75rem;color:rgba(255,255,255,0.6);'
                        f'line-height:1.7;margin-top:0.2rem;">MSE: {mse:.6f}<br>R²: {r2:.4f}</div>',
                        unsafe_allow_html=True)
            if r.get('table'):
                sec("Model Performance Comparison")
                st.dataframe(pd.DataFrame(r['table']), hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="%.6f")
                                            for c in ("MAE", "MSE", "RMSE", "Validation MAE")})
                st.caption("R2, MAE, MSE and RMSE measure the next-day % change (0.01 = 1%).")

            # ── AI TRADE PLAN (LangChain + LangGraph, sequential) ───────
            st.divider(); sec("AI Trade Plan")

            if not LANGGRAPH_AVAILABLE:
                st.warning("Trade plan agent needs LangGraph. Run: `pip install langgraph`")
            elif not GROQ_API_KEY:
                st.warning("Groq API key not found. Set GROQ_API_KEY in your .env file.")
            elif not r.get("facts"):
                st.info("Click Run AI Analysis again to create the trade plan.")
            else:
                plan_id = (r["ticker"], r["tc"], r["bp"])   # a new analysis needs a new plan
                if st.button("Generate Trade Plan →", key="tp_gen_btn", width="stretch"):
                    try:
                        with st.spinner("AI is writing the plan…"):
                            out = get_trade_agent().invoke(
                                {"stock": r["ticker"], "ml": r["facts"]})
                        st.session_state.trade_plan = {
                            "id": plan_id, "facts": out["facts"],
                            "risk": out["risk"], "plan": out["plan"]}
                    except Exception as e:
                        st.error(f"Could not generate trade plan: {e}")

                tp = st.session_state.get("trade_plan")
                if tp and tp.get("id") == plan_id:
                    f = tp["facts"]                          # calculated by Python
                    st.markdown(f"### Decision: {f['decision']}")
                    st.dataframe(pd.DataFrame({"Item": list(f), "Value": [str(v) for v in f.values()]}),
                                 hide_index=True, width="stretch")
                    st.markdown("**Risk agent**")
                    st.markdown(tp["risk"])
                    st.markdown("**Planner agent**")
                    st.markdown(tp["plan"])
        else:
            empty_state("◍", "Select a stock and click Run AI Analysis →")


# ══════════════════════════════════════════════════════════════════════════════
# MAKE MONEY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Make Money":
    page_title("Stock Scanner", "Nifty 50 · RSI >= 60 · Price >= SMA20 · Volume breakout", "NIFTY 50")

    def rsi(close, period=14):
        change = close.diff()
        gain = change.clip(lower=0)
        loss = -change.clip(upper=0)
        avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    if st.button("Run Scan →", key="scanner_run_btn", width="stretch"):
        results, failed = [], []
        bar = st.progress(0, "Scanning…")

        for number, stock in enumerate(NIFTY50_STOCKS, 1):
            bar.progress(number / len(NIFTY50_STOCKS),
                         f"{number}. {stock.replace('.NS', '')} · scanning {number} of {len(NIFTY50_STOCKS)}")
            try:
                df = yf.download(stock, period="2y", interval="1wk",
                                 auto_adjust=False, progress=False)
                if df.empty:
                    failed.append(stock.replace(".NS", ""))
                    continue

                # remove missing data
                data = pd.DataFrame({"Close": df["Close"].squeeze(),
                                     "Volume": df["Volume"].squeeze()}).dropna()
                if len(data) < 21:
                    continue
                close, volume = data["Close"], data["Volume"]

                price = float(close.iloc[-1])
                rsi_value = float(rsi(close).iloc[-1])
                sma20 = float(close.rolling(20).mean().iloc[-1])
                latest_volume = float(volume.iloc[-1])
                # average of the 20 weeks BEFORE the latest week
                avg_volume = float(volume.shift(1).rolling(20).mean().iloc[-1])

                if pd.isna(rsi_value) or pd.isna(sma20) or pd.isna(avg_volume) or avg_volume <= 0:
                    continue

                if rsi_value >= 60 and price >= sma20 and latest_volume > 1.5 * avg_volume:
                    results.append({
                        "Stock": stock.replace(".NS", ""),
                        "Price": round(price, 2),
                        "RSI": round(rsi_value, 2),
                        "SMA20": round(sma20, 2),
                        "Volume": int(latest_volume),
                        "Avg Volume": int(avg_volume),
                    })
            except Exception:
                failed.append(stock.replace(".NS", ""))

        bar.empty()
        st.session_state.scan_results = results
        st.session_state.scan_failed = failed

    results = st.session_state.get("scan_results")
    failed = st.session_state.get("scan_failed", [])
    if failed:
        st.warning(f"No data for {len(failed)} stock(s): {', '.join(failed)}")

    if results is None:
        empty_state("⊞", "Click Run Scan to find matching stocks")
    elif not results:
        st.info("No stocks found matching all conditions.")
    else:
        sec("Stocks matching RSI >= 60, Price >= SMA20 and volume breakout")
        table = pd.DataFrame(results)
        table.index = range(1, len(table) + 1)
        st.dataframe(table, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in ["Price", "RSI", "SMA20"]})

        left, right = st.columns(2)
        choice = left.selectbox("Select Stock", range(len(results)),
                                format_func=lambda n: f"{n + 1}. {results[n]['Stock']}")
        amount = right.number_input("Enter Investment Amount: ₹", min_value=0.0,
                                    value=10000.0, step=1000.0)
        selected = results[choice]
        entry_price = selected["Price"]
        shares = int(amount // entry_price)

        if amount <= 0:
            st.warning("Enter a valid investment amount.")
        elif shares == 0:
            st.warning("Investment amount is insufficient to buy one share.")
        else:
            stop_loss = round(entry_price * 0.95, 2)
            target = round(entry_price * 1.15, 2)
            max_loss = round((entry_price - stop_loss) * shares, 2)
            max_profit = round((target - entry_price) * shares, 2)
            rr_ratio = round(max_profit / max_loss, 2) if max_loss > 0 else 0

            sec("Investment Panel")
            a, b, c, d = st.columns(4)
            a.metric("Selected Stock", selected["Stock"])
            b.metric("Amount", f"₹{amount:,.2f}")
            c.metric("Entry Price", f"₹{entry_price:,.2f}")
            d.metric("Shares", f"{shares}")
            a, b, c, d = st.columns(4)
            a.metric("Stop Loss", f"₹{stop_loss:,.2f}")
            b.metric("Target", f"₹{target:,.2f}")
            c.metric("Max Loss", f"₹{max_loss:,.2f}")
            d.metric("Max Profit", f"₹{max_profit:,.2f}")
            st.metric("R:R Ratio", f"{rr_ratio}:1")


# ══════════════════════════════════════════════════════════════════════════════
# AI CHAT — Nifty 50 beginner chatbot (real data: price, 52W range, RSI, SMA20/50)
# ══════════════════════════════════════════════════════════════════════════════
elif page == "AI Chat":
    left, right = st.columns([2, 3], gap="large")     # text on the left, chat on the right
    with left:
        page_title("AI Stock Assistant", "Nifty 50 Stock Chatbot · Price · RSI · SMA · Type a question below")

    # ---------- STEP 1: ALLOWED STOCKS ----------
    STOCKS = {
        "ADANIENT.NS": ["ADANIENT"],
        "ADANIPORTS.NS": ["ADANIPORTS"],
        "APOLLOHOSP.NS": ["APOLLOHOSP"],
        "ASIANPAINT.NS": ["ASIANPAINT", "ASIAN PAINTS"],
        "AXISBANK.NS": ["AXISBANK", "AXIS BANK"],
        "BAJAJ-AUTO.NS": ["BAJAJ-AUTO", "BAJAJ AUTO"],
        "BAJAJFINSV.NS": ["BAJAJFINSV"],
        "BAJFINANCE.NS": ["BAJFINANCE", "BAJAJ FINANCE"],
        "BHARTIARTL.NS": ["BHARTIARTL", "AIRTEL"],
        "BEL.NS": ["BEL", "BHARAT ELECTRONICS"],
        "BSE.NS": ["BSE"],
        "CIPLA.NS": ["CIPLA"],
        "COALINDIA.NS": ["COALINDIA"],
        "ETERNAL.NS": ["ETERNAL", "ZOMATO"],
        "DRREDDY.NS": ["DRREDDY"],
        "EICHERMOT.NS": ["EICHERMOT"],
        "GRASIM.NS": ["GRASIM"],
        "HCLTECH.NS": ["HCLTECH"],
        "HDFCBANK.NS": ["HDFCBANK", "HDFC BANK"],
        "HDFCLIFE.NS": ["HDFCLIFE", "HDFC LIFE"],
        "INDIGO.NS": ["INDIGO", "INTERGLOBE"],
        "HINDALCO.NS": ["HINDALCO"],
        "HINDUNILVR.NS": ["HINDUNILVR", "HUL"],
        "ICICIBANK.NS": ["ICICIBANK", "ICICI BANK"],
        "JIOFIN.NS": ["JIOFIN", "JIO FINANCIAL"],
        "INFY.NS": ["INFY", "INFOSYS"],
        "ITC.NS": ["ITC"],
        "JSWSTEEL.NS": ["JSWSTEEL"],
        "KOTAKBANK.NS": ["KOTAKBANK", "KOTAK"],
        "LT.NS": ["LT", "L&T"],
        "MAXHEALTH.NS": ["MAXHEALTH", "MAX HEALTHCARE"],
        "M&M.NS": ["M&M", "MAHINDRA"],
        "MARUTI.NS": ["MARUTI"],
        "NESTLEIND.NS": ["NESTLEIND", "NESTLE"],
        "NTPC.NS": ["NTPC"],
        "ONGC.NS": ["ONGC"],
        "POWERGRID.NS": ["POWERGRID"],
        "RELIANCE.NS": ["RELIANCE"],
        "SBILIFE.NS": ["SBILIFE", "SBI LIFE"],
        "SBIN.NS": ["SBIN", "SBI"],
        "SUNPHARMA.NS": ["SUNPHARMA", "SUN PHARMA"],
        "TMPV.NS": ["TMPV", "TATAMOTORS", "TATA MOTORS"],
        "TATACONSUM.NS": ["TATACONSUM"],
        "TATASTEEL.NS": ["TATASTEEL", "TATA STEEL"],
        "TCS.NS": ["TCS"],
        "TECHM.NS": ["TECHM", "TECH MAHINDRA"],
        "TITAN.NS": ["TITAN"],
        "ULTRACEMCO.NS": ["ULTRACEMCO", "ULTRATECH"],
        "SHRIRAMFIN.NS": ["SHRIRAMFIN", "SHRIRAM FINANCE"],
        "TRENT.NS": ["TRENT"],
    }

    # ---------- STEP 2: FIND STOCKS ----------
    def find_stocks(question):
        text = question.upper()
        found = []

        for ticker, names in STOCKS.items():
            for name in names:
                if f" {name} " in f" {text.replace('?', ' ').replace(',', ' ').replace('.', ' ')} ":
                    found.append(ticker)
                    break

        return found

    # ---------- STEP 3: RSI ----------
    def chat_rsi(close, period=14):
        change = close.diff()

        gain = change.clip(lower=0)
        loss = -change.clip(upper=0)

        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

        rs = avg_gain / avg_loss

        return 100 - (100 / (1 + rs))

    # ---------- STEP 4: GET STOCK DATA ----------
    def get_stock_data(ticker):
        prices = yf.Ticker(ticker).history(period="1y", auto_adjust=False)["Close"].dropna()

        if len(prices) < 50:
            return f"{ticker}: data unavailable."

        latest = prices.iloc[-1]
        high = prices.max()
        low = prices.min()

        sma20 = prices.tail(20).mean()
        sma50 = prices.tail(50).mean()

        vs_sma20 = (latest / sma20 - 1) * 100
        vs_sma50 = (latest / sma50 - 1) * 100

        latest_rsi = chat_rsi(prices).iloc[-1]

        return (
            f"STOCK: {ticker} (prices in INR)\n"
            f"Latest price: {latest:.2f}\n"
            f"52-week high: {high:.2f} | 52-week low: {low:.2f}\n"
            f"RSI(14): {latest_rsi:.1f}\n"
            f"SMA20: {sma20:.2f} (price is {vs_sma20:+.1f}% vs SMA20)\n"
            f"SMA50: {sma50:.2f} (price is {vs_sma50:+.1f}% vs SMA50)"
        )

    # ---------- STEP 5: AI RULES ----------
    SYSTEM_PROMPT = """You are a stock market assistant for beginners.
You ONLY answer stock market questions (investing, trading, indicators like RSI/SMA).
For specific stocks you ONLY cover the Nifty 50 stocks whose data is supplied.
If the question is off-topic, or about a stock without supplied data, politely refuse.

Rules:
- Use only the supplied data. Never invent prices, news or financial figures.
- Keep the answer short (under 200 words): a short "Facts" list, then "What it means",
  then "Risks".
- Explain indicators in simple words.
- Separate facts from assumptions. Never guarantee profits.
- End with: Educational purpose only, not financial advice."""

    # ---------- STEP 6: CHATBOT ----------
    @st.cache_resource
    def get_chat_model():
        return ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, api_key=GROQ_API_KEY)

    if "chat_last_stocks" not in st.session_state:
        st.session_state.chat_last_stocks = []

    with right:
        st.markdown('<div style="height:1.6rem"></div>', unsafe_allow_html=True)   # line up with the heading
        if st.session_state.chat_history:
            if st.button("Clear Chat →", key="clear_chat_btn"):
                st.session_state.chat_history = []
                st.session_state.chat_last_stocks = []
                st.rerun()

        # show the saved chat
        for msg in st.session_state.chat_history:
            with st.chat_message("user" if isinstance(msg, HumanMessage) else "assistant"):
                st.write(msg.content)

        new_messages = st.container()
        question = (st.chat_input("You:", key="main_chat_input") or "").strip()

        if question:
            with new_messages.chat_message("user"):
                st.write(question)

            stocks = find_stocks(question) or st.session_state.chat_last_stocks
            st.session_state.chat_last_stocks = stocks

            if not GROQ_API_KEY:
                st.error("Groq API key not found. Set GROQ_API_KEY in your .env file.")
            else:
                try:
                    with st.spinner("Thinking…"):
                        # Get stock data
                        if stocks:
                            data = "\n\n".join(get_stock_data(t) for t in stocks[:5])
                        else:
                            data = "No stock data supplied."

                        # Prepare AI messages
                        message = SystemMessage(content=SYSTEM_PROMPT)
                        question_message = HumanMessage(content=f"""
STOCK DATA:
{data}

QUESTION:
{question}
""")
                        messages = [message] + st.session_state.chat_history[-6:] + [question_message]

                        # Get AI response
                        reply = get_chat_model().invoke(messages).content

                    # Save chat history
                    st.session_state.chat_history.append(HumanMessage(content=question))
                    st.session_state.chat_history.append(AIMessage(content=reply))
                    st.rerun()

                except Exception as e:
                    st.error(f"Error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# WATCHLIST — FULLY FIXED FOR RENDER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Watchlist":
    page_title("Watchlist", "Track your stocks · Latest prices · Key metrics")

    lc, rc = st.columns([1, 3], gap="large")
    with lc:
        sec("Add Stock")
        wl_sel_opts = ["— pick a stock —"] + NIFTY50_STOCKS
        wl_sel = st.selectbox("Nifty 50 Quick Add", options=wl_sel_opts, index=0,
                              key="wl_select_ns", label_visibility="collapsed")
        add_ = st.button("Add →", width="stretch", key="wl_add_btn")
        st.markdown(f"""
<div style="margin-top:0.8rem;font-family:'DM Mono',monospace;font-size:0.72rem;
            color:rgba(255,255,255,0.25);text-align:center;padding:0.5rem;
            background:rgba(255,255,255,0.02);border-radius:6px;">
  {len(st.session_state.watchlist)} stock(s) tracked · NSE only
</div>""", unsafe_allow_html=True)

    if add_:
        to_add = wl_sel if wl_sel != "— pick a stock —" else ""
        if not to_add:
            with rc:
                st.warning("Please select a stock from the dropdown.")
        elif not to_add.endswith(".NS"):
            with rc:
                st.error("Only NSE (.NS) stocks supported.")
        elif to_add in st.session_state.watchlist:
            with rc:
                st.info(f"{to_add} is already in your watchlist.")
        else:
            add_ok  = False
            add_err = ""
            try:
                # Use robust fetch — handles MultiIndex automatically
                h_check = get_stock_data_robust(to_add, '5d', '1d')
                if not h_check.empty and 'Close' in h_check.columns and len(h_check) >= 1:
                    add_ok = True
                else:
                    add_err = f"No market data for {to_add}. It may be unavailable right now."
            except Exception as ex:
                add_err = f"Could not validate {to_add}: {ex}"

            if add_ok:
                st.session_state.watchlist.append(to_add)
                st.rerun()
            else:
                with rc:
                    st.error(add_err)

    with rc:
        if not st.session_state.watchlist:
            empty_state("◇", "Your watchlist is empty — add tickers in the left panel")
        else:
            sec("Your Stocks")
            to_remove = None
            for sym in st.session_state.watchlist:
                fetch_ok = False
                cv = chg = 0.0
                pe_ = mc_ = name = "N/A"
                try:
                    # Use robust fetch for MultiIndex safety
                    h_ = get_stock_data_robust(sym, '5d', '1d')
                    t_ = yf.Ticker(sym)
                    i_ = safe_info(t_)

                    if not h_.empty and 'Close' in h_.columns:
                        close_vals = h_['Close'].dropna()
                        if len(close_vals) >= 2:
                            pv   = float(close_vals.iloc[-2])
                            cv   = float(close_vals.iloc[-1])
                            chg  = ((cv - pv) / pv) * 100 if pv else 0.0
                        elif len(close_vals) == 1:
                            cv   = float(close_vals.iloc[-1])
                            chg  = 0.0
                        fetch_ok = cv > 0

                    mc   = i_.get('marketCap')
                    mc_  = f"Rs.{mc/1e9:.1f}B" if mc else "N/A"
                    pe   = i_.get('trailingPE')
                    pe_  = f"{pe:.1f}" if isinstance(pe, (int, float)) else "N/A"
                    raw_name = i_.get('shortName','') or i_.get('longName','') or sym
                    name = str(raw_name)[:22]
                except Exception:
                    fetch_ok = False

                chg_col   = "#22c55e" if chg >= 0 else "#ef4444"
                chg_arrow = "▲" if chg >= 0 else "▼"
                chg_sign  = "+" if chg >= 0 else ""

                col_main, col_remove = st.columns([10, 1])
                with col_main:
                    if fetch_ok:
                        st.markdown(f"""
<div class="wl-row">
  <div style="display:flex;flex-direction:column;min-width:130px;">
    <span class="wl-ticker">{sym}</span>
    <span style="font-family:'DM Mono',monospace;font-size:0.65rem;color:rgba(255,255,255,0.28);margin-top:1px;">{name}</span>
  </div>
  <div class="wl-price">Rs.{cv:,.2f}</div>
  <div class="wl-chg" style="color:{chg_col};">{chg_arrow} {chg_sign}{abs(chg):.2f}%</div>
  <div class="wl-meta">P/E {pe_}</div>
  <div class="wl-meta">{mc_}</div>
</div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
<div class="wl-row" style="opacity:0.5;">
  <div style="display:flex;flex-direction:column;min-width:130px;">
    <span class="wl-ticker">{sym}</span>
    <span style="font-family:'DM Mono',monospace;font-size:0.65rem;color:rgba(255,255,255,0.28);margin-top:1px;">Data unavailable</span>
  </div>
  <div class="wl-price" style="color:rgba(255,255,255,0.3);">—</div>
  <div class="wl-chg" style="color:rgba(255,255,255,0.25);">— —</div>
  <div class="wl-meta">—</div><div class="wl-meta">—</div>
</div>""", unsafe_allow_html=True)

                with col_remove:
                    st.markdown('<div style="padding-top:0.35rem;">', unsafe_allow_html=True)
                    if st.button("✕", key=f"wl_rm_{sym}", help=f"Remove {sym}"):
                        to_remove = sym
                    st.markdown('</div>', unsafe_allow_html=True)

            if to_remove:
                st.session_state.watchlist.remove(to_remove)
                st.rerun()

            st.markdown("""
<style>
.wl-row + div [data-testid="stButton"] > button {
  background: rgba(255,255,255,0.04) !important; color: rgba(255,255,255,0.35) !important;
  border: 1px solid rgba(255,255,255,0.08) !important; border-radius: 6px !important;
  font-size: 0.72rem !important; padding: 0.3rem 0.5rem !important;
  min-height: 0 !important; height: auto !important; line-height: 1 !important;
  letter-spacing: 0 !important; text-transform: none !important;
  transition: background 0.18s, color 0.18s !important;
}
.wl-row + div [data-testid="stButton"] > button:hover {
  background: rgba(255,255,255,0.1) !important; color: rgba(255,255,255,0.75) !important;
  border-color: rgba(255,255,255,0.18) !important;
  transform: none !important; box-shadow: none !important;
}
</style>""", unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════════════════════
# NEWS
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# NEWS  — with NLTK VADER + Logistic Regression Sentiment
# ══════════════════════════════════════════════════════════════════════════════
elif page == "News":
    page_title("Market News", "Finnhub · FinBERT + VADER Sentiment AI")

    if NLP_AVAILABLE:
        nltk.download("vader_lexicon", quiet=True)

    @st.cache_data(ttl=1800, show_spinner=False)
    def get_news():
        response = requests.get(
            "https://finnhub.io/api/v1/news",
            params={"category": "general", "token": FINNHUB_KEY},
            timeout=20,
        )
        response.raise_for_status()
        return response.json()

    def vader_label(score):
        if score >= 0.05:
            return "Positive"
        if score <= -0.05:
            return "Negative"
        return "Neutral"

    # ── Sidebar controls ──────────────────────────────────────────────────────
    lc, rc = st.columns([1, 3], gap="large")
    with lc:
        sec("Filters")
        srch = st.text_input(
            "Search headlines",
            placeholder="e.g. Nifty, RBI, earnings…",
            key="news_srch",
            label_visibility="collapsed",
        )

        sent_filter = st.selectbox(
            "Filter by Sentiment",
            options=["All", "Positive 📈", "Neutral ➖", "Negative 📉"],
            key="news_sent_filter",
            label_visibility="collapsed",
        )

        engine = st.radio("Sentiment engine", ["FinBERT", "VADER"],
                          key="news_engine")

        show_vader = st.checkbox("Show VADER score bar", value=True, key="news_show_vader")

        if st.button("Refresh →", width="stretch", key="news_refresh"):
            get_news.clear()
            st.rerun()

        if not NLP_AVAILABLE:
            st.warning("Install `nltk`, `transformers` and `torch` for sentiment analysis.")

    # ── Main content ──────────────────────────────────────────────────────────
    with rc:
        nl = []
        if not FINNHUB_KEY:
            st.error("FINNHUB_API_KEY not found in .env")
        else:
            try:
                with st.spinner("Loading news…"):
                    news = get_news()
                nl = [n for n in news if (n.get("headline") or "").strip()][:10]
            except requests.RequestException as e:
                # the error text can contain the API key, so show only its type
                st.error(f"Could not fetch news ({type(e).__name__}).")

        # keyword filter
        if srch:
            nl = [
                n for n in nl
                if srch.lower() in (n.get('headline') or '').lower()
                or srch.lower() in (n.get('summary') or '').lower()
            ]

        if not nl:
            empty_state("◈", "No articles found — try refreshing")
        else:
            vader_m = finbert = None
            try:
                with st.spinner("Loading models..."):
                    if NLP_AVAILABLE:
                        vader_m = SentimentIntensityAnalyzer()
                    if engine == "FinBERT":
                        finbert = load_finbert()
            except Exception as e:
                st.warning(f"Could not load a sentiment model: {e}")

            display_articles = []
            for art in nl:
                text = art["headline"].strip()
                label, color, conf, compound = "N/A", "rgba(255,255,255,0.3)", 0.0, 0.0
                if vader_m:
                    compound = vader_m.polarity_scores(text)["compound"]

                if finbert is not None:
                    result = finbert(text, truncation=True)[0]
                    label = result["label"].capitalize()
                    conf = round(float(result["score"]) * 100, 1)
                elif engine == "VADER" and vader_m:
                    label = vader_label(compound)
                    conf = round(abs(compound) * 100, 1)

                if label != "N/A":
                    color = {"Positive": "#22c55e", "Negative": "#ef4444"}.get(label, "rgba(255,255,255,0.4)")
                display_articles.append((art, text, label, color, conf, compound))

            # sentiment filter
            if sent_filter != "All":
                keyword = sent_filter.split()[0]   # "Positive" / "Neutral" / "Negative"
                display_articles = [
                    x for x in display_articles if x[2] == keyword
                ]

            # ── Summary strip ─────────────────────────────────────────────────
            if any(x[2] != "N/A" for x in display_articles):
                pos_c = sum(1 for x in display_articles if x[2] == "Positive")
                neu_c = sum(1 for x in display_articles if x[2] == "Neutral")
                neg_c = sum(1 for x in display_articles if x[2] == "Negative")
                total = len(display_articles) or 1
                pos_pct = round(pos_c / total * 100)
                neg_pct = round(neg_c / total * 100)
                neu_pct = 100 - pos_pct - neg_pct

                st.markdown(f"""
<div style="display:flex;gap:0.6rem;margin-bottom:1.1rem;flex-wrap:wrap;">
  <div style="background:rgba(34,197,94,0.08);border:1px solid rgba(34,197,94,0.2);
              border-radius:8px;padding:0.55rem 1rem;flex:1;min-width:100px;text-align:center;">
    <div style="font-family:'Inter',sans-serif;font-size:1.3rem;font-weight:800;color:#22c55e;">{pos_c}</div>
    <div style="font-family:'DM Mono',monospace;font-size:0.62rem;color:rgba(255,255,255,0.3);
                text-transform:uppercase;letter-spacing:0.1em;">Positive · {pos_pct}%</div>
  </div>
  <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);
              border-radius:8px;padding:0.55rem 1rem;flex:1;min-width:100px;text-align:center;">
    <div style="font-family:'Inter',sans-serif;font-size:1.3rem;font-weight:800;color:rgba(255,255,255,0.6);">{neu_c}</div>
    <div style="font-family:'DM Mono',monospace;font-size:0.62rem;color:rgba(255,255,255,0.3);
                text-transform:uppercase;letter-spacing:0.1em;">Neutral · {neu_pct}%</div>
  </div>
  <div style="background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.2);
              border-radius:8px;padding:0.55rem 1rem;flex:1;min-width:100px;text-align:center;">
    <div style="font-family:'Inter',sans-serif;font-size:1.3rem;font-weight:800;color:#ef4444;">{neg_c}</div>
    <div style="font-family:'DM Mono',monospace;font-size:0.62rem;color:rgba(255,255,255,0.3);
                text-transform:uppercase;letter-spacing:0.1em;">Negative · {neg_pct}%</div>
  </div>
  <div style="background:rgba(212,175,55,0.06);border:1px solid rgba(212,175,55,0.15);
              border-radius:8px;padding:0.55rem 1rem;flex:1;min-width:100px;text-align:center;">
    <div style="font-family:'Inter',sans-serif;font-size:1.3rem;font-weight:800;
                color:rgba(212,175,55,0.85);">{total}</div>
    <div style="font-family:'DM Mono',monospace;font-size:0.62rem;color:rgba(255,255,255,0.3);
                text-transform:uppercase;letter-spacing:0.1em;">Total Articles</div>
  </div>
</div>
""", unsafe_allow_html=True)

            # ── Article cards ─────────────────────────────────────────────────
            if not display_articles:
                empty_state("◈", f"No {sent_filter} articles found")
            else:
                for art, text, label, color, conf, compound in display_articles:
                    hl  = art.get('headline', 'No Headline')
                    src = art.get('source', 'Unknown')
                    sm  = art.get('summary', '')
                    url = art.get('url', '#')
                    if not isinstance(url, str) or not url.startswith("http"):
                        url = "#"
                    summary_text = sm[:260] + ("…" if len(sm) > 260 else "")

                    # VADER compound bar  [-1 … +1]  →  width 0–100%
                    bar_pct      = round((compound + 1) / 2 * 100, 1)   # map to 0–100
                    bar_color    = color if label != "N/A" else "rgba(255,255,255,0.15)"
                    sent_icon    = {"Positive": "📈", "Negative": "📉", "Neutral": "➖"}.get(label, "")

                    vader_html = ""
                    if show_vader and vader_m and label != "N/A":
                        vader_html = f"""
<div style="margin:0.5rem 0 0.6rem;">
  <div style="display:flex;justify-content:space-between;margin-bottom:3px;">
    <span style="font-family:'DM Mono',monospace;font-size:0.6rem;color:rgba(255,255,255,0.25);
                 letter-spacing:0.1em;text-transform:uppercase;">VADER Score</span>
    <span style="font-family:'Inter',sans-serif;font-size:0.68rem;font-weight:700;color:{bar_color};">
      {compound:+.3f}
    </span>
  </div>
  <div style="background:rgba(255,255,255,0.06);border-radius:3px;height:3px;overflow:hidden;">
    <div style="width:{bar_pct}%;height:100%;background:{bar_color};border-radius:3px;
                transition:width 0.4s ease;"></div>
  </div>
</div>"""

                    conf_html = ""
                    if label != "N/A":
                        conf_html = (f'<span style="font-family:\'DM Mono\',monospace;font-size:0.6rem;'
                                     f'color:rgba(255,255,255,0.22);margin-left:0.4rem;">{conf}% conf</span>')

                    st.markdown(flat_html(f"""
<div class="news-card">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.3rem;flex-wrap:wrap;gap:0.4rem;">
    <div class="news-card-meta" style="margin:0;">{html.escape(src)}</div>
    <div style="display:flex;align-items:center;gap:0.35rem;">
      <span style="font-family:'DM Mono',monospace;font-size:0.68rem;font-weight:600;
                   color:{color};letter-spacing:0.06em;">{sent_icon} {label}</span>
      {conf_html}
    </div>
  </div>
  <div class="news-card-headline">{html.escape(hl)}</div>
  {vader_html}
  <div class="news-card-summary">{html.escape(summary_text)}</div>
  <a href="{url}" target="_blank" class="news-card-link">Read article &#8594;</a>
</div>"""), unsafe_allow_html=True)
# ══════════════════════════════════════════════════════════════════════════════
# PDF CHAT — RAG-powered document Q&A
# ══════════════════════════════════════════════════════════════════════════════


# FINANCIAL REPORT AI — Stock Market RAG using Groq
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# AI PATTERN DETECTION — candle rules + CNN second opinion
# ══════════════════════════════════════════════════════════════════════════════
elif page == "AI Vision":
    page_title("AI Pattern Detection", "Candlestick patterns · Candle rules + CNN second opinion")
    tab_predict, tab_dataset, tab_train = st.tabs(["Predict", "Step 1 · Dataset", "Step 2 · Train"])

    with tab_dataset:
        st.write("Downloads price history, makes pictures of 5 candles and saves dataset.npz.")
        if st.button("Create Dataset →", key="vision_dataset_btn", width="stretch"):
            make_dataset()

    with tab_train:
        st.write("Trains the CNN on dataset.npz and saves pattern_cnn.keras. This can take a long time.")
        if st.button("Train CNN →", key="vision_train_btn", width="stretch"):
            if tf is None:
                st.error("TensorFlow is not installed. Run: pip install tensorflow")
            elif not os.path.exists(DATASET_FILE):
                st.warning("dataset.npz not found. Run Step 1 first.")
            else:
                train_model()

    with tab_predict:
        lc, rc = st.columns([1, 3], gap="large")
        with lc:
            sec("Select Stock")
            scan_sym = st.selectbox("Nifty 50 Stock", ["— select a stock —"] + NIFTY50_STOCKS,
                                    key="vision_stock", label_visibility="collapsed")
            if st.button("Scan Patterns →", key="vision_scan_btn", width="stretch"):
                if scan_sym in NIFTY50_STOCKS:
                    st.session_state.vision_scanned = scan_sym
                else:
                    st.warning("Please select a stock first.")
            pattern_box = st.empty()    # filled after the scan

        with rc:
            ready = scan_sym in NIFTY50_STOCKS and st.session_state.get("vision_scanned") == scan_sym
            df = chart = pd.DataFrame()
            if ready:
                with st.spinner("Scanning…"):
                    try:
                        df, chart = get_candles(scan_sym)
                    except Exception:
                        pass

            if not ready:
                empty_state("◑", "Select a stock and click Scan Patterns")
            elif len(df) < 64:
                st.error("Not enough data. Check the stock symbol and your internet.")
            else:
                cnn = load_pattern_model() if os.path.exists(MODEL_FILE) else None
                old_model = cnn is not None and tuple(cnn.input_shape[1:3]) != (96, 40)
                rows = scan_patterns(df, None if old_model else cnn)
                latest = rows[-1]
                found = [r for r in rows if r["pattern"] != "No Pattern"]
                if found:       # newest pattern, shown under the stock box
                    pattern_box.markdown(pattern_card(found[-1], found[-1] is latest), unsafe_allow_html=True)
                else:
                    pattern_box.info("No pattern found in the last 60 days.")

                p1, p2, p3 = st.columns(3)
                p1.metric(f"Final pattern · {latest['date']:%d %b}", latest["pattern"])
                p2.metric("CNN opinion", latest["cnn"])
                p3.metric("CNN sure", f"{latest['sure']}%" if latest["sure"] else "—")
                if len(chart) > len(df):
                    st.caption("Today's candle is still forming, so it is not scanned until 3:45 PM.")
                if old_model:
                    st.warning("Your pattern_cnn.keras is from the old code. Run Step 1 and Step 2 again.")
                elif cnn is None:
                    st.caption("CNN model not loaded. Patterns are found by the candle rules.")

                last30 = chart.tail(30)
                fig = candle_chart(chart, f"{scan_sym.replace('.NS', '')} - latest: {latest['pattern']}", last=30)
                if fig:
                    marks = [r for r in found if r["date"] in last30.index]
                    top = float(last30["High"].max())
                    low = float(last30["Low"].min())
                    step = (top - low) * 0.09 or top * 0.01
                    used = {}           # label height -> candle number of its last label
                    for r in marks:
                        x = last30.index.get_loc(r["date"])
                        level = 1       # lowest height with no label in the 4 candles before
                        while level in used and x - used[level] < 5:
                            level += 1
                        used[level] = x
                        colour = PATTERN_COLORS.get(r["pattern"], "#232526")
                        fig.add_annotation(
                            x=r["date"], y=float(last30["High"].iloc[x]), text=r["pattern"],
                            showarrow=True, arrowhead=2, arrowcolor=colour, ax=0,
                            ay=top + step * level, ayref="y",
                            font=dict(size=10, color=colour), bgcolor="#ffffff", row=1, col=1)
                    highest_label = top + step * (max(used, default=1) + 1)
                    fig.update_yaxes(range=[low * 0.99, highest_label], secondary_y=False)
                    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})

                sec("Patterns in last 60 days (newest first)")
                if found:
                    table = [{"Date": r["date"].strftime("%d %b %Y"), "Pattern": r["pattern"],
                              "CNN opinion": r["cnn"],
                              "CNN sure %": str(r["sure"]) if r["sure"] else "-"}
                             for r in reversed(found)]
                    st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
                else:
                    st.info("No patterns found.")


elif page == "Financial Report AI":
    left, right = st.columns([2, 3], gap="large")     # text on the left, chat on the right
    with left:
        page_title("Financial Reports AI", "Upload a PDF · Ask questions · Groq AI · ChromaDB")

    if not PDF_RAG_AVAILABLE:
        st.error("Required packages missing. Run: `pip install langchain-community langchain-huggingface "
                 "langchain-groq langchain-text-splitters chromadb pypdf sentence-transformers`")
        st.stop()

    if not GROQ_API_KEY:
        st.warning("Groq API key not found. Set GROQ_API_KEY in your .env file.")

    with right:
        st.markdown('<div style="height:1.6rem"></div>', unsafe_allow_html=True)   # line up with the heading
        uploaded_file = left.file_uploader("Upload Financial PDF", type=["pdf"], key="rag_pdf_uploader")

        # =========================
        # LOAD PDF, SPLIT, EMBED, STORE IN CHROMADB
        # =========================
        @st.cache_resource(show_spinner=False)
        def build_rag(file_bytes):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                pdf_path = tmp.name

            try:
                docs = PyPDFLoader(pdf_path).load()
            finally:
                os.remove(pdf_path)

            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(docs)
            if not chunks:
                raise ValueError("No readable text in this PDF. It may be a scanned PDF.")

            embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

            # one collection for each PDF, so two PDFs never get mixed
            vectorstore = Chroma(
                collection_name=f"pdf_{hashlib.md5(file_bytes).hexdigest()}",
                embedding_function=embedding_model,
                persist_directory="chroma_db",
            )
            if not vectorstore.get(limit=1)["ids"]:       # add the chunks only once
                vectorstore.add_documents(chunks)

            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
            )
            return retriever, len(docs), len(chunks)

        # =========================
        # PROMPT TEMPLATE
        # =========================
        RAG_SYSTEM = """
You are a helpful AI assistant.

Use ONLY the provided context to answer.

If the answer is not available in context,
say:
'I could not find the answer in the document.'
"""

        RAG_HUMAN = """
Context:
{context}

Question:
{question}
"""

        if uploaded_file is None:
            empty_state("◉", "Upload a PDF to start asking questions")
        else:
            file_bytes = uploaded_file.getvalue()
            try:
                with st.spinner("Reading the PDF and creating ChromaDB…"):
                    retriever, n_pages, n_chunks = build_rag(file_bytes)
            except Exception as e:
                st.error(f"Failed to process PDF: {e}")
                st.stop()

            st.success(f"RAG SYSTEM READY · Total Pages Loaded: {n_pages} · Total Chunks Created: {n_chunks}")

            # a new PDF starts a new chat
            file_id = hashlib.md5(file_bytes).hexdigest()
            if st.session_state.get("rag_file") != file_id:
                st.session_state.rag_file = file_id
                st.session_state.rag_chat = []

            # =========================
            # CHAT
            # =========================
            for role, text in st.session_state.rag_chat:
                with st.chat_message(role):
                    st.write(text)

            new_messages = st.container()
            query = (st.chat_input("You:", key="rag_chat_input") or "").strip()

            if query:
                with new_messages.chat_message("user"):
                    st.write(query)

                if not GROQ_API_KEY:
                    st.error("Set GROQ_API_KEY in your .env file.")
                else:
                    try:
                        with st.spinner("Thinking…"):
                            # Retrieve relevant chunks
                            docs = retriever.invoke(query)

                            # Combine context
                            context = "\n\n".join([doc.page_content for doc in docs])

                            # Final prompt
                            prompt = ChatPromptTemplate.from_messages(
                                [("system", RAG_SYSTEM), ("human", RAG_HUMAN)])
                            final_prompt = prompt.invoke({"context": context, "question": query})

                            # Generate answer
                            llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2, api_key=GROQ_API_KEY)
                            response = llm.invoke(final_prompt)

                        st.session_state.rag_chat += [("user", query), ("assistant", response.content)]
                        st.rerun()

                    except Exception as e:
                        st.error(f"Error: {e}")