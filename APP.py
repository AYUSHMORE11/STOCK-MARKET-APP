# ══════════════════════════════════════════════════════════════════════════════
# ALL LIBRARIES
# ══════════════════════════════════════════════════════════════════════════════
# Standard Python
import os, re, base64, hashlib, html, random, tempfile, warnings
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


def load_asset(name):
    """Read a CSS or HTML file from the assets folder."""
    with open(os.path.join(APP_DIR, "assets", name), encoding="utf-8") as file:
        return file.read()


@st.cache_resource(show_spinner=False)
def load_templates():
    """templates.html split into named pieces (each starts with <!-- @name -->)."""
    parts = re.split(r"<!-- @(\w+) -->\n", load_asset("templates.html"))
    return {name: body[:-1] for name, body in zip(parts[1::2], parts[2::2])}


def load_html(template, /, **values):
    """One piece of HTML with its [[v1]], [[v2]]... places filled in."""
    return re.sub(r"\[\[(v\d+)\]\]", lambda m: str(values[m.group(1)]), load_templates()[template])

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

st.markdown(load_html('common_1', v1=load_asset('style.css')), unsafe_allow_html=True)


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
        drawing += (load_html('pattern_card_1', v1=x, v2=100 - h, v3=x, v4=100 - l, v5=colour, v6=x - 13, v7=100 - max(o, c), v8=max(abs(c - o), 3), v9=colour))
        x += 44
    when = "Latest candle" if is_latest else "Last pattern seen"
    return flat_html(load_html('pattern_card_2', v1=when, v2=format(row['date'], '%d %b'), v3=len(candles), v4='s' if len(candles) > 1 else '', v5=PATTERN_COLORS[row['pattern']], v6=row['pattern'], v7=drawing, v8=text))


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
    "BAJAJHCARE.NS",     # extra stock, not part of the Nifty 50 index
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


def candle_chart(data, title, last=None, interval="1d", prev_close=None, volume=True):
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

    intraday = interval in ('1m', '5m', '15m', '30m', '90m')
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
    if volume:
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
                       text=load_html('candle_chart_1', v1=format(c, ',.2f')), bgcolor=tag, borderpad=3,
                       font=dict(color="#ffffff", size=11))

    header = (load_html('candle_chart_2', v1=title, v2=tone, v3=format(change, '+,.2f'), v4=format(pct, '+.2f'), v5=name, v6=tone, v7=format(o, ',.2f'), v8=tone, v9=format(h, ',.2f'), v10=tone, v11=format(l, ',.2f'), v12=tone, v13=format(c, ',.2f')))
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
            step = int(interval[:-1])                              # candle size in minutes
            day_end = 9.25 + -(-375 // step) * step / 60          # room for the last candle of the day
            breaks.append(dict(bounds=[day_end, 9.25], pattern="hour"))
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
        return (load_html('item_html_1', v1=name, v2=format(price, ',.2f'), v3=col, v4=arrow, v5=sign, v6=format(chg, '.2f')))
    cells = [load_html('render_ticker_bar_1', v1=item_html(*i)) for i in items]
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
        label = load_html('render_ticker_bar_2', v1=session_name(max(dates)), v2=format(max(dates), '%d %b'))
    st.markdown(flat_html(load_html('render_ticker_bar_3', v1=n * step, v2=n * step, v3=n, v4=sizes, v5=label, v6=track)), unsafe_allow_html=True)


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
        return load_html('nifty_chart_html_1')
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
        hovers += (load_html('nifty_chart_html_2', v1=format(left, '.3f'), v2=format(right - left, '.3f'), v3=format(x, '.1f'), v4=format(x, '.1f'), v5=format(y / 2, '.2f'), v6=colour, v7=side, v8=format(x, '.1f'), v9=format(day, '%d %b %Y'), v10=format(close, ',.2f'), v11=cls, v12=format(chg, '+.2f')))
    return (load_html('nifty_chart_html_3', v1=line, v2=colour, v3=line, v4=colour, v5=hovers))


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
        plots += (load_html('chart_ranges_html_1', v1=label, v2=cls, v3=label, v4=format(change, '+.2f'), v5=nifty_chart_html(part)))
    return load_html('chart_ranges_html_2', v1=buttons, v2=plots)


def dashboard_html():
    """Index cards, market breadth, Nifty chart, sector heatmap and top movers."""
    snap = get_market_snapshot()
    quotes = snap["quotes"]
    na = load_html('dashboard_html_1')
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
        body = load_html('dashboard_html_2', v1=format(price, ',.2f'), v2=pct_class(chg), v3=format(chg, '+.2f'))
    cards = load_html('dashboard_html_3', v1=body)
    market_open = bool(market_date) and data_status(market_date).startswith("Intraday")
    names = ("Day high", "Day low") if market_open else (f"{session_name(market_date)} high", f"{session_name(market_date)} low")
    for i, (label, cls) in enumerate(zip(names, ("d-up", "d-dn"))):
        body = load_html('dashboard_html_4', v1=cls, v2=format(snap['day'][i], ',.2f')) if snap["day"] else na
        cards += load_html('dashboard_html_5', v1=label, v2=body)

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
    labels = (load_html('dashboard_html_6', v1=ups, v2=flat)
              + (load_html('dashboard_html_7', v1=gap_tip, v2=missing, v3=html.escape(gap_names)) if missing else "")
              + load_html('dashboard_html_8', v1=downs))
    bar = "".join(load_html('dashboard_html_9', v1=format(v / total * 100, '.2f'), v2=c)
                  for v, c in ((ups, "#22c55e"), (flat, "#777"), (missing, "#2a2a2a"), (downs, "#ef4444")))
    breadth = load_html('dashboard_html_10', v1=labels, v2=bar) if changes else na
    cards += load_html('dashboard_html_11', v1=breadth)

    session = ""
    if market_date and not market_open:
        session = load_html('dashboard_html_12', v1=session_name(market_date), v2=format(market_date, '%d %b'))
    cards += (load_html('dashboard_html_13', v1=session, v2=chart_ranges_html(snap['nifty'])))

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
                rows += (load_html('dashboard_html_14', v1=html.escape(n), v2=format(quotes[n][0], ',.2f'), v3=cls, v4=format(changes[n], '+.2f')))
            else:
                rows += load_html('dashboard_html_15', v1=html.escape(n))
        tiles += (load_html('dashboard_html_16', v1=colour, v2=short, v3=used, v4=value, v5=rows))
    cards += (load_html('dashboard_html_17', v1=session, v2=tiles))

    # top 3 up and down
    movers = list(changes.items())
    up = sorted([x for x in movers if x[1] > 0], key=lambda x: x[1], reverse=True)[:3]
    down = sorted([x for x in movers if x[1] < 0], key=lambda x: x[1])[:3]
    for title, cls, rows in (("Top 3 up", "d-up", up), ("Top 3 down", "d-dn", down)):
        body = "".join(load_html('dashboard_html_18', v1=html.escape(n), v2=cls, v3=format(c, '+.2f'))
                       for n, c in rows) or na
        cards += load_html('dashboard_html_19', v1=cls, v2=title, v3=body)

    status = data_status(market_date) if market_date else "Market data unavailable"
    fresh = (load_html('dashboard_html_20', v1=status, v2=format(snap['fetched_at'], '%d %b, %I:%M %p')))
    return load_html('dashboard_html_21', v1=fresh, v2=cards)


DASH_CSS = load_html('common_2', v1=load_asset('dashboard.css'))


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
    brand = (load_html('render_top_nav_1', v1=logo_b64)
             if logo_b64 else
             load_html('render_top_nav_2'))
    st.markdown(flat_html(load_html('render_top_nav_3', v1=brand, v2=colour, v3=status, v4=now.strftime('%H:%M IST'))), unsafe_allow_html=True)

    with st.container(horizontal=True, key="topnav", gap="small"):
        for label, icon, name in PAGES:
            active = st.session_state.active_page == label
            if st.button(name, key=f"nav_{label}", width="content",
                         type="primary" if active else "secondary"):
                st.session_state.active_page = label
                st.rerun()


# ── UI HELPERS ─────────────────────────────────────────────────────────────────
def page_title(title, sub=None, tag=None):
    tag_html = (load_html('page_title_1', v1=tag)) if tag else ""
    sub_html = load_html('page_title_2', v1=sub) if sub else ""
    st.markdown(load_html('page_title_3', v1=title, v2=tag_html, v3=sub_html), unsafe_allow_html=True)

def sec(text):
    st.markdown(load_html('sec_1', v1=text), unsafe_allow_html=True)

def empty_state(icon, msg):
    st.markdown(load_html('empty_state_1', v1=icon, v2=msg), unsafe_allow_html=True)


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

    st.markdown(load_html("disclaimer"), unsafe_allow_html=True)

    st.markdown(load_html("footer"), unsafe_allow_html=True)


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
        st.markdown(load_html("analysis_info"), unsafe_allow_html=True)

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
                "1D": ("1d", "5m", "1 Day"),
                "1W": ("5d", "30m", "1 Week"),
                "1M": ("1mo", "90m", "1 Month"),
                "6M": ("6mo", "1d", "6 Months"),
                "1Y": ("1y", "1wk", "1 Year"),
            }
            choice = st.radio("Chart range", list(charts), horizontal=True,
                              key="analysis_range", label_visibility="collapsed")
            p, i, n = charts[choice]
            daily = load("5d", "1d")
            prev_close = float(daily["Close"].iloc[-2]) if len(daily) > 1 else None
            # same chart design as AI Pattern Detection
            fig = candle_chart(load(p, i), f"{cs.replace('.NS', '')} - {n}",
                               interval=i, prev_close=prev_close, volume=False)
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
        st.markdown(load_html("ai_models"), unsafe_allow_html=True)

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
            st.markdown(load_html('ai_predict_1', v1=r['ticker']), unsafe_allow_html=True)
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
                        load_html('ai_predict_2', v1=format(mse, '.6f'), v2=format(r2, '.4f')),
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

    def pick_stock(number):                     # GO button
        st.session_state.scan_pick = number
        st.session_state.scan_amount_used = st.session_state.get("scan_amount", 10000.0)

    def calculate():                            # CALCULATE button
        st.session_state.scan_amount_used = st.session_state.scan_amount

    if "scan_amount" not in st.session_state:
        st.session_state.scan_amount = 10000.0
    else:                                       # keep the typed amount between reruns
        st.session_state.scan_amount = st.session_state.scan_amount

    def clear_position():                       # CLEAR button
        st.session_state.pop("scan_pick", None)
        st.session_state.scan_amount = 10000.0

    bar_box, run_box = st.columns([3, 1], vertical_alignment="center")
    bar_box.markdown(load_html('scan_rules'), unsafe_allow_html=True)

    if run_box.button("Run Scan →", key="scanner_run_btn", width="stretch"):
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
        st.session_state.pop("scan_pick", None)       # new scan, so wait for GO again

    results = st.session_state.get("scan_results")
    failed = st.session_state.get("scan_failed", [])
    if failed:
        st.warning(f"No data for {len(failed)} stock(s): {', '.join(failed)}")

    if results is None:
        empty_state("⊞", "Click Run Scan to find matching stocks")
    elif not results:
        st.info("No stocks found matching all conditions.")
    else:
        rows_box, side_box = st.columns([1.7, 1], gap="large")

        with rows_box:
            sec("Scan results — click GO to calculate position")
            widths = [1.4, 1.3, 0.8, 0.8, 1.4, 1]
            for number, row in enumerate(results):
                name, price, rsi_col, volume_col, tag, go_col = st.columns(widths, vertical_alignment="center")
                picked = " picked" if st.session_state.get("scan_pick") == number else ""
                name.markdown(load_html('scan_name', v1=picked, v2=row["Stock"]), unsafe_allow_html=True)
                price.markdown(load_html('scan_price', v1=format(row["Price"], ",.2f")), unsafe_allow_html=True)
                rsi_col.markdown(load_html('scan_rsi', v1=format(row["RSI"], ".2f")), unsafe_allow_html=True)
                ratio = row["Volume"] / row["Avg Volume"] if row["Avg Volume"] else 0
                volume_col.markdown(load_html('scan_volume', v1=format(ratio, ".2f")), unsafe_allow_html=True)
                tag.markdown(load_html('scan_tag'), unsafe_allow_html=True)
                go_col.button("GO", key=f"scan_go_{number}", width="stretch",
                              on_click=pick_stock, args=(number,))

        with side_box:
            choice = st.session_state.get("scan_pick")
            if choice is None:
                st.markdown(load_html('scan_waiting'), unsafe_allow_html=True)
            else:
                selected = results[choice]
                amount = st.session_state.scan_amount_used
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
                    capital = shares * entry_price
                    st.markdown(load_html(
                        'scan_position', v1=selected["Stock"], v2=format(selected["RSI"], ".2f"),
                        v3=format(entry_price, ",.2f"), v4=shares, v5=format(capital, ",.0f"),
                        v6=format(amount - capital, ",.0f"), v7=format(stop_loss, ",.2f"),
                        v8=format(target, ",.2f"), v9=format(max_profit, ",.0f"),
                        v10=format(max_loss, ",.0f"), v11=format(max_loss / amount * 100, ".2f"),
                        v12=rr_ratio), unsafe_allow_html=True)

            st.number_input("Investment Amount (Rs.)", min_value=0.0, step=1000.0,
                            key="scan_amount")
            calc_col, clear_col = st.columns([2, 1])
            calc_col.button("Calculate →", key="scan_calculate", width="stretch",
                            on_click=calculate, disabled=st.session_state.get("scan_pick") is None)
            clear_col.button("Clear", key="scan_clear", width="stretch", on_click=clear_position)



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
        "BAJAJHCARE.NS": ["BAJAJHCARE", "BAJAJ HEALTHCARE"],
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
        st.markdown(load_html('ai_chat_1'), unsafe_allow_html=True)   # line up with the heading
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
        st.markdown(load_html('watchlist_1', v1=len(st.session_state.watchlist)), unsafe_allow_html=True)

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
                        st.markdown(load_html('watchlist_2', v1=sym, v2=name, v3=format(cv, ',.2f'), v4=chg_col, v5=chg_arrow, v6=chg_sign, v7=format(abs(chg), '.2f'), v8=pe_, v9=mc_), unsafe_allow_html=True)
                    else:
                        st.markdown(load_html('watchlist_3', v1=sym), unsafe_allow_html=True)

                with col_remove:
                    st.markdown(load_html('watchlist_4'), unsafe_allow_html=True)
                    if st.button("✕", key=f"wl_rm_{sym}", help=f"Remove {sym}"):
                        to_remove = sym
                    st.markdown(load_html('watchlist_5'), unsafe_allow_html=True)

            if to_remove:
                st.session_state.watchlist.remove(to_remove)
                st.rerun()

            st.markdown(load_html('watchlist_6', v1=load_asset('watchlist.css')), unsafe_allow_html=True)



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

                st.markdown(load_html('news_1', v1=pos_c, v2=pos_pct, v3=neu_c, v4=neu_pct, v5=neg_c, v6=neg_pct, v7=total), unsafe_allow_html=True)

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
                        vader_html = load_html('news_2', v1=bar_color, v2=format(compound, '+.3f'), v3=bar_pct, v4=bar_color)

                    conf_html = ""
                    if label != "N/A":
                        conf_html = (load_html('news_3', v1=conf))

                    st.markdown(flat_html(load_html('news_4', v1=html.escape(src), v2=color, v3=sent_icon, v4=label, v5=conf_html, v6=html.escape(hl), v7=vader_html, v8=html.escape(summary_text), v9=url)), unsafe_allow_html=True)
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
        st.markdown(load_html('financial_report_ai_1'), unsafe_allow_html=True)   # line up with the heading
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
