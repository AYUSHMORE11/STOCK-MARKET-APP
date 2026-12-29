# STEP 3: python predict.py
# FINAL answer = candle rules (exact). CNN = second opinion.
import os
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
import matplotlib.pyplot as plt
from patterns import names, clean, find_pattern, draw_picture


def get_candles(stock):
    """1 year of finished daily candles."""
    df = clean(yf.Ticker(stock).history(period="1y", auto_adjust=False))
    if df.empty:
        return df
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    if df.index[-1].date() == now.date() and now.strftime("%H:%M") < "15:45":
        df = df.iloc[:-1]       # today's candle is not finished
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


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


if __name__ == "__main__":
    stock = input("Enter NSE stock (example: RELIANCE): ").strip().upper()
    stock = stock.replace(".NS", "") + ".NS"
    df = get_candles(stock)
    if len(df) < 64:
        raise SystemExit("Not enough data. Check the stock symbol and your internet.")

    cnn = None
    if os.path.exists("pattern_cnn.keras"):
        from tensorflow.keras.models import load_model
        cnn = load_model("pattern_cnn.keras")
    rows = scan_patterns(df, cnn)

    print("\n----- PATTERNS IN LAST 60 DAYS:", stock, "-----")
    for row in rows:
        if row["pattern"] != "No Pattern":
            print(row["date"].date(), "|", row["pattern"], "| CNN:", row["cnn"], f"({row['sure']}%)")

    latest = rows[-1]
    print("\nLatest finished candle:", latest["date"].date())
    print("FINAL PATTERN :", latest["pattern"])
    print("CNN opinion   :", latest["cnn"], f"({latest['sure']}% sure)")

    chart = df.tail(30)
    fig, axes = mpf.plot(chart, type="candle", style="yahoo", title=stock, returnfig=True,
                         ylim=(chart["Low"].min() * 0.99, chart["High"].max() * 1.06))
    for row in rows[-30:]:
        if row["pattern"] != "No Pattern":
            x = chart.index.get_loc(row["date"])
            axes[0].text(x, chart["High"].iloc[x], row["pattern"], rotation=90,
                         ha="center", va="bottom", fontsize=8, color="blue")
    plt.show()