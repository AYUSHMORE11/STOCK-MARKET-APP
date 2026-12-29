# STEP 1: python dataset.py   (makes dataset.npz)
import random
import numpy as np
import yfinance as yf
from patterns import names, clean, find_pattern, draw_picture

MAX_PER_PATTERN = 4000      # limit for learning pictures only

symbols = """ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BSE BAJAJ-AUTO BAJFINANCE BAJAJFINSV
BEL BHARTIARTL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK
HDFCLIFE HINDALCO HINDUNILVR ICICIBANK ITC INFY INDIGO JSWSTEEL JIOFIN KOTAKBANK LT M&M
MARUTI MAXHEALTH NTPC NESTLEIND ONGC POWERGRID RELIANCE SBILIFE SHRIRAMFIN SBIN
SUNPHARMA TCS TATACONSUM TMPV TATASTEEL TECHM TITAN TRENT ULTRACEMCO""".split()

groups = {"train": [], "val": [], "test": []}
for symbol in symbols:
    try:
        df = clean(yf.Ticker(symbol + ".NS").history(period="max", auto_adjust=False))
    except Exception as error:
        print("Skipped", symbol, error)
        continue
    if len(df) < 100:
        print("Skipped", symbol)
        continue
    print("Downloaded", symbol, len(df), "days")

    prices = df.values
    a, b = int(len(prices) * 0.7), int(len(prices) * 0.8)
    # oldest 70% = learning, next 10% = checking, newest 20% = exam (no overlap)
    for part, block in [("train", prices[:a]), ("val", prices[a:b]), ("test", prices[b:])]:
        groups[part] += [block[i:i + 5] for i in range(len(block) - 4)]

if not groups["train"]:
    raise SystemExit("No data downloaded. Check your internet.")

random.seed(42)
random.shuffle(groups["train"])
saved = {}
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

    print("\n" + part, "pictures:", len(X))
    for k in range(8):
        print("   ", names[k], count[k])
    saved["X_" + part] = np.array(X)
    saved["y_" + part] = np.array(y)

np.savez_compressed("dataset.npz", **saved)
print("\nSaved dataset.npz")