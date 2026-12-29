# Chartline dashboard in the terminal.  Run: python dashboard.py
from datetime import datetime
import pandas as pd
import pytz
import yfinance as yf
sectors = {
    "Financials": "AXISBANK BAJAJFINSV BAJFINANCE BSE HDFCBANK HDFCLIFE ICICIBANK JIOFIN KOTAKBANK SBILIFE SBIN SHRIRAMFIN",
    "IT": "HCLTECH INFY TCS TECHM",
    "Oil & Gas": "COALINDIA ONGC RELIANCE",
    "Auto": "BAJAJ-AUTO EICHERMOT M&M MARUTI TMPV",
    "FMCG": "HINDUNILVR ITC NESTLEIND TATACONSUM",
    "Healthcare": "APOLLOHOSP CIPLA DRREDDY MAXHEALTH SUNPHARMA",
    "Metals": "ADANIENT HINDALCO JSWSTEEL TATASTEEL",
    "Durables": "ASIANPAINT TITAN",
    "Consumer Svc": "ETERNAL TRENT",
    "Construction": "LT",
    "Cement": "GRASIM ULTRACEMCO",
    "Cap. Goods": "BEL",
    "Power": "NTPC POWERGRID",
    "Services": "ADANIPORTS INDIGO",
    "Telecom": "BHARTIARTL",
}

def prices(symbol, period="1mo"):
    # normal (not adjusted) daily prices
    try:
        df = yf.Ticker(symbol).history(period=period, auto_adjust=False)
        return df.dropna(subset=["Close"])
    except Exception:
        return []

def change(df):
    # latest day's change in %
    return (df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100


print("Downloading prices...")
nifty = prices("^NSEI", "2y")
if len(nifty) < 2:
    raise SystemExit("No data. Check your internet connection.")
day = nifty.index[-1].date()
today = datetime.now(pytz.timezone("Asia/Kolkata")).date()
session = "Today's session" if day == today else "Previous session"

stocks = {}
for names in sectors.values():
    for name in names.split():
        df = prices(name + ".NS")
        if len(df) >= 2 and df.index[-1].date() == day:
            stocks[name] = change(df)

print(f"\n===== CHARTLINE DASHBOARD · {session} ({day:%d %b %Y}) =====")
print(f"Nifty 50 : {nifty['Close'].iloc[-1]:,.2f} ({change(nifty):+.2f}%)")
print(f"High     : {nifty['High'].iloc[-1]:,.2f}\nLow      : {nifty['Low'].iloc[-1]:,.2f}")

month = nifty[nifty.index > nifty.index[-1] - pd.DateOffset(months=1)]
before = nifty["Close"].iloc[-len(month) - 1]
print(f"1M change: {(nifty['Close'].iloc[-1] / before - 1) * 100:+.2f}%")

up = sum(1 for c in stocks.values() if round(c, 2) > 0)
down = sum(1 for c in stocks.values() if round(c, 2) < 0)
print(f"\nBreadth  : {up} up, {len(stocks) - up - down} unchanged, {down} down")
print(f"No data  : {50 - len(stocks)} stock(s)")

print("\n--- SECTORS ---")
for sector, names in sectors.items():
    values = [stocks[n] for n in names.split() if n in stocks]
    average = f"{sum(values) / len(values):+.1f}%" if values else "N/A"
    print(f"{sector:<28}{average}")

ranked = sorted(stocks.items(), key=lambda item: item[1], reverse=True)
top_up = [x for x in ranked if x[1] > 0][:3]
top_down = [x for x in ranked[::-1] if x[1] < 0][:3]
for title, rows in (("TOP 3 UP", top_up), ("TOP 3 DOWN", top_down)):
    print(f"\n--- {title} ---")
    for name, c in rows:
        print(f"{name:<14}{c:+.2f}%")