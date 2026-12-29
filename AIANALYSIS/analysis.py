import yfinance as yf
import mplfinance as mpf
import pandas as pd

stock = input("Enter NSE stock (example: RELIANCE.NS): ").upper()

t = yf.Ticker(stock)
info = t.info

print("\n----- STOCK OVERVIEW -----")
print("Name:", info.get("longName"))
print("Market Cap:", info.get("marketCap"))
print("P/E:", info.get("trailingPE"))
print("Dividend Yield:", info.get("dividendYield"))
print("Beta:", info.get("beta"))
print("52W High:", info.get("fiftyTwoWeekHigh"))
print("52W Low:", info.get("fiftyTwoWeekLow"))

print("\n----- TODAY SNAPSHOT -----")

d = yf.download(stock, period="1d", interval="1m")

# fix multi-level columns
if isinstance(d.columns, pd.MultiIndex):
    d.columns = d.columns.get_level_values(0)

print("Open:", float(d["Open"].iloc[0]))
print("Current:", float(d["Close"].iloc[-1]))
print("High:", float(d["High"].max()))
print("Low:", float(d["Low"].min()))
print("Volume:", int(d["Volume"].sum()))

charts = [
("1d","1m","1 Day"),
("5d","5m","1 Week"),
("1mo","30m","1 Month"),
("6mo","1d","6 Months"),
("1y","1d","1 Year")
]

for p,i,n in charts:

    data = yf.download(stock, period=p, interval=i)

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    for col in ["Open","High","Low","Close","Volume"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna()

    mpf.plot(
        data,
        type="candle",
        style="yahoo",
        volume=False,
        title=f"{stock} - {n}"
    )