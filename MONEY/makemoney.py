import yfinance as yf
import pandas as pd


# RSI FUNCTION
def rsi(close, period=14):

    change = close.diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    result = 100 - (100 / (1 + rs))

    return result


# NIFTY 50 STOCKS
stocks = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS",
    "ASIANPAINT.NS", "AXISBANK.NS", "BSE.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS",
    "BEL.NS", "BHARTIARTL.NS", "CIPLA.NS",
    "COALINDIA.NS", "DRREDDY.NS", "EICHERMOT.NS",
    "ETERNAL.NS", "GRASIM.NS", "HCLTECH.NS",
    "HDFCBANK.NS", "HDFCLIFE.NS", "HINDALCO.NS",
    "HINDUNILVR.NS", "ICICIBANK.NS", "ITC.NS",
    "INFY.NS", "INDIGO.NS", "JSWSTEEL.NS",
    "JIOFIN.NS", "KOTAKBANK.NS", "LT.NS",
    "M&M.NS", "MARUTI.NS", "MAXHEALTH.NS",
    "NTPC.NS", "NESTLEIND.NS", "ONGC.NS",
    "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS",
    "SHRIRAMFIN.NS", "SBIN.NS", "SUNPHARMA.NS",
    "TCS.NS", "TATACONSUM.NS", "TMPV.NS",
    "TATASTEEL.NS", "TECHM.NS", "TITAN.NS",
    "TRENT.NS", "ULTRACEMCO.NS"
]


results = []


print("\nScanning NIFTY 50 Stocks...")
print("Please wait...\n")


# SCANNING
for stock in stocks:

    try:

        df = yf.download(
            stock,
            period="2y",
            interval="1wk",
            auto_adjust=False,
            progress=False
        )

        if df.empty:
            print(f"No data: {stock}")
            continue

        close = df["Close"].squeeze()
        volume = df["Volume"].squeeze()

        # REMOVE MISSING DATA
        data = pd.DataFrame({
            "Close": close,
            "Volume": volume
        }).dropna()

        if len(data) < 21:
            continue

        close = data["Close"]
        volume = data["Volume"]

        # LATEST VALUES
        price = float(close.iloc[-1])

        rsi_value = float(rsi(close).iloc[-1])

        sma20 = float(
            close.rolling(20).mean().iloc[-1]
        )

        # VOLUME CONDITION
        latest_volume = float(volume.iloc[-1])

        avg_volume = float(
            volume.shift(1).rolling(20).mean().iloc[-1]
        )

        # CHECK CONDITIONS
        if pd.isna(rsi_value) or pd.isna(sma20):
            continue

        if pd.isna(avg_volume) or avg_volume <= 0:
            continue

        if (
            rsi_value >= 60
            and price >= sma20
            and latest_volume > 1.5 * avg_volume
        ):

            results.append({

                "Stock": stock.replace(".NS", ""),
                "Price": round(price, 2),
                "RSI": round(rsi_value, 2),
                "SMA20": round(sma20, 2),
                "Volume": int(latest_volume),
                "Avg Volume": int(avg_volume)

            })

        print(f"Scanned: {stock}")

    except Exception as e:

        print(f"Error in {stock}: {e}")

        continue


# DISPLAY RESULTS
print("\n" + "=" * 85)

print("NIFTY 50 MOMENTUM + VOLUME BREAKOUT SCANNER")

print("=" * 85)

if len(results) == 0:

    print("No stocks found matching all conditions.")

    exit()


for i, stock in enumerate(results, start=1):

    print(
        f"\n{i}. {stock['Stock']} | "
        f"Price: {stock['Price']} | "
        f"RSI: {stock['RSI']} | "
        f"SMA20: {stock['SMA20']} | "
        f"Volume: {stock['Volume']:,} | "
        f"Avg Volume: {stock['Avg Volume']:,}"
    )


# SELECT STOCK
try:

    choice = int(input("\nSelect Stock Number: "))

    if choice < 1 or choice > len(results):

        print("Invalid stock selection.")

        exit()

except ValueError:

    print("Please enter a valid number.")

    exit()


selected = results[choice - 1]


# INVESTMENT AMOUNT
try:

    amount = float(input("Enter Investment Amount: ₹"))

    if amount <= 0:
        print("Enter a valid investment amount.")
        exit()

except ValueError:

    print("Invalid investment amount.")

    exit()


# CALCULATIONS
entry_price = selected["Price"]

shares = int(amount // entry_price)

if shares == 0:

    print("Investment amount is insufficient to buy one share.")

    exit()


stop_loss = round(entry_price * 0.95, 2)

target = round(entry_price * 1.15, 2)

max_loss = round(
    (entry_price - stop_loss) * shares, 2
)

max_profit = round(
    (target - entry_price) * shares, 2
)

rr_ratio = round(
    max_profit / max_loss, 2
) if max_loss > 0 else 0


# INVESTMENT PANEL
print("\n" + "=" * 50)

print("INVESTMENT PANEL")

print("=" * 50)

print(f"Selected Stock : {selected['Stock']}")

print(f"Amount         : ₹{amount:,.2f}")

print(f"Entry Price    : ₹{entry_price}")

print(f"Shares         : {shares}")

print(f"Stop Loss      : ₹{stop_loss}")

print(f"Target         : ₹{target}")

print(f"Max Loss       : ₹{max_loss}")

print(f"Max Profit     : ₹{max_profit}")

print(f"R:R Ratio      : {rr_ratio}:1")

print("=" * 50)