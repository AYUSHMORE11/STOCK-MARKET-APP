
from dotenv import load_dotenv
load_dotenv()

import yfinance as yf
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)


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
    "BPCL.NS": ["BPCL"],
    "BRITANNIA.NS": ["BRITANNIA"],
    "CIPLA.NS": ["CIPLA"],
    "COALINDIA.NS": ["COALINDIA"],
    "DIVISLAB.NS": ["DIVISLAB"],
    "DRREDDY.NS": ["DRREDDY"],
    "EICHERMOT.NS": ["EICHERMOT"],
    "GRASIM.NS": ["GRASIM"],
    "HCLTECH.NS": ["HCLTECH"],
    "HDFCBANK.NS": ["HDFCBANK", "HDFC BANK"],
    "HDFCLIFE.NS": ["HDFCLIFE", "HDFC LIFE"],
    "HEROMOTOCO.NS": ["HEROMOTOCO"],
    "HINDALCO.NS": ["HINDALCO"],
    "HINDUNILVR.NS": ["HINDUNILVR", "HUL"],
    "ICICIBANK.NS": ["ICICIBANK", "ICICI BANK"],
    "INDUSINDBK.NS": ["INDUSINDBK"],
    "INFY.NS": ["INFY", "INFOSYS"],
    "ITC.NS": ["ITC"],
    "JSWSTEEL.NS": ["JSWSTEEL"],
    "KOTAKBANK.NS": ["KOTAKBANK", "KOTAK"],
    "LT.NS": ["LT", "L&T"],
    "LTIM.NS": ["LTIM"],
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
    "TATAMOTORS.NS": ["TATAMOTORS", "TATA MOTORS"],
    "TATACONSUM.NS": ["TATACONSUM"],
    "TATASTEEL.NS": ["TATASTEEL", "TATA STEEL"],
    "TCS.NS": ["TCS"],
    "TECHM.NS": ["TECHM", "TECH MAHINDRA"],
    "TITAN.NS": ["TITAN"],
    "ULTRACEMCO.NS": ["ULTRACEMCO", "ULTRATECH"],
    "UPL.NS": ["UPL"],
    "WIPRO.NS": ["WIPRO"],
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

def rsi(close, period=14):

    change = close.diff()

    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

    rs = avg_gain / avg_loss

    return 100 - (100 / (1 + rs))


# ---------- STEP 4: GET STOCK DATA ----------

def get_stock_data(ticker):

    prices = yf.Ticker(ticker).history(period="1y")["Close"]

    if len(prices) < 50:
        return f"{ticker}: data unavailable."

    latest = prices.iloc[-1]
    high = prices.max()
    low = prices.min()

    sma20 = prices.tail(20).mean()
    sma50 = prices.tail(50).mean()

    vs_sma20 = (latest / sma20 - 1) * 100
    vs_sma50 = (latest / sma50 - 1) * 100

    latest_rsi = rsi(prices).iloc[-1]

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

history = []
last_stocks = []

print("\n NIFTY 50 STOCK CHATBOT")
print(" Type EXIT to quit.\n")


while True:

    question = input("You: ").strip()

    if not question:
        continue

    if question.lower() == "exit":
        break

    stocks = find_stocks(question) or last_stocks
    last_stocks = stocks

    try:

        # Get stock data
        if stocks:
            data = get_stock_data(stocks[0])
        else:
            data = "No stock data supplied."

        # Prepare AI messages
        message = SystemMessage(content=SYSTEM_PROMPT)

        question_message = HumanMessage(content = f"""
STOCK DATA:
{data}

QUESTION:
{question}
"""
        )

        messages = [message] + history[-6:] + [question_message]

        # Get AI response
        reply = model.invoke(messages).content

        print("\nAI:", reply, "\n")

        # Save chat history
        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=reply))

    except Exception as e:
        print("Error:", e)
