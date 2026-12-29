from typing import TypedDict
import yfinance as yf
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START
from fast import predict_price          # your ML code

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")

class State(TypedDict):
    stock: str
    facts: dict
    risk: str
    plan: str

# 1. ML result: fast.py returns best_model, price, forecast, r2, model_mae, baseline_mae
def ml_node(state: State):
    return {"facts": predict_price(state["stock"])}

# 2. Market data: trend (SMA), momentum (RSI) and volatility (ATR)
def market_node(state: State):
    df = yf.Ticker(state["stock"]).history(period="1y", auto_adjust=False).dropna(subset=["Close"])
    close = df["Close"]
    sma = close.tail(20).mean()                      # average price of last 20 days
    change = close.diff().tail(14)                   # daily changes of last 14 days
    gain = change[change > 0].sum()
    loss = -change[change < 0].sum()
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
def decision_node(state: State):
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
def risk_agent(state: State):
    prompt = f"In 2 simple sentences, say how reliable this model is (lower MAE is better): {state['facts']}"
    return {"risk": llm.invoke(prompt).content}

# AGENT 2: explains the plan
def planner_agent(state: State):
    prompt = ("Explain this trade plan to a beginner in under 100 words. Do not change the decision or "
              f"invent numbers. Say it is not financial advice. {state['facts']} Risk: {state['risk']}")
    return {"plan": llm.invoke(prompt).content}

graph = StateGraph(State)
graph.add_sequence([ml_node, market_node, decision_node, risk_agent, planner_agent])
graph.add_edge(START, "ml_node")
app = graph.compile()

stock = input("Stock symbol (example: RELIANCE.NS): ").strip().upper()
if not stock.endswith((".NS", ".BO")):
    stock += ".NS"
result = app.invoke({"stock": stock})
print("\n========== TRADE PLAN ==========")
for name, value in result["facts"].items():
    print(f"{name:13}: {value}")
print("\nRISK AGENT:", result["risk"])
print("\nPLANNER AGENT:", result["plan"])