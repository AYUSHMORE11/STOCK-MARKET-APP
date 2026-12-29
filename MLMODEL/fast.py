"""
Chartline - AI Predict machine learning code (same logic as app.py)
Next-day price prediction
Install: pip install yfinance pandas numpy scikit-learn
"""
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore")


# ================= PRICE PREDICTION =================
def predict_price(stock):
    df = yf.Ticker(stock).history(period="5y", interval="1d", auto_adjust=False)
    if df.empty:
        raise ValueError("No data found. Check the stock symbol.")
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

    print("\n" + pd.DataFrame(results + [baseline]).to_string(index=False))
    price = results_df.loc[best_index, "Predicted Price"]
    print(f"\nBest model (lowest validation MAE): {best_n}")
    print(f"Latest close: {tc:.2f}   Predicted next close: {price:.2f}")

    # send the results to trade_plan.py
    return {"best_model": best_n, "price": round(tc, 2), "forecast": float(price),
            "r2": float(results_df.loc[best_index, "R2 Score"]),
            "model_mae": float(results_df.loc[best_index, "MAE"]),
            "baseline_mae": float(baseline["MAE"])}


if __name__ == "__main__":
    symbol = input("Stock symbol (example: RELIANCE.NS): ").strip().upper()
    predict_price(symbol)