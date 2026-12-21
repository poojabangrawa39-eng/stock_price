import yfinance as yf
import pandas as pd
import pickle
import ta

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Downloading stock data...")

# Download stock data
df = yf.download("AAPL", start="2020-01-01")

# Convert columns to 1D
open_p = df["Open"].squeeze()
high = df["High"].squeeze()
low = df["Low"].squeeze()
close = df["Close"].squeeze()
volume = df["Volume"].squeeze()

# Create clean dataframe
clean_df = pd.DataFrame({
    "Open": open_p,
    "High": high,
    "Low": low,
    "Close": close,
    "Volume": volume
})

# Add technical indicators
clean_df["SMA_10"] = ta.trend.sma_indicator(
    close=clean_df["Close"],
    window=10
)

clean_df["EMA_10"] = ta.trend.ema_indicator(
    close=clean_df["Close"],
    window=10
)

clean_df["RSI"] = ta.momentum.rsi(
    close=clean_df["Close"],
    window=14
)

clean_df["MACD"] = ta.trend.macd(
    close=clean_df["Close"]
)

# Create target
clean_df["Target"] = (
    clean_df["Close"].shift(-1) > clean_df["Close"]
).astype(int)

# Remove missing rows
clean_df.dropna(inplace=True)

# Features
X = clean_df[
    [
        "Open",
        "High",
        "Low",
        "Volume",
        "SMA_10",
        "EMA_10",
        "RSI",
        "MACD"
    ]
]

# Labels
y = clean_df["Target"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

# Model
model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05
)

print("Training model...")

model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("Model Accuracy:", round(acc * 100, 2), "%")

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model saved successfully!")