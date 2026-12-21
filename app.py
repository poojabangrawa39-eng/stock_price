from flask import Flask, render_template, request
import pickle
import yfinance as yf
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        symbol = request.form["symbol"]

        print("Selected stock:", symbol)

        df = yf.download(symbol, period="3mo")

        # Stock data
        open_p = df["Open"].squeeze()
        high = df["High"].squeeze()
        low = df["Low"].squeeze()
        close = df["Close"].squeeze()
        volume = df["Volume"].squeeze()

        # Indicators
        sma_10 = close.rolling(10).mean()

        ema_10 = close.ewm(
            span=10,
            adjust=False
        ).mean()

        delta = close.diff()

        gain = delta.where(
            delta > 0,
            0
        ).rolling(14).mean()

        loss = (
            -delta.where(delta < 0, 0)
        ).rolling(14).mean()

        rs = gain / loss

        rsi = 100 - (100 / (1 + rs))

        ema12 = close.ewm(
            span=12,
            adjust=False
        ).mean()

        ema26 = close.ewm(
            span=26,
            adjust=False
        ).mean()

        macd = ema12 - ema26

        # Model input
        data = np.array([[
            float(open_p.iloc[-1]),
            float(high.iloc[-1]),
            float(low.iloc[-1]),
            float(volume.iloc[-1]),
            float(sma_10.iloc[-1]),
            float(ema_10.iloc[-1]),
            float(rsi.iloc[-1]),
            float(macd.iloc[-1])
        ]])

        print("Input Data:", data)
        print("Shape:", data.shape)

        # Prediction
        pred = model.predict(data)[0]

        prob = (
            model.predict_proba(data)[0].max()
            * 100
        )

        result = (
            "UP 📈 (BUY)"
            if pred == 1
            else "DOWN 📉 (SELL)"
        )

        # Render page
        return render_template(
            "index.html",

            result=result,
            confidence=round(prob, 2),
            stock=symbol,

            current_price=round(
                float(close.iloc[-1]), 2
            ),

            open_price=round(
                float(open_p.iloc[-1]), 2
            ),

            high_price=round(
                float(high.iloc[-1]), 2
            ),

            low_price=round(
                float(low.iloc[-1]), 2
            ),

            volume=int(volume.iloc[-1]),

            sma=round(
                float(sma_10.iloc[-1]), 2
            ),

            ema=round(
                float(ema_10.iloc[-1]), 2
            ),

            rsi=round(
                float(rsi.iloc[-1]), 2
            ),

            macd=round(
                float(macd.iloc[-1]), 2
            ),

            # Graph data
            dates=list(
                df.index[-30:].strftime("%Y-%m-%d")
            ),

            close_values=list(
                close[-30:].round(2)
            ),

            sma_values=list(
                sma_10[-30:].round(2)
            ),

            ema_values=list(
                ema_10[-30:].round(2)
            ),

            rsi_values=list(
                rsi[-30:].round(2)
            ),

            macd_values=list(
                macd[-30:].round(2)
            )
        )

    except Exception as e:
        return f"ERROR: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)