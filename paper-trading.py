import ccxt
import pandas as pd
import numpy as np
import time
import threading
from datetime import datetime
from flask import Flask, jsonify
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ================= CONFIG =================
SYMBOL = 'BTC/USDT'
TF1 = '5m'
TF2 = '15m'
SEQ_LEN = 20

paper_position = None

stats = {"wins":0,"losses":0,"total":0,"profit":0}
trade_history = []
signals = []

weights = {"lstm":1.0,"trend":1.0}

app = Flask(__name__)

# ================= EXCHANGE =================
exchange = ccxt.kucoin({'enableRateLimit': True})
exchange.load_markets()

# ================= DATA =================
def fetch_df(tf):
    ohlcv = exchange.fetch_ohlcv(SYMBOL, tf, limit=100)
    df = pd.DataFrame(ohlcv, columns=['t','o','h','l','c','v'])

    df['ema50'] = df['c'].ewm(span=50).mean()
    df['ema200'] = df['c'].ewm(span=200).mean()

    delta = df['c'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100/(1+rs))

    return df.dropna()

# ================= PREP =================
def prepare(df):
    features = df[['c','ema50','ema200','rsi']]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)

    X = []
    for i in range(SEQ_LEN, len(scaled)):
        X.append(scaled[i-SEQ_LEN:i])

    return np.array(X), scaler

# ================= MODEL =================
def build_model(shape):
    m = Sequential()
    m.add(LSTM(32, return_sequences=True, input_shape=shape))
    m.add(LSTM(32))
    m.add(Dense(1, activation='sigmoid'))
    m.compile(optimizer='adam', loss='binary_crossentropy')
    return m

print("📊 Training models...")

df1 = fetch_df(TF1)
df2 = fetch_df(TF2)

X1, scaler1 = prepare(df1)
X2, scaler2 = prepare(df2)

y1 = [(1 if df1['c'].iloc[i] > df1['c'].iloc[i-1] else 0) for i in range(SEQ_LEN, len(df1))]
y2 = [(1 if df2['c'].iloc[i] > df2['c'].iloc[i-1] else 0) for i in range(SEQ_LEN, len(df2))]

model1 = build_model((SEQ_LEN, X1.shape[2]))
model2 = build_model((SEQ_LEN, X2.shape[2]))

model1.fit(X1, np.array(y1), epochs=2, batch_size=16, verbose=0)
model2.fit(X2, np.array(y2), epochs=2, batch_size=16, verbose=0)

# ================= LOGIC =================
def predict(df, model, scaler):
    features = df[['c','ema50','ema200','rsi']]
    scaled = scaler.transform(features)
    seq = np.expand_dims(scaled[-SEQ_LEN:], axis=0)
    return model.predict(seq, verbose=0)[0][0]

def trend(df):
    return 1 if df['ema50'].iloc[-1] > df['ema200'].iloc[-1] else -1

def decision(p1,p2,t):
    score = (p1+p2)/2 * weights["lstm"] + t*0.1*weights["trend"]
    if score > 0.55:
        return "BUY", score
    elif score < 0.45:
        return "SELL", score
    return "HOLD", score

def update_weights(win):
    if win:
        weights["lstm"] += 0.05
    else:
        weights["lstm"] -= 0.05
    weights["lstm"] = max(0.1, min(weights["lstm"],2))

# ================= TRADING =================
def open_trade(side, price):
    global paper_position
    paper_position = {"side":side,"entry":price}
    signals.append({"type":side,"price":price,"time":str(datetime.now())})
    print(f"🧪 OPEN {side} @ {price}")

def close_trade(price):
    global paper_position, stats, trade_history

    side = paper_position["side"]
    entry = paper_position["entry"]

    pnl = price-entry if side=="BUY" else entry-price
    result = "WIN" if pnl>0 else "LOSS"

    stats["total"] += 1
    stats["profit"] += pnl

    if pnl>0:
        stats["wins"] += 1
        update_weights(True)
    else:
        stats["losses"] += 1
        update_weights(False)

    trade_history.append({
        "side":side,"entry":entry,"exit":price,
        "pnl":round(pnl,4),"result":result,
        "time":str(datetime.now())
    })

    print(f"💰 CLOSE {result} | PnL:{pnl:.2f}")
    paper_position = None

def accuracy():
    return (stats["wins"]/stats["total"]*100) if stats["total"]>0 else 0

# ================= BOT LOOP =================
def bot_loop():
    global paper_position

    while True:
        try:
            df1 = fetch_df(TF1)
            df2 = fetch_df(TF2)

            price = df1['c'].iloc[-1]

            p1 = predict(df1, model1, scaler1)
            p2 = predict(df2, model2, scaler2)
            t = trend(df1)

            sig, conf = decision(p1,p2,t)

            print(f"{datetime.now()} | P:{price:.2f} | {sig} | Acc:{accuracy():.2f}%")

            if paper_position is None and sig in ["BUY","SELL"]:
                open_trade(sig, price)

            elif paper_position:
                entry = paper_position["entry"]
                side = paper_position["side"]

                if side=="BUY":
                    if price<=entry*0.99 or price>=entry*1.02:
                        close_trade(price)
                else:
                    if price>=entry*1.01 or price<=entry*0.98:
                        close_trade(price)

            time.sleep(30)

        except Exception as e:
            print("ERROR:", e)
            time.sleep(10)

# ================= API =================
@app.route('/data')
def data():
    df = fetch_df(TF1)
    return jsonify({
        "price": df['c'].tolist(),
        "time": df['t'].astype(str).tolist(),
        "signals": signals[-20:]
    })

@app.route('/stats')
def stats_api():
    return jsonify({
        "total":stats["total"],
        "wins":stats["wins"],
        "losses":stats["losses"],
        "accuracy":accuracy(),
        "profit":stats["profit"]
    })

@app.route('/trades')
def trades():
    return jsonify(trade_history[-50:])

@app.route('/')
def ui():
    return """
    <html><script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <body style="background:black;color:white">
    <h2>AI Trading Dashboard</h2>
    <canvas id="c"></canvas>
    <div id="stats"></div>
    <table id="t"></table>
    <script>
    let ctx=document.getElementById('c').getContext('2d');
    let chart=new Chart(ctx,{type:'line',data:{labels:[],datasets:[{data:[]}]}});

    async function update(){
        let d=await (await fetch('/data')).json();
        chart.data.labels=d.time;
        chart.data.datasets[0].data=d.price;
        chart.update();

        let s=await (await fetch('/stats')).json();
        document.getElementById('stats').innerHTML=
        `Trades:${s.total} Wins:${s.wins} Acc:${s.accuracy.toFixed(2)}% Profit:${s.profit.toFixed(2)}`;

        let t=await (await fetch('/trades')).json();
        let html="<tr><th>Side</th><th>Entry</th><th>Exit</th><th>PnL</th></tr>";
        t.forEach(x=>{
            html+=`<tr><td>${x.side}</td><td>${x.entry}</td><td>${x.exit}</td><td>${x.pnl}</td></tr>`;
        });
        document.getElementById('t').innerHTML=html;
    }
    setInterval(update,3000);
    </script></body></html>
    """

# ================= START =================
threading.Thread(target=bot_loop).start()
app.run(host="0.0.0.0", port=3000)