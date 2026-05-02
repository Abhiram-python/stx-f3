import requests
import time
import numpy as np
SYMBOL = "BTCUSDT"
WINDOW = 20
HORIZON = 5
# THRESHOLD = 0.0002   # 🔴 LOWER threshold
THRESHOLD = 0.00005
SAMPLES = 26

def get_price():
    url = f"https://api.binance.com/api/v3/ticker/price?symbol={SYMBOL}"
    return float(requests.get(url).json()["price"])

def get_trades():
    url = f"https://api.binance.com/api/v3/trades?symbol={SYMBOL}&limit=200"
    return requests.get(url).json()

print(get_trades()[0]["time"])

cvd = [] 
prices = []

current_cvd = 0

time_stamp=[]

print("Collecting data...")

for i in range(SAMPLES):
    trades = get_trades()
    
    ts=[]

    for t in trades:
        ts.append(t["time"])
        
    time_stamp.append(ts)

    buy_vol = sum(float(t["qty"]) for t in trades if not t["isBuyerMaker"])
    sell_vol = sum(float(t["qty"]) for t in trades if t["isBuyerMaker"])

    delta = buy_vol - sell_vol
    current_cvd += delta

    cvd.append(current_cvd)

    # 🔴 REAL PRICE (NOT from trades list)
    prices.append(get_price())

    print(f"{i+1}/{SAMPLES}")
    time.sleep(1.5)   # 🔴 IMPORTANT: real time gap

cvd = np.array(cvd)
prices = np.array(prices)

# ================= DATASET =================

X = []
y = []

c=[]

for i in range(WINDOW, len(cvd) - HORIZON):

    window = cvd[i-WINDOW:i]

    slope = window[-1] - window[0]
    volatility = np.max(window) - np.min(window)
    level = window[-1]

    feat = [slope, volatility, level]

    p_now = prices[i]
    p_future = prices[i + HORIZON]

    change = (p_future - p_now) / p_now

    # 🔴 RELAXED FILTER
    if change > THRESHOLD:
        label = 1
    elif change < -THRESHOLD:
        label = 0
    else:
        label = None

    if label is not None:
        X.append(feat)
        y.append(label)
        c.append(change)

# np.savez("dataset_v2.3S4.npz", X=X, y=y, c=c)
np.savez("ret.npz", X=X, y=y, c=c,ts=time_stamp)