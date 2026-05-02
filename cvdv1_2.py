import numpy as np
import torch
import torch.nn as nn
from model import *

SYMBOL = "BTCUSDT"
WINDOW = 20
HORIZON = 5
# THRESHOLD = 0.0002   # 🔴 LOWER threshold
THRESHOLD = 0.00005
SAMPLES = 1000

# ----------------- > loading dataset < -----------------

data = np.load("dataset_v2.3.npz")
X = data["X"]
y = data["y"]
c = data["c"]

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int64)

# ----------------- > NORMALIZATION < -----------------

mean = X.mean(axis=0)
std = X.std(axis=0) + 1e-6

X = (X - mean) / std

X_t = torch.tensor(X)
y_t = torch.tensor(y)

# ================= MODEL =================

V=3

model = Model_v3()
model.load_state_dict(torch.load(f"model_v{V}/M_49999_steps.pth"))
opt = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# print("Training...")
def train():
    for epoch in range(100000*2):
        out = model(X_t)
        loss = loss_fn(out, y_t)

        opt.zero_grad()
        loss.backward()
        opt.step()

        pred = torch.argmax(out, dim=1)
        acc = (pred == y_t).float().mean().item()

        if epoch%1000==0:
            print(f"Epoch {epoch} | Loss: {loss.item():.4f} | Acc: {acc:.4f}")

    torch.save(model.state_dict(),f"model_v{V}/M_49999_steps.pth")

# train()

# =========================
# TEST PREDICTION
# =========================

def acc():

    out = model(X_t)
    prob = torch.softmax(out, dim=1)

    cr,wr=0,0

    # T=0.0000001
    T=0.5

    for i in range(len(prob)):
        # print(prob[i][1])
        if (prob[i][1]>T and c[i]>0) or (prob[i][1]<=T and c[i]<0):
            cr+=1
        else:
            wr+=1

    c_p=(cr*100)/(cr+wr)
    w_p=(wr*100)/(cr+wr)

    print(f"Total: {wr+cr}, correct: {round(c_p,2)}%, wrong: {round(w_p,2)}%")

acc()