import numpy as np

data=np.load("ret.npz")

print(len(data["c"]))
print(len(data["y"]))
print(len(data["X"]))
print(len(data["ts"]),"\n"*3)

print(data["X"],"\n"*3)
print(data["ts"])