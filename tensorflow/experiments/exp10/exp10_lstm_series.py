# -*- coding: utf-8 -*-
"""
实验 10  序列建模：用 LSTM 预测时间序列
运行环境：conda activate TF2.1
运行方式：python exp10_lstm_series.py
"""
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
DATA = ROOT / "data"
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)
tf.random.set_seed(42)
np.random.seed(42)


def title(text):
    print("\n" + "=" * 58)
    print(text)
    print("=" * 58)


# ---------------------------------------------------------------
# 1. 生成一条带噪声的正弦波
# ---------------------------------------------------------------
title("1. 生成时间序列")
T = 1500
t = np.arange(T)
series = np.sin(2 * np.pi * t / 100.0) + 0.35 * np.sin(2 * np.pi * t / 37.0)
series = series + np.random.normal(0, 0.08, size=T)
series = series.astype(np.float32)

np.savetxt(DATA / "sine_series.csv",
           np.column_stack([t, series]), delimiter=",",
           header="t,value", comments="", fmt="%.6f")
print("序列长度:", len(series), " 最小值:", round(float(series.min()), 3),
      " 最大值:", round(float(series.max()), 3))
print("已保存:", DATA / "sine_series.csv")

# 按时间顺序切分，不能打乱
n_train, n_val = 1000, 200
train = series[:n_train]
val = series[n_train:n_train + n_val]
test = series[n_train + n_val:]
print("训练 / 验证 / 测试:", len(train), len(val), len(test))

# ---------------------------------------------------------------
# 2. 滑动窗口：用过去 50 个点预测下 1 个点
# ---------------------------------------------------------------
WINDOW = 50


def make_windows(data, window):
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i + window])
        y.append(data[i + window])
    return np.array(X)[..., None], np.array(y)


x_train, y_train = make_windows(train, WINDOW)
x_val, y_val = make_windows(val, WINDOW)
print("x_train:", x_train.shape, " y_train:", y_train.shape)
print("含义: 每条样本是 50 个时间步，预测第 51 个时间步")

# ---------------------------------------------------------------
# 3. 搭建 LSTM 模型
# ---------------------------------------------------------------
title("2. 搭建 LSTM")
model = tf.keras.Sequential([
    tf.keras.layers.LSTM(32, input_shape=(WINDOW, 1)),
    tf.keras.layers.Dense(1),
], name="lstm_forecaster")
model.summary()

model.compile(optimizer=tf.keras.optimizers.Adam(0.005), loss="mse")

# ---------------------------------------------------------------
# 4. 训练
# ---------------------------------------------------------------
title("3. 训练")
EPOCHS = 30
history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                    epochs=EPOCHS, batch_size=32, verbose=0)
for i in [0, 4, 9, 19, 29]:
    print(f"epoch {i:2d}: loss = {history.history['loss'][i]:.5f}  "
          f"val_loss = {history.history['val_loss'][i]:.5f}")

# ---------------------------------------------------------------
# 5. 单步预测评估
# ---------------------------------------------------------------
title("4. 评估")
x_test, y_test = make_windows(test, WINDOW)
pred_test = model.predict(x_test, verbose=0).ravel()
mse_model = float(np.mean((pred_test - y_test) ** 2))
rmse_model = float(np.sqrt(mse_model))

# 朴素基线：直接用最后一个观测值当作预测
naive = x_test[:, -1, 0]
mse_naive = float(np.mean((naive - y_test) ** 2))

print("LSTM  单步预测 MSE :", round(mse_model, 5), " RMSE:", round(rmse_model, 4))
print("朴素基线（滞后一阶）MSE:", round(mse_naive, 5), " RMSE:", round(np.sqrt(mse_naive), 4))

# ---------------------------------------------------------------
# 6. 自回归多步预测
# ---------------------------------------------------------------
title("5. 自回归滚动预测未来 200 步")
seed = test[:WINDOW].astype(np.float32).copy()
future = []
for _ in range(200):
    inp = seed.reshape(1, WINDOW, 1)
    next_val = float(model.predict(inp, verbose=0)[0, 0])
    future.append(next_val)
    seed = np.append(seed[1:], next_val)

truth_future = test[WINDOW:WINDOW + 200]
mse_future = float(np.mean((np.array(future) - truth_future) ** 2))
print("滚动预测 200 步 MSE:", round(mse_future, 4))
print("前 5 步预测:", np.round(future[:5], 3))
print("前 5 步真实:", np.round(truth_future[:5], 3))

# ---------------------------------------------------------------
# 7. 可视化
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.plot(t, series, color="#174e8c", lw=1.0)
ax.axvspan(0, n_train, color="#cfe0f3", alpha=0.5, label="训练集")
ax.axvspan(n_train, n_train + n_val, color="#f6d7c3", alpha=0.6, label="验证集")
ax.axvspan(n_train + n_val, T, color="#d8e8d8", alpha=0.6, label="测试集")
ax.set_title("原始时间序列与数据集划分")
ax.set_xlabel("时间步")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(FIG / "series.png", bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(history.history["loss"], label="训练")
ax.plot(history.history["val_loss"], label="验证")
ax.set_title("训练损失")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE")
ax.set_yscale("log")
ax.legend(fontsize=8)
ax.grid(alpha=0.25, which="both")
fig.tight_layout()
fig.savefig(FIG / "lstm_loss.png", bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.7))
ax = axes[0]
ax.plot(y_test, label="真实值", color="#174e8c", lw=1.2)
ax.plot(pred_test, label="LSTM 单步预测", color="#c15415", lw=1.0, alpha=0.85)
ax.set_title("测试集单步预测")
ax.set_xlabel("样本序号")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(range(200), truth_future, label="真实值", color="#174e8c", lw=1.4)
ax.plot(range(200), future, "--", label="滚动预测", color="#c15415", lw=1.2)
ax.set_title("自回归滚动预测未来 200 步")
ax.set_xlabel("未来时间步")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(FIG / "lstm_forecast.png", bbox_inches="tight")
print("\n已保存图像: series.png / lstm_loss.png / lstm_forecast.png")
print("\n实验 10 运行完毕。")
