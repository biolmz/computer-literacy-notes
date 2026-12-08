# -*- coding: utf-8 -*-
"""
实验 05  用 Keras 做二分类：两条月亮
运行环境：conda activate TF2.1
运行方式：python exp05_two_moons.py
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
# 1. 生成两条交错的月亮
# ---------------------------------------------------------------
def make_moons(n_samples=600, noise=0.18):
    n_out = n_samples // 2
    n_in = n_samples - n_out
    theta = np.random.uniform(0, np.pi, n_out)
    outer = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    theta = np.random.uniform(0, np.pi, n_in)
    inner = np.stack([1 - np.cos(theta), 0.5 - np.sin(theta)], axis=1)
    X = np.vstack([outer, inner])
    y = np.hstack([np.zeros(n_out), np.ones(n_in)]).astype(np.float32)
    X = X + np.random.normal(0, noise, X.shape)
    idx = np.random.permutation(len(X))
    return X[idx].astype(np.float32), y[idx].reshape(-1, 1)


X_shuffled, y = make_moons(600, 0.18)

# 标准化：只用训练集的均值与方差
split = 480
x_train, x_test = X_shuffled[:split], X_shuffled[split:]
y_train, y_test = y[:split], y[split:]
mu, sigma = x_train.mean(axis=0), x_train.std(axis=0)
x_train = (x_train - mu) / sigma
x_test = (x_test - mu) / sigma

np.savetxt(DATA / "two_moons.csv",
           np.hstack([X_shuffled, y.reshape(-1, 1)]),
           delimiter=",", header="x1,x2,label", comments="", fmt="%.6f")
print("训练集:", x_train.shape, " 测试集:", x_test.shape)
print("第 0 类样本数:", int((y_train == 0).sum()), " 第 1 类样本数:", int((y_train == 1).sum()))
print("已保存:", DATA / "two_moons.csv")

# ---------------------------------------------------------------
# 2. 搭建网络
# ---------------------------------------------------------------
title("2. 搭建全连接网络")
model = tf.keras.Sequential([
    tf.keras.layers.Dense(16, activation="relu", input_shape=(2,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
], name="two_moons_mlp")
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------------------------------------
# 3. 训练
# ---------------------------------------------------------------
title("3. 训练")
history = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    epochs=200, batch_size=32, verbose=0)

for epoch in [0, 9, 49, 99, 149, 199]:
    print(f"epoch {epoch:3d}  loss = {history.history['loss'][epoch]:.4f}  "
          f"acc = {history.history['accuracy'][epoch]:.4f}  "
          f"val_loss = {history.history['val_loss'][epoch]:.4f}  "
          f"val_acc = {history.history['val_accuracy'][epoch]:.4f}")

# ---------------------------------------------------------------
# 4. 评估
# ---------------------------------------------------------------
title("4. 评估")
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print("测试集 loss =", round(test_loss, 4), " accuracy =", round(test_acc, 4))

prob = model.predict(x_test).ravel()
pred = (prob > 0.5).astype(int)
tp = int(((pred == 1) & (y_test.ravel() == 1)).sum())
tn = int(((pred == 0) & (y_test.ravel() == 0)).sum())
fp = int(((pred == 1) & (y_test.ravel() == 0)).sum())
fn = int(((pred == 0) & (y_test.ravel() == 1)).sum())
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
print(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}")
print("精确率 precision =", round(precision, 4))
print("召回率 recall    =", round(recall, 4))
print("混淆矩阵:\n", np.array([[tn, fp], [fn, tp]]))

# ---------------------------------------------------------------
# 5. 可视化
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.9))

ax = axes[0]
ax.scatter(x_train[y_train.ravel() == 0, 0], x_train[y_train.ravel() == 0, 1],
           s=16, alpha=0.7, label="类别 0")
ax.scatter(x_train[y_train.ravel() == 1, 0], x_train[y_train.ravel() == 1, 1],
           s=16, alpha=0.7, label="类别 1")
ax.set_title("训练数据（已标准化）")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(history.history["loss"], label="训练 loss")
ax.plot(history.history["val_loss"], label="验证 loss")
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("损失曲线")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
xx, yy = np.meshgrid(np.linspace(-2.2, 2.2, 260), np.linspace(-2.2, 2.2, 260))
grid = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
zz = model.predict(grid, verbose=0).reshape(xx.shape)
cs = ax.contourf(xx, yy, zz, levels=20, cmap="RdBu_r", alpha=0.75)
ax.contour(xx, yy, zz, levels=[0.5], colors="black", linewidths=1.2)
ax.scatter(x_test[y_test.ravel() == 0, 0], x_test[y_test.ravel() == 0, 1],
           s=14, edgecolors="k", linewidths=0.3, facecolors="white", label="测试集 类别 0")
ax.scatter(x_test[y_test.ravel() == 1, 0], x_test[y_test.ravel() == 1, 1],
           s=14, edgecolors="k", linewidths=0.3, facecolors="black", label="测试集 类别 1")
ax.set_title("模型学到的决策边界")
ax.legend(fontsize=7, loc="upper right")
plt.colorbar(cs, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout()
fig.savefig(FIG / "two_moons.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "two_moons.png")
print("\n实验 05 运行完毕。")
