# -*- coding: utf-8 -*-
"""
实验 07  过拟合与正则化
运行环境：conda activate TF2.1
运行方式：python exp07_regularization.py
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

CLASS_NAMES = ["T恤", "裤子", "套头衫", "连衣裙", "外套",
               "凉鞋", "衬衫", "运动鞋", "包", "短靴"]


def title(text):
    print("\n" + "=" * 58)
    print(text)
    print("=" * 58)


# ---------------------------------------------------------------
# 1. 数据：只取一小部分，故意让模型“记样本”
# ---------------------------------------------------------------
title("1. 准备小样本数据")
src = np.load(ROOT.parent / "exp06" / "data" / "fashion_subset.npz")
X, Y = src["x_train"], src["y_train"]
Xt, Yt = src["x_test"], src["y_test"]

# 每个类别取 100 张，构造一个“不够用”的训练集
idx = []
for c in range(10):
    idx.extend(np.where(Y == c)[0][:100])
idx = np.array(idx)
np.random.shuffle(idx)
x_train, y_train = X[idx].astype("float32") / 255.0, Y[idx]
x_val, y_val = Xt.astype("float32") / 255.0, Yt
print("训练集:", x_train.shape, " 验证集:", x_val.shape)

# ---------------------------------------------------------------
# 2. 四种配置
# ---------------------------------------------------------------
title("2. 四种配置")
EPOCHS = 50


def build_model(dropout=0.0, l2=0.0, tag="model"):
    reg = tf.keras.regularizers.l2(l2) if l2 > 0 else None
    layers = [tf.keras.layers.Flatten(input_shape=(28, 28))]
    layers += [tf.keras.layers.Dense(512, activation="relu", kernel_regularizer=reg)]
    if dropout > 0:
        layers.append(tf.keras.layers.Dropout(dropout))
    layers += [tf.keras.layers.Dense(512, activation="relu", kernel_regularizer=reg)]
    if dropout > 0:
        layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(tf.keras.layers.Dense(10, activation="softmax"))
    m = tf.keras.Sequential(layers, name=tag)
    m.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


configs = {
    "无正则化": dict(dropout=0.0, l2=0.0, tag="base"),
    "Dropout 0.4": dict(dropout=0.4, l2=0.0, tag="dropout"),
    "L2 正则 1e-3": dict(dropout=0.0, l2=1e-3, tag="l2"),
}

histories = {}
models = {}
for name, kw in configs.items():
    print("\n--- 训练:", name, "---")
    m = build_model(**kw)
    h = m.fit(x_train, y_train, validation_data=(x_val, y_val),
              epochs=EPOCHS, batch_size=64, verbose=0)
    histories[name] = h.history
    models[name] = m
    print(f"    最终: 训练 acc = {h.history['accuracy'][-1]:.4f}  "
          f"验证 acc = {h.history['val_accuracy'][-1]:.4f}  "
          f"验证 loss = {h.history['val_loss'][-1]:.4f}")

# 早停：单独训练一次“无正则化”的模型
print("\n--- 训练: 无正则化 + 早停 ---")
early = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=0)
m_es = build_model(tag="early_stopping")
h_es = m_es.fit(x_train, y_train, validation_data=(x_val, y_val),
                epochs=EPOCHS, batch_size=64, verbose=0, callbacks=[early])
histories["早停"] = h_es.history
models["早停"] = m_es
best_epoch = int(np.argmin(h_es.history["val_loss"]))
print(f"    在第 {best_epoch + 1} 个 epoch 取得最佳 val_loss = "
      f"{min(h_es.history['val_loss']):.4f}，训练在第 {len(h_es.history['loss'])} 个 epoch 停止")

# ---------------------------------------------------------------
# 3. 汇总
# ---------------------------------------------------------------
title("3. 结果对比")
print(f"{'配置':<14}{'训练acc':>9}{'验证acc':>9}{'差距':>8}{'最佳val_acc':>12}")
summary = []
for name in ["无正则化", "Dropout 0.4", "L2 正则 1e-3", "早停"]:
    h = histories[name]
    best_i = int(np.argmax(h["val_accuracy"]))
    tr = h["accuracy"][best_i]
    va = h["val_accuracy"][best_i]
    gap = tr - va
    summary.append((name, tr, va, gap))
    print(f"{name:<14}{tr:>9.4f}{va:>9.4f}{gap:>8.4f}{va:>12.4f}")

# ---------------------------------------------------------------
# 4. 可视化
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

ax = axes[0]
h = histories["无正则化"]
ax.plot(h["accuracy"], "--", color="#c15415", label="训练 acc")
ax.plot(h["val_accuracy"], "-", color="#c15415", label="验证 acc")
ax.set_title("无正则化：典型的过拟合")
ax.set_xlabel("epoch")
ax.set_ylabel("accuracy")
ax.set_ylim(0.5, 1.02)
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
colors = {"无正则化": "#c15415", "Dropout 0.4": "#174e8c",
          "L2 正则 1e-3": "#006e7f", "早停": "#6a4c93"}
for name, c in colors.items():
    ax.plot(histories[name]["val_accuracy"], color=c, label=name,
            lw=1.6, alpha=0.9)
ax.axvline(best_epoch, ls=":", color="#6a4c93", lw=1)
ax.text(best_epoch + 0.5, 0.72, "早停点", fontsize=8, color="#6a4c93")
ax.set_title("验证集准确率对比")
ax.set_xlabel("epoch")
ax.set_ylim(0.5, 1.0)
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
names = [s[0] for s in summary]
gaps = [s[3] for s in summary]
bars = ax.bar(names, gaps, color=[colors[n] for n in names], alpha=0.85)
for b, g in zip(bars, gaps):
    ax.text(b.get_x() + b.get_width() / 2, g + 0.004, f"{g:.3f}",
            ha="center", fontsize=8)
ax.set_title("训练集与验证集的准确率差距")
ax.set_ylabel("gap")
ax.tick_params(axis="x", labelsize=8, rotation=12)
ax.grid(alpha=0.25, axis="y")

fig.tight_layout()
fig.savefig(FIG / "regularization.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "regularization.png")
print("\n实验 07 运行完毕。")
