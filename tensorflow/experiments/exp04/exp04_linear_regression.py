# -*- coding: utf-8 -*-
"""
实验 04  手写线性回归：第一个完整的训练循环
运行环境：conda activate TF2.1
运行方式：python exp04_linear_regression.py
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
# 1. 造一份数据
# ---------------------------------------------------------------
title("1. 生成数据")
N = 200
W_TRUE, B_TRUE = 2.5, -1.3
x = np.random.uniform(-1.0, 1.0, size=(N, 1)).astype(np.float32)
noise = np.random.normal(0.0, 0.35, size=(N, 1)).astype(np.float32)
y = W_TRUE * x + B_TRUE + noise

# 保存为 CSV，方便用 Excel 或 pandas 打开检查
csv_path = DATA / "linear_data.csv"
np.savetxt(csv_path, np.hstack([x, y]), delimiter=",",
           header="x,y", comments="", fmt="%.6f")
print("数据形状:", x.shape, y.shape)
print("真实参数: w =", W_TRUE, " b =", B_TRUE)
print("已保存:", csv_path)

x_train, y_train = x[:160], y[:160]
x_test, y_test = x[160:], y[160:]
print("训练集:", x_train.shape[0], " 测试集:", x_test.shape[0])

# ---------------------------------------------------------------
# 2. 定义模型与损失
# ---------------------------------------------------------------
title("2. 模型：y_hat = w * x + b")
w = tf.Variable(0.0, name="w")
b = tf.Variable(0.0, name="b")
print("初始参数: w =", float(w.numpy()), " b =", float(b.numpy()))


def model(x):
    return w * x + b


def mse_loss(y_pred, y_true):
    return tf.reduce_mean(tf.square(y_pred - y_true))


print("初始损失:", float(mse_loss(model(x_train), y_train)))

# ---------------------------------------------------------------
# 3. 训练循环
# ---------------------------------------------------------------
title("3. 训练循环：前向 -> 求梯度 -> 更新")
LR = 0.1
EPOCHS = 200
loss_history = []
w_history, b_history = [], []

for epoch in range(EPOCHS):
    with tf.GradientTape() as tape:
        y_pred = model(x_train)
        loss = mse_loss(y_pred, y_train)
    grads = tape.gradient(loss, [w, b])
    w.assign_sub(LR * grads[0])
    b.assign_sub(LR * grads[1])

    loss_history.append(float(loss))
    w_history.append(float(w.numpy()))
    b_history.append(float(b.numpy()))

    if epoch % 20 == 0 or epoch == EPOCHS - 1:
        print(f"epoch {epoch:3d}  loss = {float(loss):8.4f}  "
              f"w = {float(w.numpy()):6.3f}  b = {float(b.numpy()):6.3f}")

# ---------------------------------------------------------------
# 4. 评估
# ---------------------------------------------------------------
title("4. 评估")
train_mse = float(mse_loss(model(x_train), y_train))
test_mse = float(mse_loss(model(x_test), y_test))
print("训练集 MSE:", round(train_mse, 5))
print("测试集 MSE:", round(test_mse, 5))
print("学到的参数: w =", round(float(w.numpy()), 4), " b =", round(float(b.numpy()), 4))
print("真实参数  : w =", W_TRUE, " b =", B_TRUE)

# 最小二乘解析解作为对照
A = np.hstack([x_train, np.ones_like(x_train)])
w_ls, b_ls = np.linalg.lstsq(A, y_train, rcond=None)[0]
print("最小二乘解: w =", round(float(w_ls[0]), 4), " b =", round(float(b_ls[0]), 4))

# ---------------------------------------------------------------
# 5. 可视化
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))

ax = axes[0]
ax.scatter(x_train, y_train, s=12, alpha=0.5, label="训练数据")
ax.scatter(x_test, y_test, s=12, alpha=0.5, color="#c15415", label="测试数据")
xs = np.linspace(-1, 1, 100)
ax.plot(xs, W_TRUE * xs + B_TRUE, "--", color="black", lw=1.2, label="真实直线")
ax.plot(xs, float(w.numpy()) * xs + float(b.numpy()), color="#174e8c", lw=2, label="拟合直线")
ax.set_title("拟合结果")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(loss_history, color="#006e7f")
ax.set_title("训练损失")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE")
ax.set_yscale("log")
ax.grid(alpha=0.25, which="both")

ax = axes[2]
y_hat_test = model(x_test).numpy().ravel()
ax.scatter(y_test, y_hat_test, s=16, alpha=0.7, color="#174e8c")
lim = [min(y_test.min(), y_hat_test.min()), max(y_test.max(), y_hat_test.max())]
ax.plot(lim, lim, "--", color="#c15415", lw=1.2, label="完美预测")
ax.set_title("测试集：预测值 vs 真实值")
ax.set_xlabel("真实 y")
ax.set_ylabel("预测 y")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.tight_layout()
fig.savefig(FIG / "linear_regression.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "linear_regression.png")
print("\n实验 04 运行完毕。")
