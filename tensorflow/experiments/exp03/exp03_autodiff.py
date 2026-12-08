# -*- coding: utf-8 -*-
"""
实验 03  自动微分：GradientTape
运行环境：conda activate TF2.1
运行方式：python exp03_autodiff.py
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
FIG.mkdir(exist_ok=True)
tf.random.set_seed(42)


def title(text):
    print("\n" + "=" * 58)
    print(text)
    print("=" * 58)


# ---------------------------------------------------------------
# 1. 一元函数求导
# ---------------------------------------------------------------
title("1. 一元函数求导")
# f(x) = x^2 - 3x + 2，导数 f'(x) = 2x - 3
x = tf.Variable(2.0)
with tf.GradientTape() as tape:
    y = x ** 2 - 3 * x + 2
dy_dx = tape.gradient(y, x)
print("f(2) =", float(y))
print("自动微分得到 f'(2) =", float(dy_dx))
print("解析解 2*2-3 =", 2 * 2 - 3)

# ---------------------------------------------------------------
# 2. 多元函数偏导
# ---------------------------------------------------------------
title("2. 多元函数偏导")
# f(x, y) = x^2 * y + y^3
x = tf.Variable(2.0)
y = tf.Variable(3.0)
with tf.GradientTape(persistent=True) as tape:
    f = x ** 2 * y + y ** 3
df_dx, df_dy = tape.gradient(f, [x, y])
print("f(2,3) =", float(f))
print("df/dx =", float(df_dx), " 解析解 2xy =", 2 * 2 * 3)
print("df/dy =", float(df_dy), " 解析解 x^2+3y^2 =", 4 + 27)
del tape

# ---------------------------------------------------------------
# 3. 对向量求梯度
# ---------------------------------------------------------------
title("3. 对向量求梯度")
v = tf.Variable([1.0, 2.0, 3.0])
with tf.GradientTape() as tape:
    s = tf.reduce_sum(v ** 2)
grad = tape.gradient(s, v)
print("v =", v.numpy())
print("sum(v^2) =", float(s))
print("梯度 =", grad.numpy(), " (应为 2v)")

# 对向量输出直接求梯度会失败，必须先聚合成标量
with tf.GradientTape() as tape:
    out = v * 3
try:
    g = tape.gradient(out, v)
    print("直接对向量输出求梯度得到:", g)
except Exception as e:
    print("对向量输出直接求梯度会报错:", str(e).splitlines()[0][:90])
with tf.GradientTape() as tape:
    out = v * 3
    loss = tf.reduce_sum(out)
print("先 reduce_sum 再求梯度:", tape.gradient(loss, v).numpy())

# ---------------------------------------------------------------
# 4. 二阶导数
# ---------------------------------------------------------------
title("4. 二阶导数")
# f(x) = x^3，一阶 3x^2，二阶 6x
x = tf.Variable(2.0)
with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        y = x ** 3
    first = inner.gradient(y, x)
second = outer.gradient(first, x)
print("f'(2) =", float(first), " (3x^2 = 12)")
print("f''(2) =", float(second), " (6x = 12)")

# ---------------------------------------------------------------
# 5. 默认只追踪 Variable
# ---------------------------------------------------------------
title("5. 为什么梯度是 None")
c = tf.constant(3.0)          # 常量，不是 Variable
with tf.GradientTape() as tape:
    y = c ** 2
print("对常量求梯度:", tape.gradient(y, c))
with tf.GradientTape() as tape:
    tape.watch(c)             # 手动加入监听
    y = c ** 2
print("tape.watch 之后:", tape.gradient(y, c))

# ---------------------------------------------------------------
# 6. 用梯度下降找最小值
# ---------------------------------------------------------------
title("6. 亲手做一次梯度下降")
# f(x) = (x - 5)^2 + 2，最小值在 x = 5
x = tf.Variable(-4.0)
lr = 0.1
history_x, history_loss = [], []
for step in range(31):
    with tf.GradientTape() as tape:
        loss = (x - 5.0) ** 2 + 2.0
    g = tape.gradient(loss, x)
    x.assign_sub(lr * g)          # x = x - lr * grad
    history_x.append(float(x.numpy()))
    history_loss.append(float(loss))
    if step % 5 == 0:
        print(f"step {step:2d}: x = {float(x.numpy()):7.3f}, loss = {float(loss):8.4f}, grad = {float(g):7.3f}")
print("最终 x =", round(float(x.numpy()), 4), "（理论最优 5.0）")
print("最终 loss =", round(float(history_loss[-1]), 6), "（理论最小 2.0）")

# ---------------------------------------------------------------
# 7. 可视化
# ---------------------------------------------------------------
xs = np.linspace(-5, 5, 200)
ys = xs ** 2 - 3 * xs + 2
k = 1.0                     # f'(2) = 1
tangent = ys[np.abs(xs - 2).argmin()] + k * (xs - 2)

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

ax = axes[0]
ax.plot(xs, ys, color="#174e8c", label="f(x)=x²-3x+2")
ax.plot(xs, tangent, "--", color="#c15415", label="x=2 处的切线")
ax.scatter([2], [0], color="#c15415", zorder=5)
ax.set_title("导数 = 切线的斜率")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
curve = (xs - 5) ** 2 + 2
ax.plot(xs, curve, color="#174e8c")
ax.scatter(history_x, (np.array(history_x) - 5) ** 2 + 2,
           c=range(len(history_x)), cmap="autumn", s=18, zorder=5)
ax.scatter([5], [2], marker="*", s=160, color="#c15415", label="最小值 (5, 2)")
ax.set_title("梯度下降的轨迹")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

ax = axes[2]
ax.plot(history_loss, color="#006e7f", marker="o", markersize=2.5)
ax.set_xlabel("迭代步数")
ax.set_ylabel("损失")
ax.set_yscale("log")
ax.set_title("损失随迭代下降")
ax.grid(alpha=0.25, which="both")

fig.tight_layout()
fig.savefig(FIG / "gradient_descent.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "gradient_descent.png")
print("\n实验 03 运行完毕。")
