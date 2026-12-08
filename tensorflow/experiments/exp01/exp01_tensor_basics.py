# -*- coding: utf-8 -*-
"""
实验 01  张量：一切数据的容器
运行环境：conda activate TF2.1  (TensorFlow 2.1.0 / Python 3.7)
运行方式：python exp01_tensor_basics.py
"""
import os
import sys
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
np.random.seed(42)


def title(text):
    print("\n" + "=" * 58)
    print(text)
    print("=" * 58)


# ---------------------------------------------------------------
# 1. 环境体检
# ---------------------------------------------------------------
title("1. 环境体检")
print("Python 版本 :", sys.version.split()[0])
print("TensorFlow  :", tf.__version__)
print("Eager 模式  :", tf.executing_eagerly())
gpus = tf.config.experimental.list_physical_devices("GPU")
print("可用 GPU 数量:", len(gpus))
print("CPU 设备    :", [d.name for d in tf.config.list_physical_devices("CPU")])

# ---------------------------------------------------------------
# 2. 从 Python 数据创建张量
# ---------------------------------------------------------------
title("2. 创建张量")
scalar = tf.constant(3.14)
vector = tf.constant([1.0, 2.0, 3.0])
matrix = tf.constant([[1.0, 2.0], [3.0, 4.0]])

print("标量:", scalar)
print("向量:", vector)
print("矩阵:")
print(matrix)
print("matrix 的形状 shape =", matrix.shape, " 维度 ndim =", matrix.ndim,
      " 类型 dtype =", matrix.dtype)

zeros = tf.zeros((2, 3))
ones = tf.ones((3,))
full = tf.fill((2, 2), 7.0)
seq = tf.range(0, 10, delta=2)
rand = tf.random.uniform((2, 3), minval=0, maxval=1, seed=1)
print("\ntf.zeros((2,3)):\n", zeros)
print("tf.ones((3,)):", ones)
print("tf.fill((2,2), 7.0):\n", full)
print("tf.range(0,10,2):", seq)
print("tf.random.uniform((2,3)):\n", rand)

# 从 NumPy 数组创建
arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
t_from_np = tf.constant(arr)
print("\nNumPy 数组 -> 张量:", t_from_np.dtype, t_from_np.shape)

# ---------------------------------------------------------------
# 3. 张量的阶：标量、向量、矩阵、三阶张量
# ---------------------------------------------------------------
title("3. 张量的阶（rank）")
rank0 = tf.constant(7)
rank1 = tf.constant([7, 8, 9])
rank2 = tf.constant([[7, 8], [9, 10]])
rank3 = tf.zeros((2, 3, 4))
for name, t in [("rank0 标量", rank0), ("rank1 向量", rank1),
                ("rank2 矩阵", rank2), ("rank3 三阶", rank3)]:
    print(f"{name:12s} shape={t.shape}  ndim={t.ndim}  元素个数={tf.size(t).numpy()}")

# ---------------------------------------------------------------
# 4. 索引与切片
# ---------------------------------------------------------------
title("4. 索引与切片")
x = tf.constant([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])
print("x =\n", x)
print("x[0]        ->", x[0])
print("x[:, 1]     ->", x[:, 1])
print("x[0:2, 1:]  ->\n", x[0:2, 1:])
print("x[..., -1]  ->", x[..., -1])

# ---------------------------------------------------------------
# 5. 数据类型与转换
# ---------------------------------------------------------------
title("5. dtype 与类型转换")
a_int = tf.constant([1, 2, 3])
print("整型张量:", a_int, a_int.dtype)
a_float = tf.cast(a_int, tf.float32)
print("tf.cast 之后:", a_float, a_float.dtype)
print("注意：float32 是 TensorFlow 的默认浮点类型")
# 整型与浮点型直接相加会报错，必须显式转换
try:
    _ = a_int + 0.5
except Exception as e:
    print("整型 + 浮点 触发异常:", type(e).__name__, "->", str(e).splitlines()[0][:80])

# ---------------------------------------------------------------
# 6. tf.Variable：会被训练修改的张量
# ---------------------------------------------------------------
title("6. tf.Variable")
w = tf.Variable([[1.0, 2.0], [3.0, 4.0]], name="w")
print("初始值:\n", w)
print("trainable =", w.trainable)
w.assign(w * 2)
print("assign(w*2) 之后:\n", w)
w[0, 0].assign(100.0)
print("修改单个元素后:\n", w)

# ---------------------------------------------------------------
# 7. 与 NumPy 互相转换
# ---------------------------------------------------------------
title("7. 张量 <-> NumPy")
t = tf.constant([[1.0, 2.0], [3.0, 4.0]])
n = t.numpy()
print("t.numpy() 得到:", type(n), n.dtype)
n[0, 0] = 99.0
print("修改 NumPy 数组后张量不变:\n", t.numpy())
print("np.array(t) 也可以:", np.array(t).shape)

# ---------------------------------------------------------------
# 8. 画图：矩阵数值热力图 + 张量阶示意
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

ax = axes[0]
data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
im = ax.imshow(data, cmap="Blues", vmin=0, vmax=7)
for i in range(data.shape[0]):
    for j in range(data.shape[1]):
        ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                fontsize=14, color="black")
ax.set_xticks(range(3))
ax.set_yticks(range(2))
ax.set_title("一个 shape=(2, 3) 的张量")
ax.set_xlabel("第 1 维（列）")
ax.set_ylabel("第 0 维（行）")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax = axes[1]
ax.axis("off")
ax.set_xlim(0, 10)
ax.set_ylim(0, 5)

def draw_cell(x, y, s=0.42, color="#cfe0f3"):
    ax.add_patch(plt.Rectangle((x, y), s, s, fc=color, ec="#174e8c", lw=1.0))

# 标量
ax.text(1.2, 3.55, "标量", ha="center", fontsize=11)
draw_cell(0.99, 2.2, 0.55)
ax.text(1.27, 2.47, "7", ha="center", va="center", fontsize=11)
ax.text(1.2, 1.55, "shape=()", ha="center", fontsize=9, color="#5c5c5c")

# 向量
ax.text(3.7, 3.55, "向量", ha="center", fontsize=11)
for k in range(3):
    draw_cell(3.0 + 0.46 * k, 2.2)
ax.text(3.7, 1.55, "shape=(3,)", ha="center", fontsize=9, color="#5c5c5c")

# 矩阵
ax.text(6.2, 3.55, "矩阵", ha="center", fontsize=11)
for i in range(2):
    for j in range(3):
        draw_cell(5.5 + 0.44 * j, 2.05 + 0.44 * i)
ax.text(6.2, 1.55, "shape=(2, 3)", ha="center", fontsize=9, color="#5c5c5c")

# 三阶张量：叠放三帧
ax.text(8.7, 3.55, "图像 / 三阶", ha="center", fontsize=11)
for k in range(3):
    ax.add_patch(plt.Rectangle((8.15 + 0.16 * k, 2.0 + 0.16 * k), 0.95, 0.95,
                               fc="#cfe0f3", ec="#174e8c", lw=1.0, alpha=0.95))
ax.text(8.7, 1.55, "shape=(h, w, c)", ha="center", fontsize=9, color="#5c5c5c")

ax.set_title("从标量到张量：维度的增长")
fig.tight_layout()
fig.savefig(FIG / "tensor_basics.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "tensor_basics.png")
print("\n实验 01 运行完毕。")
