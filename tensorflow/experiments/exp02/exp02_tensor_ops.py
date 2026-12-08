# -*- coding: utf-8 -*-
"""
实验 02  张量运算、广播与形状变换
运行环境：conda activate TF2.1
运行方式：python exp02_tensor_ops.py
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
# 1. 逐元素运算
# ---------------------------------------------------------------
title("1. 逐元素运算")
a = tf.constant([1.0, 2.0, 3.0])
b = tf.constant([10.0, 20.0, 30.0])
print("a + b      =", a + b)
print("a * b      =", a * b)
print("b / a      =", b / a)
print("a ** 2     =", a ** 2)
print("tf.sqrt(b) =", tf.sqrt(b))
print("注意：形状相同，运算逐元素进行，不会做矩阵乘法")

# ---------------------------------------------------------------
# 2. 广播（broadcasting）
# ---------------------------------------------------------------
title("2. 广播：形状不同也能运算")
A = tf.constant([[1.0], [2.0], [3.0]])          # (3, 1)
B = tf.constant([[10.0, 20.0, 30.0, 40.0]])     # (1, 4)
C = A + B
print("A.shape =", A.shape)
print("B.shape =", B.shape)
print("(A + B).shape =", C.shape)
print("结果:\n", C.numpy())
print("规则：从最后一维向前对齐，维度为 1 或缺失的一维会被“拉伸”")

# ---------------------------------------------------------------
# 3. 矩阵乘法
# ---------------------------------------------------------------
title("3. 矩阵乘法")
X = tf.constant([[1.0, 2.0, 3.0],
                 [4.0, 5.0, 6.0]])              # (2, 3)
W = tf.constant([[1.0, 0.0],
                 [0.0, 1.0],
                 [1.0, 1.0]])                   # (3, 2)
Y = tf.matmul(X, W)                             # (2, 2)
print("X.shape =", X.shape, " W.shape =", W.shape, " -> Y.shape =", Y.shape)
print("tf.matmul(X, W) =\n", Y.numpy())
print("X @ W 与 tf.matmul 等价:\n", (X @ W).numpy())
print("逐元素乘 X * X 的形状:", (X * X).shape)

# ---------------------------------------------------------------
# 4. 聚合运算
# ---------------------------------------------------------------
title("4. 聚合：sum / mean / max")
M = tf.constant([[1.0, 2.0, 3.0],
                 [4.0, 5.0, 6.0]])
print("M =\n", M.numpy())
print("tf.reduce_sum(M)            =", tf.reduce_sum(M).numpy())
print("tf.reduce_sum(M, axis=0)    =", tf.reduce_sum(M, axis=0).numpy(), "  按列求和")
print("tf.reduce_sum(M, axis=1)    =", tf.reduce_sum(M, axis=1).numpy(), "  按行求和")
print("tf.reduce_mean(M, axis=1, keepdims=True).shape =",
      tf.reduce_mean(M, axis=1, keepdims=True).shape)
print("tf.argmax(M, axis=1)        =", tf.argmax(M, axis=1).numpy(), "  每行最大值的下标")
print("tf.nn.softmax(M).numpy() =\n", tf.nn.softmax(M).numpy().round(4))

# ---------------------------------------------------------------
# 5. 形状变换
# ---------------------------------------------------------------
title("5. 形状变换")
t = tf.range(12)
print("t.shape =", t.shape)
print("reshape((3,4)).shape  =", tf.reshape(t, (3, 4)).shape)
print("reshape((-1,6)).shape =", tf.reshape(t, (-1, 6)).shape, " (-1 表示自动推断)")
v = tf.constant([1.0, 2.0, 3.0])
print("expand_dims(v, 0).shape =", tf.expand_dims(v, 0).shape)
print("expand_dims(v, 1).shape =", tf.expand_dims(v, 1).shape)
print("squeeze 回去:", tf.squeeze(tf.expand_dims(v, 0)).shape)
mat = tf.reshape(t, (3, 4))
print("transpose(mat).shape =", tf.transpose(mat).shape)
print("transpose 后:\n", tf.transpose(mat).numpy())
p1 = tf.ones((2, 2))
p2 = tf.zeros((2, 2))
print("concat([p1,p2], axis=0).shape =", tf.concat([p1, p2], axis=0).shape)
print("stack([p1,p2], axis=0).shape  =", tf.stack([p1, p2], axis=0).shape)
print("split 按列分成两半:", [x.shape for x in tf.split(mat, 2, axis=1)])
print("unstack 按第 0 维拆开:", [x.shape for x in tf.unstack(mat)])

# ---------------------------------------------------------------
# 6. 用真实图像做运算
# ---------------------------------------------------------------
title("6. 一张图片就是一个张量")
# 用 NumPy 合成一张 96x96 的彩色图片
H = Wd = 96
yy, xx = np.mgrid[0:H, 0:Wd]
img = np.zeros((H, Wd, 3), dtype=np.float32)
img[..., 0] = 0.35 + 0.45 * (yy / H)          # 红：天空
img[..., 1] = 0.55 + 0.30 * (yy / H)          # 绿
img[..., 2] = 0.85 - 0.25 * (yy / H)          # 蓝
sun = (xx - 68) ** 2 + (yy - 26) ** 2 < 16 ** 2
img[sun] = [1.0, 0.92, 0.55]
mountain = yy > (70 - 0.55 * np.abs(xx - 46))
img[mountain] = [0.18, 0.32, 0.28]
img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
image = tf.constant(img)
print("image.shape =", image.shape, " dtype =", image.dtype)
print("像素值范围:", int(tf.reduce_min(image)), "~", int(tf.reduce_max(image)))

flipped = tf.image.flip_left_right(image)
bright = tf.image.adjust_brightness(image, delta=0.25)
gray = tf.image.rgb_to_grayscale(image)
cropped = tf.image.central_crop(image, central_fraction=0.6)
small = tf.image.resize(image, (48, 48))
normalized = tf.cast(image, tf.float32) / 255.0
print("flip 后形状:", flipped.shape)
print("灰度图形状:", gray.shape, " (通道数从 3 变成 1)")
print("resize 后形状:", small.shape)
print("归一化后范围:", float(tf.reduce_min(normalized)), "~", float(tf.reduce_max(normalized)))

# ---------------------------------------------------------------
# 7. 可视化
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
panels = [(np.array([[1.], [2.], [3.]]), "A  shape=(3,1)"),
          (np.array([[10., 20., 30., 40.]]), "B  shape=(1,4)"),
          (C.numpy(), "A + B  shape=(3,4)")]
for ax, (mat, name) in zip(axes, panels):
    ax.imshow(mat, cmap="Blues", aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=11)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_yticks(range(mat.shape[0]))
    ax.set_title(name)
fig.suptitle("广播：一个 (3,1) 与一个 (1,4) 相加得到 (3,4)", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "broadcasting.png", bbox_inches="tight")

fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
show = [("原图 96x96x3", image.numpy()),
        ("左右翻转", flipped.numpy()),
        ("亮度 +0.25", bright.numpy()),
        ("转灰度", gray.numpy().squeeze()),
        ("中心裁剪 60%", cropped.numpy()),
        ("缩小到 48x48", small.numpy().astype(np.uint8))]
for ax, (name, im) in zip(axes.ravel(), show):
    ax.imshow(im, cmap=None if im.ndim == 3 else "gray")
    ax.set_title(name, fontsize=10)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIG / "image_ops.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "broadcasting.png")
print("已保存图像:", FIG / "image_ops.png")
print("\n实验 02 运行完毕。")
