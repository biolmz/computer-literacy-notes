# -*- coding: utf-8 -*-
"""
实验 08  卷积神经网络：让模型看见局部特征
运行环境：conda activate TF2.1
运行方式：python exp08_cnn.py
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
# 1. 数据
# ---------------------------------------------------------------
title("1. 加载数据并增加通道维")
src = np.load(ROOT.parent / "exp06" / "data" / "fashion_subset.npz")
x_train = (src["x_train"].astype("float32") / 255.0)[..., None]
x_test = (src["x_test"].astype("float32") / 255.0)[..., None]
y_train, y_test = src["y_train"], src["y_test"]
print("x_train:", x_train.shape, " x_test:", x_test.shape)

train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(10000, seed=42).batch(64)
            .prefetch(tf.data.experimental.AUTOTUNE))
test_ds = (tf.data.Dataset.from_tensor_slices((x_test, y_test))
           .batch(64).prefetch(tf.data.experimental.AUTOTUNE))

# ---------------------------------------------------------------
# 2. 搭建 CNN
# ---------------------------------------------------------------
title("2. 搭建卷积网络")
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu",
                           input_shape=(28, 28, 1), name="conv1"),
    tf.keras.layers.MaxPooling2D((2, 2), name="pool1"),
    tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu",
                           name="conv2"),
    tf.keras.layers.MaxPooling2D((2, 2), name="pool2"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
], name="fashion_cnn")
model.summary()

model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# ---------------------------------------------------------------
# 3. 训练
# ---------------------------------------------------------------
title("3. 训练")
EPOCHS = 6
history = model.fit(train_ds, validation_data=test_ds, epochs=EPOCHS, verbose=0)
for i in range(EPOCHS):
    print(f"epoch {i}: loss = {history.history['loss'][i]:.4f}  "
          f"acc = {history.history['accuracy'][i]:.4f}  "
          f"val_loss = {history.history['val_loss'][i]:.4f}  "
          f"val_acc = {history.history['val_accuracy'][i]:.4f}")

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print("\n测试集 loss =", round(test_loss, 4), " accuracy =", round(test_acc, 4))
print("对比实验 06 的全连接网络（85.4%）：", f"{test_acc * 100:.1f}%")

# ---------------------------------------------------------------
# 4. 卷积核与特征图
# ---------------------------------------------------------------
title("4. 看看卷积层学到了什么")
w1 = model.get_layer("conv1").get_weights()[0]
print("第一层卷积核形状:", w1.shape, "（高, 宽, 输入通道, 输出通道）")
print("第二层卷积核形状:", model.get_layer("conv2").get_weights()[0].shape)

img = x_test[0:1]
act_model = tf.keras.Model(
    inputs=model.input,
    outputs=[model.get_layer("conv1").output, model.get_layer("conv2").output])
act1, act2 = act_model.predict(img, verbose=0)
print("conv1 输出:", act1.shape, " conv2 输出:", act2.shape)

# ---------------------------------------------------------------
# 5. 数据增强示例
# ---------------------------------------------------------------
title("5. 数据增强")
aug = tf.keras.preprocessing.image.ImageDataGenerator(
    rotation_range=15, width_shift_range=0.12, height_shift_range=0.12,
    zoom_range=0.12, horizontal_flip=True, fill_mode="nearest")
print("增强参数: 旋转 ±15°，平移 12%，缩放 12%，随机水平翻转")

# ---------------------------------------------------------------
# 6. 可视化
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(history.history["accuracy"], label="训练")
axes[0].plot(history.history["val_accuracy"], label="测试")
axes[0].set_title("准确率")
axes[0].set_xlabel("epoch")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.25)
axes[1].plot(history.history["loss"], label="训练")
axes[1].plot(history.history["val_loss"], label="测试")
axes[1].set_title("损失")
axes[1].set_xlabel("epoch")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "cnn_curves.png", bbox_inches="tight")

# 卷积核
fig, axes = plt.subplots(4, 4, figsize=(6.2, 6.2))
for i, ax in enumerate(axes.ravel()):
    k = w1[:, :, 0, i]
    ax.imshow(k, cmap="RdBu_r", vmin=-np.abs(w1).max(), vmax=np.abs(w1).max())
    ax.set_title(f"filter {i}", fontsize=8)
    ax.axis("off")
fig.suptitle("第一层 16 个 3×3 卷积核")
fig.tight_layout()
fig.savefig(FIG / "filters.png", bbox_inches="tight")

# 特征图
fig, axes = plt.subplots(3, 8, figsize=(12, 4.8))
for j in range(8):
    if j == 0:
        axes[0, j].imshow(x_test[0, :, :, 0], cmap="gray")
        axes[0, j].set_title("输入", fontsize=9)
    axes[0, j].axis("off")
    axes[1, j].imshow(act1[0, :, :, j], cmap="viridis")
    axes[1, j].set_title(f"conv1-{j}" if j < 4 else "", fontsize=8)
    axes[1, j].axis("off")
    axes[2, j].imshow(act2[0, :, :, j], cmap="viridis")
    axes[2, j].set_title(f"conv2-{j}" if j < 4 else "", fontsize=8)
    axes[2, j].axis("off")
fig.suptitle(f"同一张图片（真实类别：{CLASS_NAMES[int(y_test[0])]}）经过卷积后的特征图")
fig.tight_layout()
fig.savefig(FIG / "feature_maps.png", bbox_inches="tight")

# 增强结果
fig, axes = plt.subplots(1, 7, figsize=(12, 2.4))
axes[0].imshow(x_train[0, :, :, 0], cmap="gray")
axes[0].set_title("原图", fontsize=9)
axes[0].axis("off")
gen = aug.flow(x_train[0:1], batch_size=1, seed=7)
for j in range(1, 7):
    batch = next(gen)[0, :, :, 0]
    axes[j].imshow(batch, cmap="gray")
    axes[j].set_title(f"增强 {j}", fontsize=9)
    axes[j].axis("off")
fig.suptitle("同一张图片的随机增强版本")
fig.tight_layout()
fig.savefig(FIG / "augmentation.png", bbox_inches="tight")

model.save(str(DATA / "fashion_cnn.h5"))
print("模型已保存:", DATA / "fashion_cnn.h5")
print("已保存图像: cnn_curves.png / filters.png / feature_maps.png / augmentation.png")
print("\n实验 08 运行完毕。")
