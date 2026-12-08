# -*- coding: utf-8 -*-
"""
实验 06  完整的图像分类流程：Fashion-MNIST
运行环境：conda activate TF2.1
运行方式：python exp06_fashion_mlp.py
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
# 1. 准备数据
# ---------------------------------------------------------------
title("1. 加载 Fashion-MNIST")
npz_path = DATA / "fashion_subset.npz"
if npz_path.exists():
    d = np.load(npz_path)
    x_train, y_train = d["x_train"], d["y_train"]
    x_test, y_test = d["x_test"], d["y_test"]
    print("从本地文件加载:", npz_path)
else:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train, y_train = x_train[:12000], y_train[:12000]
    x_test, y_test = x_test[:2000], y_test[:2000]
    np.savez_compressed(npz_path, x_train=x_train, y_train=y_train,
                        x_test=x_test, y_test=y_test)
    print("首次运行：已下载并保存子集到", npz_path)

print("训练集:", x_train.shape, " 测试集:", x_test.shape)
print("像素取值范围:", x_train.min(), "~", x_train.max())
print("标签取值范围:", y_train.min(), "~", y_train.max())

counts = np.bincount(y_train, minlength=10)
print("训练集各类别数量:")
for i, name in enumerate(CLASS_NAMES):
    print(f"  {i} {name:4s}: {counts[i]}")

# 归一化到 [0, 1]
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# ---------------------------------------------------------------
# 2. tf.data 数据管道
# ---------------------------------------------------------------
title("2. 构造 tf.data 管道")
BATCH = 64
train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(10000, seed=42)
            .batch(BATCH)
            .prefetch(tf.data.experimental.AUTOTUNE))
test_ds = (tf.data.Dataset.from_tensor_slices((x_test, y_test))
           .batch(BATCH)
           .prefetch(tf.data.experimental.AUTOTUNE))
for images, labels in train_ds.take(1):
    print("一个批次:", images.shape, labels.shape, images.dtype)

# ---------------------------------------------------------------
# 3. 搭建模型
# ---------------------------------------------------------------
title("3. 搭建模型")
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28), name="flatten"),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
], name="fashion_mlp")
model.summary()
print("可训练参数总数:", model.count_params())

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------------------------------------
# 4. 训练
# ---------------------------------------------------------------
title("4. 训练")
EPOCHS = 8
history = model.fit(train_ds, validation_data=test_ds,
                    epochs=EPOCHS, verbose=0)
for i in range(EPOCHS):
    print(f"epoch {i}: loss = {history.history['loss'][i]:.4f}  "
          f"acc = {history.history['accuracy'][i]:.4f}  "
          f"val_loss = {history.history['val_loss'][i]:.4f}  "
          f"val_acc = {history.history['val_accuracy'][i]:.4f}")

# ---------------------------------------------------------------
# 5. 评估与错误分析
# ---------------------------------------------------------------
title("5. 评估")
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print("测试集 loss =", round(test_loss, 4))
print("测试集 accuracy =", round(test_acc, 4))

prob = model.predict(x_test, batch_size=256, verbose=0)
pred = prob.argmax(axis=1)

cm = np.zeros((10, 10), dtype=int)
for t, p in zip(y_test, pred):
    cm[t, p] += 1
print("\n混淆矩阵（行=真实，列=预测）:")
print(cm)

print("\n各类别准确率:")
for i, name in enumerate(CLASS_NAMES):
    acc_i = cm[i, i] / cm[i].sum()
    print(f"  {i} {name:4s}: {acc_i:.3f}")

# 找出置信度高但预测错误的样本
wrong = np.where(pred != y_test)[0]
wrong = wrong[np.argsort(-prob[wrong, pred[wrong]])][:8]
print("\n错误样本示例（真实 -> 预测，置信度）:")
for idx in wrong[:5]:
    print(f"  第 {idx} 张: {CLASS_NAMES[y_test[idx]]} -> "
          f"{CLASS_NAMES[pred[idx]]}  ({prob[idx, pred[idx]]:.3f})")

model.save(str(DATA / "fashion_mlp.h5"))
print("\n模型已保存:", DATA / "fashion_mlp.h5")

# ---------------------------------------------------------------
# 6. 可视化
# ---------------------------------------------------------------
# 图 1：样本与类别分布
mosaic = [["a0", "a1", "a2", "a3", "a4", "a5"],
          ["a6", "a7", "a8", "a9", "bar", "bar"]]
fig, axd = plt.subplot_mosaic(mosaic, figsize=(11.5, 4.6))
for k in range(10):
    ax = axd[f"a{k}"]
    ax.imshow(x_train[k], cmap="gray")
    ax.set_title(f"{y_train[k]} {CLASS_NAMES[y_train[k]]}", fontsize=8)
    ax.axis("off")
ax = axd["bar"]
ax.barh(range(10), counts, color="#174e8c", alpha=0.85, height=0.62)
for i, v in enumerate(counts):
    ax.text(v + 8, i, str(v), va="center", fontsize=7, color="#5c5c5c")
ax.set_yticks(range(10))
ax.set_yticklabels(CLASS_NAMES, fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, counts.max() * 1.18)
ax.set_title("训练集类别分布", fontsize=9)
ax.tick_params(axis="x", labelsize=7)
fig.tight_layout()
fig.savefig(FIG / "dataset_overview.png", bbox_inches="tight")

# 图 2：训练曲线
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(history.history["loss"], label="训练")
axes[0].plot(history.history["val_loss"], label="测试")
axes[0].set_title("损失曲线")
axes[0].set_xlabel("epoch")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.25)
axes[1].plot(history.history["accuracy"], label="训练")
axes[1].plot(history.history["val_accuracy"], label="测试")
axes[1].set_title("准确率曲线")
axes[1].set_xlabel("epoch")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "training_curves.png", bbox_inches="tight")

# 图 3：混淆矩阵
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(10))
ax.set_yticks(range(10))
ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(CLASS_NAMES, fontsize=8)
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
for i in range(10):
    for j in range(10):
        if cm[i, j] > 0:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
ax.set_title("测试集混淆矩阵")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(FIG / "confusion_matrix.png", bbox_inches="tight")

# 图 4：错误样本
fig, axes = plt.subplots(2, 4, figsize=(9.5, 5.0))
for ax, idx in zip(axes.ravel(), wrong):
    ax.imshow(x_test[idx], cmap="gray")
    ax.set_title(f"真: {CLASS_NAMES[y_test[idx]]}\n"
                 f"预: {CLASS_NAMES[pred[idx]]} ({prob[idx, pred[idx]]:.2f})",
                 fontsize=8.5)
    ax.axis("off")
fig.suptitle("模型判断错误的样本")
fig.tight_layout()
fig.savefig(FIG / "errors.png", bbox_inches="tight")

print("\n已保存图像: dataset_overview.png / training_curves.png / "
      "confusion_matrix.png / errors.png")
print("\n实验 06 运行完毕。")
