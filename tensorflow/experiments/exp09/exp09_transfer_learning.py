# -*- coding: utf-8 -*-
"""
实验 09  迁移学习：借用 ImageNet 的眼睛
运行环境：conda activate TF2.1
运行方式：python exp09_transfer_learning.py
"""
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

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

CLASS_FOLDERS = ["airplane", "automobile", "bird", "cat", "dog"]
CLASS_NAMES = ["飞机", "汽车", "鸟", "猫", "狗"]
IMG_SIZE = 96


def title(text):
    print("\n" + "=" * 58)
    print(text)
    print("=" * 58)


# ---------------------------------------------------------------
# 1. 准备一个五分类的小数据集（首次运行需要下载 CIFAR-10）
# ---------------------------------------------------------------
title("1. 准备数据")
train_dir = DATA / "train"
test_dir = DATA / "test"
ready = all((train_dir / c).exists() for c in CLASS_FOLDERS) and \
        all((test_dir / c).exists() for c in CLASS_FOLDERS)

if not ready:
    print("首次运行：下载 CIFAR-10 并抽取 5 个类别 ...")
    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.cifar10.load_data()
    y_tr, y_te = y_tr.ravel(), y_te.ravel()
    src_ids = [0, 1, 2, 3, 5]          # 飞机、汽车、鸟、猫、狗
    for new_id, old_id in enumerate(src_ids):
        for split, xs, ys, base in [("train", x_tr, y_tr, train_dir),
                                    ("test", x_te, y_te, test_dir)]:
            folder = base / CLASS_FOLDERS[new_id]
            folder.mkdir(parents=True, exist_ok=True)
            ids = np.where(ys == old_id)[0][:400 if split == "train" else 100]
            for k, i in enumerate(ids):
                im = Image.fromarray(xs[i]).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
                im.save(folder / f"{split}_{new_id}_{k:03d}.jpg", quality=92)
        print(f"  {CLASS_NAMES[new_id]:2s}: 训练 400 张，测试 100 张")
    print("数据已保存到", DATA)

n_train = sum(1 for _ in (train_dir.glob("*/*.jpg")))
n_test = sum(1 for _ in (test_dir.glob("*/*.jpg")))
print("训练图片总数:", n_train, " 测试图片总数:", n_test)

# ---------------------------------------------------------------
# 2. 构造数据集
# ---------------------------------------------------------------
batch_size = 32
preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

train_gen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=preprocess, horizontal_flip=True,
    rotation_range=8, zoom_range=0.08).flow_from_directory(
    str(train_dir), target_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size,
    class_mode="categorical", shuffle=True, seed=42)
val_gen = tf.keras.preprocessing.image.ImageDataGenerator(
    preprocessing_function=preprocess).flow_from_directory(
    str(test_dir), target_size=(IMG_SIZE, IMG_SIZE), batch_size=batch_size,
    class_mode="categorical", shuffle=False)
print("类别顺序:", train_gen.class_indices)
print("训练批次数:", len(train_gen), " 验证批次数:", len(val_gen))

# ---------------------------------------------------------------
# 3. 迁移学习：冻结 MobileNetV2，只训练分类头
# ---------------------------------------------------------------
title("2. 冻结预训练网络，只训练分类头")
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False
print("MobileNetV2 层数:", len(base.layers))
print("可训练参数（基座）:", sum([np.prod(w.shape) for w in base.trainable_weights]))

model = tf.keras.Sequential([
    base,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(5, activation="softmax"),
], name="transfer_model")
model.summary()

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])

h1 = model.fit(train_gen, validation_data=val_gen, epochs=8, verbose=0)
for i in range(8):
    print(f"epoch {i}: loss = {h1.history['loss'][i]:.4f}  "
          f"acc = {h1.history['accuracy'][i]:.4f}  "
          f"val_acc = {h1.history['val_accuracy'][i]:.4f}")
loss_frozen, acc_frozen = model.evaluate(val_gen, verbose=0)
print("冻结训练后测试准确率:", round(acc_frozen, 4))

# ---------------------------------------------------------------
# 4. 微调：解冻最后一部分层
# ---------------------------------------------------------------
title("3. 微调最后 30 层")
base.trainable = True
fine_tune_from = len(base.layers) - 30
for layer in base.layers[:fine_tune_from]:
    layer.trainable = False
# BatchNormalization 层保持冻结，避免小批量数据打乱统计量
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
print("解冻层数:", sum(1 for l in base.layers if l.trainable))

model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_gen, validation_data=val_gen, epochs=4, verbose=0)
for i in range(4):
    print(f"finetune epoch {i}: loss = {h2.history['loss'][i]:.4f}  "
          f"acc = {h2.history['accuracy'][i]:.4f}  "
          f"val_acc = {h2.history['val_accuracy'][i]:.4f}")
loss_ft, acc_ft = model.evaluate(val_gen, verbose=0)
print("微调后测试准确率:", round(acc_ft, 4))
print(f"提升: {(acc_ft - acc_frozen) * 100:.2f} 个百分点")

model.save(str(DATA / "transfer_model.h5"))
print("模型已保存:", DATA / "transfer_model.h5")

# ---------------------------------------------------------------
# 5. 可视化
# ---------------------------------------------------------------
acc = h1.history["accuracy"] + h2.history["accuracy"]
val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
loss = h1.history["loss"] + h2.history["loss"]
val_loss = h1.history["val_loss"] + h2.history["val_loss"]
split_at = len(h1.history["accuracy"]) - 0.5

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
axes[0].plot(acc, label="训练")
axes[0].plot(val_acc, label="验证")
axes[0].axvline(split_at, ls="--", color="gray", lw=1)
axes[0].text(split_at + 0.15, 0.55, "开始微调", fontsize=8, color="gray")
axes[0].set_title("准确率")
axes[0].set_xlabel("epoch")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.25)
axes[1].plot(loss, label="训练")
axes[1].plot(val_loss, label="验证")
axes[1].axvline(split_at, ls="--", color="gray", lw=1)
axes[1].set_title("损失")
axes[1].set_xlabel("epoch")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "transfer_curves.png", bbox_inches="tight")

# 样本与预测：每个类别挑 2 张
picked = []
for c, folder in enumerate(CLASS_FOLDERS):
    for p in sorted((test_dir / folder).glob("*.jpg"))[:2]:
        picked.append((str(p), c))
display = np.stack([
    np.array(Image.open(p).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC))
    for p, _ in picked]).astype("float32")
labels = np.array([c for _, c in picked])
probs = model.predict(preprocess(display.copy()), verbose=0)

fig, axes = plt.subplots(2, 5, figsize=(12, 5.0))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(display[i].astype("uint8"))
    true_id = int(labels[i])
    pred_id = int(np.argmax(probs[i]))
    ok = true_id == pred_id
    ax.set_title(f"真: {CLASS_NAMES[true_id]}  预: {CLASS_NAMES[pred_id]}\n"
                 f"置信度 {probs[i][pred_id]:.2f}",
                 fontsize=8, color="#1a7f37" if ok else "#c15415")
    ax.axis("off")
fig.suptitle("迁移学习模型在测试图片上的判断")
fig.tight_layout()
fig.savefig(FIG / "transfer_predictions.png", bbox_inches="tight")

print("已保存图像: transfer_curves.png / transfer_predictions.png")
print("\n实验 09 运行完毕。")
