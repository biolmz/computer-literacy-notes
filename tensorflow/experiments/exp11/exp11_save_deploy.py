# -*- coding: utf-8 -*-
"""
实验 11  保存、导出与部署
运行环境：conda activate TF2.1
运行方式：python exp11_save_deploy.py
"""
import os
import time
import shutil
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


def dir_size(path):
    p = Path(path)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


# ---------------------------------------------------------------
# 1. 载入实验 08 训练好的模型
# ---------------------------------------------------------------
title("1. 载入模型")
src = ROOT.parent / "exp08" / "data" / "fashion_cnn.h5"
if not src.exists():
    raise SystemExit("找不到 exp08/data/fashion_cnn.h5，请先运行实验 08。")
model = tf.keras.models.load_model(str(src))
model.summary()

data = np.load(ROOT.parent / "exp06" / "data" / "fashion_subset.npz")
x_test = (data["x_test"].astype("float32") / 255.0)[..., None]
y_test = data["y_test"]
sample = x_test[:16]
print("样例输入:", sample.shape)

# ---------------------------------------------------------------
# 2. 两种保存格式
# ---------------------------------------------------------------
title("2. 两种保存格式")
h5_path = DATA / "model.h5"
sm_path = DATA / "saved_model"
model.save(str(h5_path))
model.save(str(sm_path), save_format="tf")
size_h5 = dir_size(h5_path)
size_sm = dir_size(sm_path)
print(f"HDF5 单文件      : {size_h5 / 1024:.1f} KB")
print(f"SavedModel 目录  : {size_sm / 1024:.1f} KB")
print("SavedModel 目录内容:", [p.name for p in sm_path.iterdir()])

# ---------------------------------------------------------------
# 3. 重新加载并验证结果一致
# ---------------------------------------------------------------
title("3. 加载并验证")
p_orig = model.predict(sample, verbose=0)

m_h5 = tf.keras.models.load_model(str(h5_path))
p_h5 = m_h5.predict(sample, verbose=0)

m_sm = tf.keras.models.load_model(str(sm_path))
p_sm = m_sm.predict(sample, verbose=0)

print("H5 与原始模型最大差异      :", float(np.abs(p_orig - p_h5).max()))
print("SavedModel 与原始模型最大差异:", float(np.abs(p_orig - p_sm).max()))

# 直接以“推理函数”的方式调用 SavedModel
loaded_sm = tf.saved_model.load(str(sm_path))
infer = loaded_sm.signatures["serving_default"]
print("serving_default 输入:", infer.structured_input_signature)
out = infer(tf.constant(sample))
print("serving_default 输出键:", list(out.keys()))
p_sig = out["dense_1"].numpy() if "dense_1" in out else list(out.values())[0].numpy()
print("签名推理与 Keras 预测最大差异:", float(np.abs(p_sig - p_orig).max()))

# ---------------------------------------------------------------
# 4. 导出 TFLite
# ---------------------------------------------------------------
title("4. 导出 TFLite")
converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_path))
tflite_float = converter.convert()
float_path = DATA / "model_float.tflite"
float_path.write_bytes(tflite_float)
print(f"float32 TFLite 大小: {len(tflite_float) / 1024:.1f} KB")

converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_path))
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant = converter.convert()
quant_path = DATA / "model_quant.tflite"
quant_path.write_bytes(tflite_quant)
print(f"动态范围量化 TFLite 大小: {len(tflite_quant) / 1024:.1f} KB "
      f"(压缩到 {len(tflite_quant) / len(tflite_float) * 100:.1f}%)")


def tflite_predict(path, x):
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    interpreter.resize_tensor_input(inp["index"], [1, 28, 28, 1])
    interpreter.allocate_tensors()
    interpreter.set_tensor(inp["index"], x[0:1].astype(np.float32))
    interpreter.invoke()
    return interpreter.get_tensor(out["index"])[0]


p_float = tflite_predict(float_path, sample)
p_quant = tflite_predict(quant_path, sample)
print("float TFLite 与 Keras 最大差异:", float(np.abs(p_float - p_orig[0]).max()))
print("量化 TFLite 与 Keras 最大差异 :", float(np.abs(p_quant - p_orig[0]).max()))
print("量化模型预测类别:", int(np.argmax(p_quant)), " 原始模型:", int(np.argmax(p_orig[0])))

# ---------------------------------------------------------------
# 5. 速度测试
# ---------------------------------------------------------------
title("5. 速度测试")


def bench_tflite(path, n=100):
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    interpreter.resize_tensor_input(inp["index"], [1, 28, 28, 1])
    interpreter.allocate_tensors()
    interpreter.set_tensor(inp["index"], sample[0:1])
    interpreter.invoke()                                  # 预热
    t0 = time.perf_counter()
    for _ in range(n):
        interpreter.set_tensor(inp["index"], sample[0:1])
        interpreter.invoke()
    return (time.perf_counter() - t0) / n * 1000


lat_float = bench_tflite(float_path)
lat_quant = bench_tflite(quant_path)
print(f"TFLite float32 单张推理: {lat_float:.3f} ms")
print(f"TFLite 量化    单张推理: {lat_quant:.3f} ms")

# Eager 与 tf.function 的差别：用大量小算子放大调度开销
N = 3000


def small_ops(x, n):
    for _ in tf.range(n):
        x = x * 1.001 + 0.001
    return x


t0 = time.perf_counter()
for _ in range(3):
    small_ops(tf.constant(0.0), N)
eager_ms = (time.perf_counter() - t0) / 3 * 1000

graph_fn = tf.function(small_ops)
graph_fn(tf.constant(0.0), N)          # 首次调用包含建图，先预热
t0 = time.perf_counter()
for _ in range(3):
    graph_fn(tf.constant(0.0), N)
graph_ms = (time.perf_counter() - t0) / 3 * 1000
print(f"Eager 执行 {N} 次小算子: {eager_ms:.1f} ms")
print(f"tf.function 图执行     : {graph_ms:.1f} ms  (加速 {eager_ms / graph_ms:.1f} 倍)")

# ---------------------------------------------------------------
# 6. 可视化
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))

ax = axes[0]
names = ["H5", "SavedModel", "TFLite\nfloat32", "TFLite\n量化"]
sizes = [size_h5 / 1024, size_sm / 1024, len(tflite_float) / 1024, len(tflite_quant) / 1024]
bars = ax.bar(names, sizes, color=["#174e8c", "#4a7fbd", "#006e7f", "#7fb3a8"])
for b, s in zip(bars, sizes):
    ax.text(b.get_x() + b.get_width() / 2, s + 3, f"{s:.0f}", ha="center", fontsize=8)
ax.set_ylabel("大小 (KB)")
ax.set_title("不同格式的模型体积")
ax.grid(alpha=0.25, axis="y")

ax = axes[1]
ax.bar(["Eager", "tf.function"], [eager_ms, graph_ms], color=["#c15415", "#174e8c"])
for i, v in enumerate([eager_ms, graph_ms]):
    ax.text(i, v + 1, f"{v:.0f} ms", ha="center", fontsize=8)
ax.set_ylabel("耗时 (ms)")
ax.set_title(f"{N} 次小算子：Eager vs 图执行")
ax.grid(alpha=0.25, axis="y")

ax = axes[2]
ax.bar(["TFLite float", "TFLite 量化"], [lat_float, lat_quant],
       color=["#006e7f", "#7fb3a8"])
for i, v in enumerate([lat_float, lat_quant]):
    ax.text(i, v + 0.01, f"{v:.2f} ms", ha="center", fontsize=8)
ax.set_ylabel("单张推理耗时 (ms)")
ax.set_title("TFLite 推理速度")
ax.set_ylim(0, max(lat_float, lat_quant) * 1.25)
ax.grid(alpha=0.25, axis="y")

fig.tight_layout()
fig.savefig(FIG / "deploy_benchmark.png", bbox_inches="tight")
print("\n已保存图像:", FIG / "deploy_benchmark.png")
print("\n实验 11 运行完毕。")
