"""
最小二乘 → 神经网络拟合 → SGD：同一条直线，三种下山方式
========================================================

你刚学过：
1. 最小二乘：正规方程一步算出最优 (w*, b*)
2. 神经网络：用 Adam / SGD 迭代逼近同一答案

这里揭开 optimizer.step() 的面纱——梯度下降到底怎么走：
- Batch GD：每步用全部样本算梯度 → 轨迹平滑，直奔谷底
- SGD：每步随机抽 1 个样本算梯度 → 轨迹抖动，但仍朝谷底走

三个面板同步动画：
  左 —— 拟合直线怎么一点点转到正确角度（Batch vs SGD）
  中 —— loss 等高线 + 两条参数轨迹 + 正规方程星标（真正的谷底）
  右 —— loss 随步数下降（看清 SGD 的噪声 vs Batch 的平滑）

运行: python sgd_vs_batch_gd.py
依赖: torch numpy matplotlib
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# Prefer Chinese-capable fonts when available (Cloud / Linux / macOS)
plt.rcParams["font.sans-serif"] = [
    "WenQuanYi Micro Hei",
    "Droid Sans Fallback",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

torch.manual_seed(0)
np.random.seed(0)

# ---------------------------------------------------------------
# 1. 同一批数据：y = 2x + 1 + 噪声（和最小二乘 / NN 拟合例子一致）
# ---------------------------------------------------------------
N = 40
x = torch.linspace(-3, 3, N).unsqueeze(1)
y = 2 * x + 1 + torch.randn(N, 1) * 0.6
xn, yn = x.numpy().ravel(), y.numpy().ravel()

# ---------------------------------------------------------------
# 2. 正规方程：最小二乘一步到位的答案（真正的谷底）
#    theta = (X^T X)^{-1} X^T y
# ---------------------------------------------------------------
X_b = np.c_[np.ones(N), xn]
theta_best = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ yn  # [b*, w*]
b_star, w_star = float(theta_best[0]), float(theta_best[1])

# ---------------------------------------------------------------
# 3. 预计算 loss 等高线：L(w, b) = mean((w*x + b - y)^2)
# ---------------------------------------------------------------
ws = np.linspace(-1.5, 4.5, 120)
bs = np.linspace(-2.5, 4.5, 120)
WW, BB = np.meshgrid(ws, bs)
LOSS = np.mean((WW[..., None] * xn + BB[..., None] - yn) ** 2, axis=-1)


def mse(w, b, x_batch, y_batch):
    pred = w * x_batch + b
    return ((pred - y_batch) ** 2).mean()


def grad_wb(w, b, x_batch, y_batch):
    """手写梯度，让读者看见 w := w - lr * ∂L/∂w 这一步。"""
    pred = w * x_batch + b
    err = pred - y_batch
    # ∂L/∂w = 2 * mean(err * x),  ∂L/∂b = 2 * mean(err)
    gw = 2.0 * (err * x_batch).mean()
    gb = 2.0 * err.mean()
    return gw, gb


# ---------------------------------------------------------------
# 4. 两条下山路径：同一起点、同一学习率，差别只在"用多少数据算梯度"
# ---------------------------------------------------------------
STEPS = 80
LR = 0.05
START_W, START_B = -1.0, -1.5

# Batch GD：每步用全部 N 个样本
w_batch, b_batch = START_W, START_B
traj_batch = [(w_batch, b_batch)]
loss_batch = [mse(w_batch, b_batch, xn, yn)]

# SGD：每步随机抽 1 个样本（这才是 Stochastic 的含义）
w_sgd, b_sgd = START_W, START_B
traj_sgd = [(w_sgd, b_sgd)]
loss_sgd = [mse(w_sgd, b_sgd, xn, yn)]  # 记录全量 loss，方便公平对比
sgd_indices = np.random.randint(0, N, size=STEPS)

for t in range(STEPS):
    # --- Batch ---
    gw, gb = grad_wb(w_batch, b_batch, xn, yn)
    w_batch -= LR * gw
    b_batch -= LR * gb
    traj_batch.append((w_batch, b_batch))
    loss_batch.append(mse(w_batch, b_batch, xn, yn))

    # --- SGD（单样本）---
    i = sgd_indices[t]
    gw, gb = grad_wb(w_sgd, b_sgd, xn[i : i + 1], yn[i : i + 1])
    w_sgd -= LR * gw
    b_sgd -= LR * gb
    traj_sgd.append((w_sgd, b_sgd))
    loss_sgd.append(mse(w_sgd, b_sgd, xn, yn))

traj_batch = np.array(traj_batch)
traj_sgd = np.array(traj_sgd)

# ---------------------------------------------------------------
# 5. 三面板动画
# ---------------------------------------------------------------
fig, (axL, axM, axR) = plt.subplots(1, 3, figsize=(16, 5.2))
xs_line = np.linspace(-3.2, 3.2, 50)


def update(frame):
    wb, bb = traj_batch[frame]
    ws_, bs_ = traj_sgd[frame]

    # ---- 左：数据 + 当前拟合直线 ----
    axL.clear()
    axL.scatter(xn, yn, s=22, c="#4C72B0", label="data", zorder=2)
    axL.plot(xs_line, w_star * xs_line + b_star, "--", c="#2ca02c", lw=1.5,
             label=f"least squares  y={w_star:.2f}x+{b_star:.2f}")
    axL.plot(xs_line, wb * xs_line + bb, c="#d62728", lw=2.2,
             label=f"Batch GD  y={wb:.2f}x+{bb:.2f}")
    axL.plot(xs_line, ws_ * xs_line + bs_, c="#ff7f0e", lw=2.2,
             label=f"SGD  y={ws_:.2f}x+{bs_:.2f}")
    axL.set_xlim(-3.3, 3.3)
    axL.set_ylim(-9, 10)
    axL.set_xlabel("x")
    axL.set_ylabel("y")
    axL.set_title(f"Fitting line  step={frame}")
    axL.legend(loc="upper left", fontsize=8)

    # ---- 中：loss 地形 + 两条下山轨迹 ----
    axM.clear()
    axM.contourf(WW, BB, LOSS, levels=30, cmap="viridis")
    axM.plot(traj_batch[: frame + 1, 0], traj_batch[: frame + 1, 1],
             "-o", c="white", ms=3, lw=1.4, label="Batch GD")
    axM.plot(traj_sgd[: frame + 1, 0], traj_sgd[: frame + 1, 1],
             "-o", c="#ff7f0e", ms=3, lw=1.4, label="SGD (1 sample)")
    axM.scatter([wb], [bb], c="white", s=70, zorder=5, edgecolors="k")
    axM.scatter([ws_], [bs_], c="#ff7f0e", s=70, zorder=5, edgecolors="k")
    axM.scatter([w_star], [b_star], marker="*", c="yellow", s=220, zorder=6,
                edgecolors="k", label="Normal Eq. (w*, b*)")
    axM.set_xlabel("w (slope)")
    axM.set_ylabel("b (intercept)")
    axM.set_title("Same MSE bowl — two ways downhill")
    axM.legend(loc="upper right", fontsize=8)

    # ---- 右：loss 曲线 ----
    axR.clear()
    axR.plot(loss_batch[: frame + 1], c="#d62728", lw=2, label="Batch GD")
    axR.plot(loss_sgd[: frame + 1], c="#ff7f0e", lw=2, label="SGD")
    axR.set_xlim(0, STEPS)
    axR.set_ylim(0, max(loss_batch[0], loss_sgd[0]) * 1.05)
    axR.set_xlabel("step")
    axR.set_ylabel("full-batch MSE")
    axR.set_title("Loss: smooth vs noisy")
    axR.legend(loc="upper right", fontsize=9)
    axR.grid(True, alpha=0.3)


anim = FuncAnimation(fig, update, frames=STEPS + 1, interval=80, repeat=False)
plt.tight_layout()

# 静态末帧图 + gif，方便 README 嵌入
update(STEPS)
fig.savefig("sgd_vs_batch_gd.png", dpi=120, bbox_inches="tight")
print("Saved sgd_vs_batch_gd.png")

anim.save("sgd_vs_batch_gd.gif", writer=PillowWriter(fps=12))
print("Saved sgd_vs_batch_gd.gif")

# 打印最终结果，对照正规方程
print(f"Normal Equation: w*={w_star:.4f}, b*={b_star:.4f}")
print(f"Batch GD final:  w={traj_batch[-1, 0]:.4f}, b={traj_batch[-1, 1]:.4f}")
print(f"SGD final:       w={traj_sgd[-1, 0]:.4f}, b={traj_sgd[-1, 1]:.4f}")

plt.show()
