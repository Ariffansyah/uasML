"""Slide figure presentasi/img/toys.png: scatter + contour of q, the KDE that H (cross entropy) is computed from.
Usage: python plot_toys.py presentasi/img/toys.png   (needs runs/<toy>/ from train.py)"""
import json, sys
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import data, sgm

INK, BLUE, BG = "#15181E", "#2A78D6", "#FBFBF8"
ROWS = [("Data asli", "Ground truth"), ("Label ODE", "Labeled training data"), ("Sampel generator", "Generated samples")]
N = 1000

torch.manual_seed(0)
fig, ax = plt.subplots(3, 4, figsize=(15.2, 11.4), facecolor=BG)
for c, name in enumerate(data.TOY):
    train, test = data.load(name)
    ck = torch.load(f"runs/{name}/model.pt")
    net = sgm.mlp(ck["d"], ck["hidden"], ck["layers"]); net.load_state_dict(ck["state"])
    with torch.no_grad():
        gen = net(torch.randn(len(train), 2)).numpy()
    sets = {"Ground truth": train, "Labeled training data": torch.load(f"runs/{name}/labels.pt")["x"].numpy(),
            "Generated samples": gen}
    ce = json.load(open(f"runs/{name}/metrics.json"))["cross_entropy"]
    lo, hi = train.min(0) - 0.4, train.max(0) + 0.4
    gx, gy = np.mgrid[lo[0]:hi[0]:150j, lo[1]:hi[1]:150j]
    for r, (row, key) in enumerate(ROWS):
        s, a = sets[key], ax[r, c]
        # default bandwidth, same KDE as train.cross_entropy, so the curves are exactly the q in H
        q = gaussian_kde(s.T)(np.c_[gx.ravel(), gy.ravel()].T).reshape(gx.shape)
        a.scatter(*s[:N].T, s=5, c=INK, alpha=0.7, lw=0)
        a.contour(gx, gy, q, levels=np.linspace(q.max() * 0.15, q.max() * 0.85, 4), colors=BLUE, linewidths=1.3)
        a.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[], aspect="equal", facecolor=BG)
        for sp in a.spines.values(): sp.set_color("#999")
        a.set_xlabel(f"CE = {ce[key]:.2f}", fontsize=20, color=INK)
        if r == 0: a.set_title(name, fontsize=22, color=INK)
        if c == 0: a.set_ylabel(row, fontsize=22, color=INK)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=120, facecolor=BG)
