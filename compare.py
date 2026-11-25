"""Paper replication (runs/<name>/) vs our modified version (runs/<name>_mod/, train.py --mod) on the UCI sets.
   python compare.py      (after both train.py runs; ~1 min)
Writes runs/compare.png (summary), runs/compare_<name>.png (per dimension) and runs/compare.json, prints a table.
Copying ratio as in ablation_refs.py: median distance generated -> nearest training row, divided by the same
for real test rows (~1 = generated rows are no closer to the training data than new real data)."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data, sgm

ORIG, MOD, TRUTH, INK, MUTED = "#2a78d6", "#eb6834", "#52514e", "#0b0b0b", "#8a8984"
LABEL = {"orig": "Replikasi paper", "mod": "Modifikasi"}
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": TRUTH,
                     "ytick.color": TRUTH, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fbfbf8", "axes.facecolor": "#fbfbf8", "savefig.facecolor": "#fbfbf8"})


def nn_dist(a, b):
    return torch.cat([torch.cdist(c, b).min(1).values for c in a.split(256)])


def generator(run):
    ck = torch.load(f"runs/{run}/model.pt")
    net = sgm.mlp(ck["d"], ck["hidden"], ck["layers"])
    net.load_state_dict(ck["state"])
    return net


res = {}
for name in data.UCI:
    tr, te = map(torch.from_numpy, data.load(name))
    dcr_test = nn_dist(te[:2000], tr).median().item()
    torch.manual_seed(0)
    z = torch.randn(2000, tr.shape[1])
    res[name] = {}
    for v, run in (("orig", name), ("mod", name + "_mod")):
        m = json.load(open(f"runs/{run}/metrics.json"))
        with torch.no_grad():
            copy = nn_dist(generator(run)(z), tr).median().item() / dcr_test
        res[name][v] = dict(kl_label=np.mean(m["kl"]["Labeled data"]), kl_gen=np.mean(m["kl"]["Generated samples"]),
                            kl_gen_test=np.mean(m["kl_gen_vs_test"]), std_gen=np.mean(m["std"]["Generated samples"]),
                            label_sec=m["label_sec"], train_sec=m["train_sec"], copy_ratio=copy,
                            kl_dims=m["kl"]["Generated samples"], std_dims=m["std"]["Generated samples"],
                            std_truth=m["std"]["Ground truth"], steps=m["config"]["steps"])
json.dump(res, open("runs/compare.json", "w"), indent=1)

print("| Dataset | KL generator (asli → mod) | KL vs data uji | Std generator | Waktu pelabelan | Rasio penyalinan |")
print("|---|---|---|---|---|---|")
for name, r in res.items():
    o, m = r["orig"], r["mod"]
    print(f"| {name.upper()} ({len(o['kl_dims'])}-D) | {o['kl_gen']:.4f} → **{m['kl_gen']:.4f}** "
          f"| {o['kl_gen_test']:.4f} → {m['kl_gen_test']:.4f} | {o['std_gen']:.2f} → {m['std_gen']:.2f} "
          f"| {o['label_sec']:.0f} s → {m['label_sec']:.0f} s | {o['copy_ratio']:.2f} → {m['copy_ratio']:.2f} |")

# Summary: one dumbbell per dataset and metric, original -> modified
names = list(res)[::-1]
ypos = np.arange(len(names))
panels = [("kl_gen", "KL marjinal rata-rata (log)\nlebih kecil lebih baik", True, None),
          ("std_gen", "Simpangan baku generator\ntarget = 1", False, 1.0),
          ("label_sec", "Waktu pelabelan ODE (detik)\nCPU laptop", False, None)]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, (key, title, log, target) in zip(ax, panels):
    o, m = [res[n]["orig"][key] for n in names], [res[n]["mod"][key] for n in names]
    a.hlines(ypos, o, m, color=MUTED, lw=2, zorder=1)
    a.scatter(o, ypos, s=80, c=ORIG, label=LABEL["orig"], zorder=2, edgecolors="#fbfbf8", linewidths=2)
    a.scatter(m, ypos, s=80, c=MOD, label=LABEL["mod"], zorder=3, edgecolors="#fbfbf8", linewidths=2)
    if target: a.axvline(target, color=TRUTH, ls="--", lw=1)
    if log: a.set_xscale("log")
    a.set_title(title, fontsize=13, color=INK, loc="left")
    a.grid(axis="x", alpha=0.25)
    a.tick_params(axis="y", length=0)
ax[1].set_xlim(0.7, 1.05)
ax[0].set_yticks(ypos, [f"{n.upper()} ({len(res[n]['orig']['kl_dims'])}-D)" for n in names])
ax[0].legend(loc="upper right", fontsize=11, frameon=False)
fig.tight_layout()
fig.savefig("runs/compare.png", dpi=150)
plt.close(fig)

# Per dimension: marginal KL and std, original vs modified
for name, r in res.items():
    dims = np.arange(1, len(r["orig"]["kl_dims"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for v, c in (("orig", ORIG), ("mod", MOD)):
        ax[0].plot(dims, r[v]["kl_dims"], "o-", c=c, lw=2, ms=5, label=LABEL[v])
        ax[1].plot(dims, r[v]["std_dims"], "o-", c=c, lw=2, ms=5, label=LABEL[v])
    ax[1].plot(dims, r["orig"]["std_truth"], "--", c=TRUTH, lw=1.5, label="Data asli")
    ax[0].set_title(f"{name.upper()}: KL marjinal per dimensi (lebih kecil lebih baik)", fontsize=13, loc="left")
    ax[1].set_title(f"{name.upper()}: simpangan baku per dimensi (target = data asli)", fontsize=13, loc="left")
    for a in ax:
        a.set_xlabel("dimensi")
        a.grid(alpha=0.25)
    fig.legend(*ax[1].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=12, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"runs/compare_{name}.png", dpi=150)
    plt.close(fig)
