# Diffusion-labeled supervised generative models

Implementation of Liu et al., *Diffusion-model-assisted supervised learning of generative models for density
estimation*, JMLMC 5(1):25–38, 2024, plus a Streamlit application.

| File | What |
|---|---|
| `sgm.py` | The method: training-free score (Eqs. 11–12), reverse ODE (Eq. 13), labeling + MSE training (Algorithm 1). `python sgm.py` runs a self-check. |
| `data.py` | 2D toy sets and POWER / GAS / HEPMASS / MINIBOONE with the authors' (MAF) preprocessing. |
| `train.py` | Reproduces Sec. 4: writes `runs/<name>/{labels.pt, model.pt, metrics.json, results.png}`. |
| `ablation_refs.py` | Experiment behind METODE.md §5.5: how the score's reference batch affects the generator on HEPMASS. |
| `ablation_solver.py` | Experiment behind METODE.md §5.6: Heun with 100 steps vs the paper's 500 Euler steps. |
| `compare.py` | Paper replication vs our modified version (`train.py --mod`): `runs/compare*.png`, `runs/compare.json`. |
| `plot_toys.py` | 2D figure for the slides and report (`presentasi/img/toys.png`): samples with the KDE contours behind the cross entropy. |
| `app.py` | Streamlit app: 2D playground, CSV → synthetic data with fidelity/privacy/usefulness checks, class balancing, and a table of your reproduction runs. |
| `balance_experiment.py` | Class balancing experiment (METODE.md §7.3): diffusion generator vs SMOTE, class weights, random oversampling. |
| `laporan/` | Full report (`laporan.tex` → `laporan.pdf`, UNESA cover): paper method, implementation steps, modification, plus all training figures and per-run/per-dimension tables. Rebuild: `cd laporan && latexmk -pdf laporan.tex`. |

## Setup

```sh
python3.12 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install numpy scipy pandas matplotlib scikit-learn streamlit imbalanced-learn
# UCI data (857 MB tarball from Papamakarios et al.; only the 4 files used are extracted)
curl -L -o data/data.tar.gz https://zenodo.org/records/1161203/files/data.tar.gz
tar -xzf data/data.tar.gz -C data --strip-components=1 data/power/data.npy data/gas/ethylene_CO.pickle \
    data/hepmass/1000_train.csv data/hepmass/1000_test.csv data/miniboone/data.npy
```

## Run

```sh
.venv/bin/python train.py gaussians moons spirals checkerboard     # Fig. 2, ~1 min total
.venv/bin/python train.py power gas hepmass miniboone              # Figs. 3-6 + Table 1, ~1 h on a laptop CPU
.venv/bin/python train.py power gas hepmass miniboone --mod        # modified version into runs/<name>_mod/, ~40 min
.venv/bin/python compare.py                                        # replication vs modified, ~1 min
.venv/bin/streamlit run app.py
```

`--epochs N` overrides the training length; labels are cached, so retraining the generator skips the ODE step (`--relabel` to redo it). `--eval-only` redraws metrics and figures from saved models.

## Our modification (`train.py --mod`, METODE.md §5.5–5.7)

Same score, ODE, MLP, loss and hyperparameters as the replication; two changes:

- **Heun solver, 100 steps** instead of Euler with 500: same trajectory error (0.35% vs 0.27%), 200 instead of 500 score evaluations per trajectory.
- **One shared score reference batch, only where it is needed.** The authors' per-chunk random batches make high-dimensional labels inconsistent (the same y lands on different x), and MSE then shrinks the generator's spread. `sgm.inconsistency` measures this on the training data; above 20% (HEPMASS 42%, MINIBOONE 31%; POWER 6%, GAS 3%) one batch is shared. Sharing it everywhere made POWER worse, because one batch covers only 1000 data points.

| | KL generator | Std generator | Labeling |
|---|---|---|---|
| POWER | 0.0157 → 0.0155 | 0.98 → 0.99 | 338 s → 119 s |
| GAS | 0.0061 → 0.0059 | 0.97 → 0.97 | 357 s → 115 s |
| HEPMASS | 0.1103 → **0.0429** | 0.79 → 0.87 | 385 s → 119 s |
| MINIBOONE | 0.0241 → 0.0216 | 0.89 → 0.90 | 320 s → 113 s |

The app (`sgm.synthesize`) uses the modified version. Slides for the presentation: open `presentasi/index.html` (offline; arrows/space, F fullscreen, N speaker notes); `presentasi/presentasi.pdf` is a printed copy.

## Where this differs from the paper text

- **Schedule.** α_t = 1 − 0.99t, β²_t = 0.01 + 0.99t, as in the authors' code (the paper writes α_t = 1 − t, β²_t = t, which makes b(t) blow up at t = 1 and 1/β²_t at t = 0).
- **Score weights.** Eq. (12) is computed as a softmax over log-densities. Same math, but the authors' raw `exp` underflows to 0/0 near t = 0.
- **Score batch.** 1000 random data points per chunk of trajectories, as in the authors' code (the text says N = 5000).
- **UCI generator.** Two tanh hidden layers and lr 2e-3, as in the authors' code (the text says one layer, lr 0.01). Trained with minibatch Adam (batch 1024, 100 epochs ≈ 20k steps, cosine LR) instead of their full-batch GPU loop, so it runs on a CPU.
- **Toy sets.** "Diffeqml" (torchdyn's logo dataset) is replaced by FFJORD's checkerboard; the Gaussian mixture is a ring of 6 modes, as drawn in Fig. 2.
- **Metrics.** Marginal KL is measured against the training data (the paper's protocol), with both KDEs renormalized on the evaluation grid (the authors' raw sum can go slightly negative). `metrics.json` also has `kl_gen_vs_test` against held-out test data.
- **HEPMASS is 21-D here, not 11-D.** The authors' published loader (MAF preprocessing) yields the standard 21 dimensions; the paper's "11-dimensional" and Fig. 5 can't be reproduced from their code. POWER (6), GAS (8) and MINIBOONE (43) match.
- **GAS file.** MAF's `ethylene_CO.pickle` is a Python 2 / pandas 0.x pickle; `data._maf_pickle` rebuilds it without old pandas.
