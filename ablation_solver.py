"""Experiment behind METODE.md section 5.6: can a 2nd-order solver (Heun) replace the paper's 500 Euler steps?
   python ablation_solver.py [power hepmass ...]      (~2 min on a laptop CPU)

Same y and the same reference batch for every solver, so the ODE is one deterministic map and the only difference is
the integration error. Reference solution: Heun with 1000 steps. Reports time, median relative error vs the reference,
and the labels' mean marginal KL to the training data."""
import sys, time
import numpy as np
import torch
import data, sgm, train

torch.manual_seed(0)
for name in sys.argv[1:] or ["power", "hepmass"]:
    tr, _ = data.load(name)
    x = torch.from_numpy(tr)
    ref = x[torch.randperm(len(x))[:1000]]
    y = torch.randn(3000, x.shape[1])
    fine = sgm.ode(y, ref, 1000, heun=True)
    for heun, steps in ((False, 500), (False, 100), (True, 50), (True, 100), (True, 250)):
        t0 = time.time()
        z = sgm.ode(y, ref, steps, heun=heun)
        sec = time.time() - t0
        err = ((z - fine).norm(dim=1) / fine.norm(dim=1)).median().item()
        print(f"{name:9s} {'heun' if heun else 'euler':5s} {steps:3d} steps ({steps * (2 if heun else 1):3d} score evals): "
              f"{sec:4.1f}s | median rel. error {100 * err:.2f}% | label KL {np.mean(train.marginal_kl(tr, z.numpy())):.4f}",
              flush=True)
