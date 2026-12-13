#!/usr/bin/env python3
"""Use-case benchmarks across native backends:
  (1) batched FC/FCD fit of the 76-region MPR model (ES + finite-difference Adam),
  (2) reduced two-stage CT-MHSA visual search training (BPTT on the generic op tape).
Writes a structured JSON with timings, correctness parity and the final fit/training results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np

import gpulite
from gpulite.dl import vsearch as vs
from gpulite.dl.backends import available_backends, run_tape
from gpulite.fit import FcFcdProblem, fit_sync


def bench_vsearch(backend, args):
    cfg = vs.VSearchCfg(batch=args.batch)
    # warm-up / cold: first execution includes pipeline compilation
    warm_cfg = vs.VSearchCfg(n_loc=8, d=16, heads=2, dk=8, T=3, batch=16)
    t0 = time.perf_counter()
    run_tape(vs.build_train_tape(warm_cfg, 2, 2, 1e-3, seed=0), backend)
    cold = time.perf_counter() - t0

    t0 = time.perf_counter()
    res = vs.train_two_stage(lambda t: run_tape(t, backend), cfg, args.n1, args.n2, seed=args.seed, n_eval=args.n_eval)
    wall = time.perf_counter() - t0
    s1, s2 = res["stages"]
    exec_s = s1["timings"]["gpu_exec_map_s"] + s2["timings"]["gpu_exec_map_s"] + res["eval_timings"]["gpu_exec_map_s"]
    return {
        "backend": backend, "cold_first_call_s": cold, "wall_s": wall, "exec_s": exec_s,
        "iters_per_s": (args.n1 + args.n2) / max(1e-9, s1["timings"]["gpu_exec_map_s"] + s2["timings"]["gpu_exec_map_s"]),
        "n_cmds_stage1": s1["n_cmds"], "n_cmds_stage2": s2["n_cmds"],
        "loss1": [float(s1["loss"][:10].mean()), float(s1["loss"][-10:].mean())],
        "loss2": [float(s2["loss"][:10].mean()), float(s2["loss"][-10:].mean())],
        "eval": res["eval"], "loss_curve_stage1": s1["loss"].tolist(), "loss_curve_stage2": s2["loss"].tolist(),
        "_params": res["params"], "_logits": res["logits_eval"],
    }


def bench_fit(backend, args, problem):
    # warm-up (pipeline compile / first dispatch) on a small batch
    th = np.tile(problem.truth[None, :], (4, 1))
    t0 = time.perf_counter()
    gpulite.sweep_sync(problem.spec(th), device=backend)
    cold = time.perf_counter() - t0
    out = {"backend": backend, "cold_first_call_s": cold}
    res = gpulite.sweep_sync(problem.spec(np.array([problem.truth, [4.8, -4.6], [5.2, -4.6], [3.0, -4.6]])), device=backend)
    out["loss_probe"] = problem.loss_from_traces(res["traces"]).tolist()
    for method, kw in (("es", dict(gens=args.gens, pop=args.pop, seed=args.seed)),
                       ("fd_adam", dict(steps=args.steps, starts=args.starts, seed=args.seed))):
        r = fit_sync(problem, backend, "es" if method == "es" else "fd", **kw)
        r["theta_error"] = (np.abs(np.asarray(r["best_theta"]) - problem.truth)).tolist()
        r["sims_per_s"] = r["timing"]["rows"] / max(1e-9, r["timing"]["sim_s"])
        out[method] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/usecases.json")
    ap.add_argument("--backends", default="auto")
    ap.add_argument("--n1", type=int, default=200)
    ap.add_argument("--n2", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--starts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip-fit", action="store_true")
    ap.add_argument("--skip-vsearch", action="store_true")
    args = ap.parse_args()

    backends = available_backends() if args.backends == "auto" else args.backends.split(",")
    devs = gpulite.available_devices()
    # software rasterisers are only meaningful as correctness checks; keep them but label them
    print("backends:", backends, flush=True)
    problem = FcFcdProblem()
    report = {"env": {"platform": platform.platform(), "machine": platform.machine(),
                      "build_arch": gpulite.build_arch()},
              "devices": devs, "args": vars(args),
              "fit_problem": {"truth": problem.truth.tolist(), "n_steps": problem.n_steps,
                              "n_rep": problem.n_rep, "target_mean_fc": problem.target_mean_fc},
              "vsearch": {}, "fit": {}, "parity": {}}
    vs_raw = {}
    for b in backends:
        if not args.skip_vsearch:
            print(f"\n=== vsearch {b} ===", flush=True)
            r = bench_vsearch(b, args)
            vs_raw[b] = r
            print(f"  wall={r['wall_s']:.2f}s exec={r['exec_s']:.2f}s it/s={r['iters_per_s']:.1f} "
                  f"loss2 {r['loss2'][0]:.3f}->{r['loss2'][1]:.3f} acc={r['eval']['acc']:.3f} "
                  f"feat={r['eval']['acc_feature']:.3f} conj={r['eval']['acc_conj']:.3f}", flush=True)
            report["vsearch"][b] = {k: v for k, v in r.items() if not k.startswith("_")}
        if not args.skip_fit:
            print(f"\n=== fc/fcd fit {b} ===", flush=True)
            r = bench_fit(b, args, problem)
            report["fit"][b] = r
            for m in ("es", "fd_adam"):
                print(f"  {m:8s} wall={r[m]['wall_s']:.2f}s sim={r[m]['timing']['sim_s']:.2f}s feat={r[m]['timing']['feat_s']:.2f}s "
                      f"loss={r[m]['best_loss']:.3f} theta={np.round(r[m]['best_theta'], 3).tolist()}", flush=True)

    # correctness parity vs numpy/native CPU
    if "cpu" in backends:
        for b in backends:
            if b == "cpu":
                continue
            p = {}
            if b in vs_raw and "cpu" in vs_raw:
                p["vsearch_params_max_abs_diff"] = float(np.max(np.abs(vs_raw[b]["_params"] - vs_raw["cpu"]["_params"])))
                p["vsearch_logits_max_abs_diff"] = float(np.max(np.abs(vs_raw[b]["_logits"] - vs_raw["cpu"]["_logits"])))
                p["vsearch_acc_diff"] = vs_raw[b]["eval"]["acc"] - vs_raw["cpu"]["eval"]["acc"]
                p["vsearch_loss_curve_max_abs_diff"] = float(np.max(np.abs(
                    np.asarray(vs_raw[b]["loss_curve_stage2"]) - np.asarray(vs_raw["cpu"]["loss_curve_stage2"]))))
            if b in report["fit"] and "cpu" in report["fit"]:
                p["fit_probe_loss_max_abs_diff"] = float(np.max(np.abs(
                    np.asarray(report["fit"][b]["loss_probe"]) - np.asarray(report["fit"]["cpu"]["loss_probe"]))))
            report["parity"][b] = p
            print("parity", b, p, flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
