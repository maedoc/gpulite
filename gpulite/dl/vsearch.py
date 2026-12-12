"""Reduced two-stage CT-MHSA visual search (feature vs conjunction search).

Stage 1 (passive babbling): teacher-forced fixation scanpaths; the network is
trained to report, at every fixation, whether the fixated item is the cued
target (hit/miss) and, at the end, the target location (or "absent").
Stage 2 (active search): soft differentiable fixations chosen by a policy
(cue-feature similarity + recurrent context + learned null bias) and trained
end-to-end by BPTT on the report loss.

Core (shared by both stages): peripheral/foveal feature embedding, fast-weight
(delta-rule) multi-head associative memory, LayerNorm + GELU FFN recurrence.
Everything is expressed through the generic op tape (gpulite.dl.tape), so the
identical command stream runs on numpy, WGSL (Vulkan/wgpu/WebGPU) and CUDA.

This is a *reduced* model relative to tvb-root PR #820 (no CNN fovea, no
variational connectome, no RL/hazard-RT/BOLD terms): it keeps the two-stage
structure, fast-weight memory and BPTT so the compute pattern is representative.
"""

from __future__ import annotations

import math

import numpy as np

from .tape import Graph

D_IN = 8  # one-hot colour(4) + one-hot shape(4)


class VSearchCfg:
    def __init__(self, n_loc=16, d=32, heads=2, dk=16, T=4, batch=64, periph_sigma=0.5,
                 decay=0.95, beta=0.5, gamma=6.0, null_bias=5.0):
        self.n_loc, self.d, self.H, self.dk, self.T = n_loc, d, heads, dk, T
        self.batch, self.periph_sigma, self.decay, self.beta = batch, periph_sigma, decay, beta
        self.gamma, self.null_bias = gamma, null_bias
        self.dv = dk


# ---------------------------------------------------------------- task ----
def make_trials(cfg: VSearchCfg, n, rng, conj_frac=0.5, absent_frac=0.25, forced_scanpath=False):
    """Trials with L real locations + 1 null slot (index L). Arrays are (n, L+1, ...)."""
    L, S = cfg.n_loc, cfg.n_loc + 1
    fine = np.zeros((n, S, D_IN), np.float32)
    cue = np.zeros((n, D_IN), np.float32)
    label = np.zeros(n, np.float32)
    kind = (rng.random(n) < conj_frac).astype(np.int32)  # 1 = conjunction search
    P = np.zeros((n, cfg.T, S), np.float32)
    hit = np.zeros((n, cfg.T), np.float32)
    for i in range(n):
        tc, ts = rng.integers(4), rng.integers(4)
        types = np.zeros((L, 2), np.int64)
        if kind[i] == 0:  # feature search: colour pop-out
            types[:, 0] = (tc + 1 + rng.integers(3)) % 4
            types[:, 1] = rng.integers(0, 4, L)
        else:  # conjunction: distractors share exactly one feature with the target
            half = rng.random(L) < 0.5
            oc = (tc + 1 + rng.integers(3, size=L)) % 4
            os_ = (ts + 1 + rng.integers(3, size=L)) % 4
            types[:, 0] = np.where(half, tc, oc)
            types[:, 1] = np.where(half, os_, ts)
        absent = rng.random() < absent_frac
        tl = int(rng.integers(L))
        if absent:
            label[i] = L
        else:
            types[tl] = (tc, ts)
            label[i] = tl
        fine[i, np.arange(L), types[:, 0]] = 1.0
        fine[i, np.arange(L), 4 + types[:, 1]] = 1.0
        cue[i, tc] = 1.0
        cue[i, 4 + ts] = 1.0
        if forced_scanpath:
            path = rng.permutation(L)[: cfg.T]
            if (not absent) and rng.random() < 0.5 and tl not in path:
                path[rng.integers(cfg.T)] = tl
            P[i, np.arange(cfg.T), path] = 1.0
            hit[i] = (path == label[i]).astype(np.float32) if not absent else 0.0
    per = fine + cfg.periph_sigma * rng.standard_normal(fine.shape).astype(np.float32)
    per[:, L, :] = 0.0
    fine[:, L, :] = 0.0
    return dict(per=per, fine=fine, cue=cue, label=label, P=P, hit=hit, kind=kind)


def _blk(tr):
    return {"per": tr["per"], "fine": tr["fine"], "cue": tr["cue"], "label": tr["label"],
            "P": tr["P"].transpose(1, 0, 2), "hit": tr["hit"].T}


# --------------------------------------------------------------- model ----
def init_params(g: Graph, cfg: VSearchCfg, rng):
    d, L, H, dk = cfg.d, cfg.n_loc, cfg.H, cfg.dk
    S = L + 1

    def w(name, shape, fan_in, gain=1.0):
        return g.param(name, shape, gain * rng.standard_normal(shape).astype(np.float32) / math.sqrt(fan_in))

    def ln(name):
        return g.param(name + ".g", (d,), np.ones(d, np.float32)), g.param(name + ".b", (d,), np.zeros(d, np.float32))

    p = {}
    p["Wp"] = w("Wp", (D_IN, d), D_IN)  # shared periphery / fovea / cue feature embedding
    p["PosE"] = w("PosE", (S, d), 2)
    p["lnE"] = ln("lnE")
    p["lnX"] = ln("lnX")
    p["Wc"] = w("Wc", (D_IN, d), D_IN)
    p["bc"] = g.param("bc", (d,), np.zeros(d, np.float32))
    p["lnH0"] = ln("lnH0")
    nb = np.zeros(S, np.float32)
    nb[L] = cfg.null_bias
    p["nb"] = g.param("nb", (S,), nb)
    p["Wg"] = w("Wg", (d, d), d, 0.3)
    p["Wq"] = w("Wq", (d, H * dk), d)
    p["Wk"] = w("Wk", (d, H * dk), d)
    p["Wv"] = w("Wv", (d, H * dk), d)
    p["Wo"] = w("Wo", (H * dk, d), H * dk)
    p["lnA"] = ln("lnA")
    p["W1"] = w("W1", (d, 2 * d), d)
    p["b1"] = g.param("b1", (2 * d,), np.zeros(2 * d, np.float32))
    p["W2"] = w("W2", (2 * d, d), 2 * d)
    p["b2"] = g.param("b2", (d,), np.zeros(d, np.float32))
    p["lnB"] = ln("lnB")
    p["Wa"] = w("Wa", (d, d), d)
    p["Out"] = w("Out", (S, d), d * 2.0)
    p["Wh"] = w("Wh", (d, 2), d)
    p["bh"] = g.param("bh", (2,), np.zeros(2, np.float32))
    return p


def build_graph(cfg: VSearchCfg, rng, stage: int, backward=True, B=None):
    """Return (graph, logits, total_loss, params). stage 1 = forced, 2 = policy."""
    B = B or cfg.batch
    d, L, H, dk, T = cfg.d, cfg.n_loc, cfg.H, cfg.dk, cfg.T
    S = L + 1
    g = Graph()
    p = init_params(g, cfg, rng)
    g.seal()
    per = g.data("per", (B * S, D_IN))
    fine = g.data("fine", (B, S, D_IN))
    cue = g.data("cue", (B, D_IN))
    label = g.data("label", (B,))
    forced = g.data("P", (T, B, S))
    hit = g.data("hit", (T, B))

    e = g.linear(per, p["Wp"])                      # feature embedding of periphery items
    E = g.layernorm(g.add(e, p["PosE"]), *p["lnE"])  # periphery tokens with position
    cue_e = g.linear(cue, p["Wp"])                  # cue in the same embedding space
    h = g.layernorm(g.linear(cue, p["Wc"], p["bc"]), *p["lnH0"])
    M = g.tensor((B * H, dk, dk), "M0")
    g.zero(M.off, M.size)
    pbar = None
    step_losses = []
    for t in range(T):
        if stage == 1:
            pt = g.view(forced, t * B * S, (B, S))
        else:
            lg1 = g.matmul(cue_e, e, 1, S, d, batch=B, tB=True)
            lg1.shape = (B, S)
            lg2 = g.matmul(g.linear(h, p["Wg"]), E, 1, S, d, batch=B, tB=True, alpha=1.0 / math.sqrt(d))
            lg2.shape = (B, S)
            lg = g.add(g.add(lg1, lg2), p["nb"])
            pt = g.softmax(lg)
            pbar = pt if pbar is None else g.add(pbar, pt)
        fp = g.matmul(pt, fine, 1, D_IN, S, batch=B)
        fp.shape = (B, D_IN)
        pos = g.matmul(pt, p["PosE"], B, d, S)
        pos.shape = (B, d)
        x = g.layernorm(g.add(g.linear(fp, p["Wp"]), pos), *p["lnX"])
        k = g.linear(x, p["Wk"])
        v = g.linear(x, p["Wv"])
        q = g.linear(h, p["Wq"])
        pred = g.matmul(M, k, dk, 1, dk, batch=B * H)
        err = g.add(v, pred, alpha=-1.0)
        Mn = g.scale(M, cfg.decay)
        g.matmul_acc(Mn, err, k, dk, dk, 1, batch=B * H, tB=True, alpha=cfg.beta)
        M = Mn
        r = g.matmul(M, q, dk, 1, dk, batch=B * H)
        r.shape = (B, H * dk)
        u = g.add(h, g.linear(r, p["Wo"]))
        h = g.layernorm(u, *p["lnA"])
        z = g.linear(g.act(g.linear(h, p["W1"], p["b1"]), "gelu"), p["W2"], p["b2"])
        h = g.layernorm(g.add(h, z), *p["lnB"])
        if stage == 1:
            hl = g.linear(h, p["Wh"], p["bh"])
            hl_lab = g.view(hit, t * B, (B,))
            step_losses.append(g.xent(hl, hl_lab, f"hit{t}", weight=0.5 / T))
    s = g.linear(h, p["Wa"])
    logits = g.matmul(s, p["Out"], B, S, d, tB=True)
    logits.shape = (B, S)
    if stage == 2:
        logits = g.add(logits, pbar, alpha=cfg.gamma / T)
    total = g.xent(logits, label, "loss")
    for sl in step_losses:
        total = g.add(total, sl)
    if backward:
        g.backward()
    return g, logits, total, p


def sched_cosine(lr, n, warm=10):
    def f(k):
        if k < warm:
            return lr * (k + 1) / warm
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (k - warm) / max(1, n - warm))))
    return f


def make_blocks(cfg, n_iter, rng, stage):
    return [_blk(make_trials(cfg, cfg.batch, rng, forced_scanpath=(stage == 1))) for _ in range(n_iter)]


def build_train_tape(cfg, stage, n_iter, lr, seed, params0=None, wd=0.0):
    g, logits, loss, p = build_graph(cfg, np.random.default_rng(1234), stage)
    g.log_loss(loss)
    g.adam(sched_cosine(lr, n_iter), wd=wd)
    tape = g.build(make_blocks(cfg, n_iter, np.random.default_rng(seed), stage), n_iter)
    if params0 is not None:
        tape.sim_init[: params0.size] = params0
    tape.meta["graph"] = g
    return tape


def build_eval_tape(cfg, params, n_eval, seed, stage=2):
    g, logits, loss, p = build_graph(cfg, np.random.default_rng(1234), stage, backward=False, B=n_eval)
    tr = make_trials(cfg, n_eval, np.random.default_rng(seed), forced_scanpath=(stage == 1))
    tape = g.build([_blk(tr)], 1, final_out=logits, store_params=False)
    tape.sim_init[: params.size] = params
    tape.meta["trials"] = tr
    return tape


def eval_accuracy(res, tape, cfg):
    off = tape.meta["final_out_off"]
    tr = tape.meta["trials"]
    n = tr["label"].size
    logits = res["out"][off: off + n * (cfg.n_loc + 1)].reshape(n, cfg.n_loc + 1)
    ok = logits.argmax(axis=1) == tr["label"].astype(np.int64)
    return {"acc": float(ok.mean()), "acc_feature": float(ok[tr["kind"] == 0].mean()),
            "acc_conj": float(ok[tr["kind"] == 1].mean()),
            "acc_absent": float(ok[tr["label"] == cfg.n_loc].mean()), "chance": 1.0 / (cfg.n_loc + 1)}


async def atrain_two_stage(arun_fn, cfg, n1, n2, lr1=3e-3, lr2=2e-3, seed=0, n_eval=512):
    """Two-stage training driven by an async `arun_fn(tape) -> result` (any backend)."""
    out = {"stages": []}
    t1 = build_train_tape(cfg, 1, n1, lr1, seed)
    r1 = await arun_fn(t1)
    P = t1.meta["P"]
    params1 = r1["out"][n1: n1 + P].copy()
    out["stages"].append({"stage": 1, "n_iter": n1, "n_cmds": t1.n_cmds(), "loss": r1["out"][:n1].copy(),
                          "timings": r1["timings"], "wall_s": r1.get("wall_s")})
    t2 = build_train_tape(cfg, 2, n2, lr2, seed + 1, params0=params1)
    r2 = await arun_fn(t2)
    params2 = r2["out"][n2: n2 + P].copy()
    out["stages"].append({"stage": 2, "n_iter": n2, "n_cmds": t2.n_cmds(), "loss": r2["out"][:n2].copy(),
                          "timings": r2["timings"], "wall_s": r2.get("wall_s")})
    te = build_eval_tape(cfg, params2, n_eval, seed + 99)
    re = await arun_fn(te)
    out["eval"] = eval_accuracy(re, te, cfg)
    out["eval_timings"] = re["timings"]
    out["params"] = params2
    out["params_stage1"] = params1
    out["logits_eval"] = re["out"][te.meta["final_out_off"]:].copy()
    return out


def train_two_stage(run_fn, cfg, n1, n2, **kw):
    """Synchronous driver: run_fn(tape) -> result on the chosen (non-browser) backend."""
    async def _arun(tape):
        return run_fn(tape)

    coro = atrain_two_stage(_arun, cfg, n1, n2, **kw)
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise RuntimeError("synchronous backend unexpectedly suspended")
