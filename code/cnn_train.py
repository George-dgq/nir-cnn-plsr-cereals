#!/usr/bin/env python3
"""
cnn_train.py
============
The training loop shared by every network (CNN-Baseline, CNN-RS, DeepSpectra, the controls and the other
experiments). Two entry points:

  train_inner()   train on the inner-training years with early stopping on the inner-validation years and
                  keep the best epoch; returns the best model, the best epoch, the learning rate of every
                  epoch and the full history (one row per epoch). These models have fit = inner.
  refit_replay()  re-initialise with the same seed and train on the whole outer training part for exactly
                  best_epoch epochs, replaying the recorded learning rate epoch by epoch; same batch size;
                  no validation set, no early stopping. These models have fit = refit.
                  Convergence top-up: a refit has no validation set, and replaying an epoch count can
                  leave the network under-fitted when its optimisation on the larger training part starts
                  more slowly than the inner fit did. So after the replay, if the mean training loss of
                  the last TOPUP_WINDOW epochs is above the threshold max(TOPUP_FACTOR x the training
                  loss of the inner fit at its early-stopping point (same window), TOPUP_FLOOR x var(y)),
                  training continues at the last replayed learning rate until it is, or until
                  FINAL_EPOCHS epochs in total; a refit that still fails the test at that limit is
                  flagged (converged=False) and kept. The floor: an inner fit that memorised its rows
                  must not send the refit to the limit - a training R2 of 0.99 or more counts as
                  converged. This is the "retrain for the same number of steps" strategy (Goodfellow et
                  al. 2016, Deep Learning, section 7.8, algorithm 7.2) backed up by the "continue until
                  the training loss is as low as at the early-stopping point" strategy (algorithm 7.3).
                  The extra epochs are written to histories.csv.gz with stage 'refit_topup'.

Training settings: Adam(lr, weight_decay) on the trainable parameters; MSE loss; gradient clipping at
norm 1; ReduceLROnPlateau(mode 'min', factor 0.5, patience 50, min_lr 1e-6) stepped on the validation
loss every epoch; early stopping on the validation MSE with the given patience; the best-validation state
is restored at the end; seeds set for numpy, torch and CUDA; deterministic CUDA algorithms
(CUBLAS_WORKSPACE_CONFIG, cudnn.deterministic, torch.use_deterministic_algorithms(warn_only=True)). The
data live on the GPU as one tensor and batches are index slices of a seeded permutation (no DataLoader),
which is several times faster for these small networks. The history (training loss, validation RMSEP,
learning rate, seconds per epoch) is returned so that histories.csv.gz can be written.

DeepSpectra: the loss is MSE + lambda * sum(w^2) (its eq. 1, model.l2_penalty()), the learning rate decays
per optimiser step as lr0 / (1 + decay * step) (Keras 'decay'), no plateau scheduler, no gradient
clipping. Pass l2=True, lr_decay=config['lr_decay'], clip_norm=None.

BUDGETS
    final models     FINAL_EPOCHS 3000, FINAL_PATIENCE 200
    preprocessing    SCREEN_EPOCHS 1000, SCREEN_PATIENCE 50
    CNN-RS trials    SEARCH_EPOCHS 200, SEARCH_PATIENCE 50, one seed

Run the file without arguments for the self-test on synthetic spectra (about a minute on a CPU):
    python code/cnn_train.py
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must precede the first CUDA call

import time

import numpy as np
import torch
import torch.nn as nn

FINAL_EPOCHS, FINAL_PATIENCE = 3000, 200
SCREEN_EPOCHS, SCREEN_PATIENCE = 1000, 50
SEARCH_EPOCHS, SEARCH_PATIENCE = 200, 50
SCHED_FACTOR, SCHED_PATIENCE, MIN_LR = 0.5, 50, 1e-6
CLIP_NORM = 1.0
EVAL_BATCH = 4096
TOPUP_FACTOR, TOPUP_WINDOW = 2.0, 5      # refit convergence test: mean loss of the last 5 epochs <= 2 x reference ...
TOPUP_FLOOR = 0.01                       # ... or <= 1% of var(y) (training R2 >= 0.99), whichever is larger


# =============================================================================
# SECTION A - device, determinism, seeds
# =============================================================================
def setup_device(deterministic=True, verbose=True):
    """Chooses cuda if available and switches on deterministic algorithms (same as the
    manuscript script). Call once at the start of a run."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    if verbose:
        name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        print(f"cnn_train: device {device} ({name}), deterministic={deterministic}, torch {torch.__version__}")
    return device


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def as_tensor(a, device):
    return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


# =============================================================================
# SECTION B - one epoch, evaluation
# =============================================================================
def _train_epoch(model, opt, Z, y, batch_size, gen, device, clip_norm, l2, lr_decay, lr0, step):
    """One pass over the training rows in a seeded random order. Returns (mean batch loss,
    step count after the epoch). Batches are index slices of a permutation drawn from `gen`
    (a CPU torch.Generator seeded by the run's seed), so the batch order depends on the seed
    alone - the same role as the seeded DataLoader generator of the manuscript script."""
    model.train()
    perm = torch.randperm(len(y), generator=gen).to(device)
    total, n_batches = 0.0, 0
    for start in range(0, len(y), batch_size):
        idx = perm[start:start + batch_size]
        if len(idx) == 1:                                        # BatchNorm cannot train on one sample
            continue
        if lr_decay:                                             # Keras-style decay per optimiser step
            for g in opt.param_groups:
                g["lr"] = lr0 / (1.0 + lr_decay * step)
        opt.zero_grad(set_to_none=True)
        out = model(Z[idx])
        loss = nn.functional.mse_loss(out, y[idx])
        if l2:
            loss = loss + model.l2_penalty()
        loss.backward()
        if clip_norm:
            torch.nn.utils.clip_grad_norm_(trainable(model), max_norm=clip_norm)
        opt.step()
        total += float(loss.detach())
        n_batches += 1
        step += 1
    return total / max(n_batches, 1), step


@torch.no_grad()
def predict(model, Z, batch=EVAL_BATCH):
    """Predictions (numpy, 1-D) of a model in eval mode."""
    model.eval()
    out = [model(Z[i:i + batch]) for i in range(0, len(Z), batch)]
    return torch.cat(out).squeeze(1).cpu().numpy()


@torch.no_grad()
def val_mse(model, Z, y):
    model.eval()
    return float(nn.functional.mse_loss(model(Z), y))


# =============================================================================
# SECTION C - inner fit with early stopping
# =============================================================================
def train_inner(make_model, Z_tr, y_tr, Z_va, y_va, config, seed, max_epochs=FINAL_EPOCHS,
                patience=FINAL_PATIENCE, device=None, clip_norm=CLIP_NORM, l2=False, lr_decay=None,
                plateau=True):
    """
    make_model : zero-argument callable that builds a fresh nn.Module (called AFTER seeding, so
                 the initial weights depend on `seed` alone)
    Z_tr, y_tr : inner-train inputs (standardized) and targets; Z_va, y_va: inner-val
    config     : needs 'learning_rate', 'weight_decay', 'batch_size'
    Returns a dict:
        model          the best-validation model (eval mode, on `device`)
        best_epoch     1-based epoch of the lowest validation MSE (what the refit replays)
        stopped_epoch  the last epoch trained
        lr_per_epoch   learning rate at the START of every epoch trained (for the replay)
        history        list of dicts: epoch, train_loss, val_rmsep, learning_rate, seconds
        val_rmsep      validation RMSEP of the best epoch
        seconds, peak_gpu_mb, n_params
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    model = make_model().to(device)
    gen = torch.Generator().manual_seed(seed)
    Z_tr, y_tr = as_tensor(Z_tr, device), as_tensor(y_tr, device).view(-1, 1)
    Z_va, y_va = as_tensor(Z_va, device), as_tensor(y_va, device).view(-1, 1)
    lr0 = float(config["learning_rate"])
    opt = torch.optim.Adam(trainable(model), lr=lr0, weight_decay=float(config.get("weight_decay", 0.0)))
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=SCHED_FACTOR,
                                                        patience=SCHED_PATIENCE, min_lr=MIN_LR)
             if plateau and not lr_decay else None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_epoch, best_state, wait = float("inf"), 0, None, 0
    history, lr_per_epoch, step = [], [], 0
    t_start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        lr_now = opt.param_groups[0]["lr"]
        lr_per_epoch.append(lr_now)
        train_loss, step = _train_epoch(model, opt, Z_tr, y_tr, int(config["batch_size"]), gen, device,
                                        clip_norm, l2, lr_decay, lr0, step)
        v = val_mse(model, Z_va, y_va)
        if sched is not None:
            sched.step(v)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rmsep": float(np.sqrt(v)),
                        "learning_rate": lr_now, "seconds": time.perf_counter() - t0})
        if not np.isfinite(v):                                    # diverged (NaN / inf loss): stop here
            break
        if v < best:
            best, best_epoch, wait = v, epoch, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is None:                                       # never had a finite validation loss
        best_epoch, best = epoch, float("nan")
    else:
        model.load_state_dict(best_state)
    model.eval()
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else float("nan")
    return {"model": model, "best_epoch": best_epoch, "stopped_epoch": epoch, "lr_per_epoch": lr_per_epoch,
            "history": history, "val_rmsep": float(np.sqrt(best)), "seconds": time.perf_counter() - t_start,
            "peak_gpu_mb": float(peak), "n_params": sum(p.numel() for p in trainable(model))}


# =============================================================================
# SECTION D - refit by replay on the whole outer training part
# =============================================================================
def reference_loss(history, best_epoch, window=TOPUP_WINDOW):
    """The inner fit's training loss at its early-stopping point: the mean train_loss of the
    `window` epochs ending at best_epoch (a single epoch's mean batch loss is too noisy with
    2-3 batches per epoch). `history` is the inner fit's list of per-epoch dicts (or any
    sequence of dicts with 'train_loss' in epoch order)."""
    losses = [float(h["train_loss"]) for h in history[max(0, best_epoch - window):best_epoch]]
    return float(np.mean(losses)) if losses else float("nan")


def refit_replay(make_model, Z_all, y_all, config, seed, n_epochs, lr_per_epoch, device=None,
                 clip_norm=CLIP_NORM, l2=False, lr_decay=None, target_loss=None,
                 topup_factor=TOPUP_FACTOR, max_epochs=FINAL_EPOCHS, window=TOPUP_WINDOW,
                 floor_fraction=TOPUP_FLOOR):
    """
    Same seed -> same initial weights as the inner fit; trains for
    n_epochs (= best_epoch of the inner fit) on all rows of the outer training part; the
    learning rate of epoch e is lr_per_epoch[e - 1] (constant within the epoch); batch size
    unchanged. Returns the final model (no validation, no early stopping) and a history with
    train_loss and learning_rate per epoch (val_rmsep is NaN).

    target_loss: the inner fit's training loss at its early-stopping point, from
    reference_loss(). When given, the replay is followed by the convergence top-up described
    in the module docstring: extra epochs at the last replayed learning rate while the mean
    train_loss of the last `window` epochs is above topup_factor x target_loss, up to
    max_epochs epochs in total; those epochs carry stage='refit_topup' in the history. With
    target_loss=None (default) there is no top-up: the function only replays the inner fit.
    The returned dict also has: topup_epochs (how many were added), converged (False only if
    the cap was reached - or the loss is NaN - with the test still failing), target_loss,
    threshold (= max(topup_factor x target_loss, floor_fraction x var(y))), floor and
    train_loss_end (the final window mean).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(seed)
    model = make_model().to(device)
    gen = torch.Generator().manual_seed(seed)
    Z_all, y_all = as_tensor(Z_all, device), as_tensor(y_all, device).view(-1, 1)
    opt = torch.optim.Adam(trainable(model), lr=float(lr_per_epoch[0]),
                           weight_decay=float(config.get("weight_decay", 0.0)))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history, step = [], 0
    t_start = time.perf_counter()
    lr_now = float(lr_per_epoch[0])
    for epoch in range(1, n_epochs + 1):
        t0 = time.perf_counter()
        lr_now = float(lr_per_epoch[epoch - 1])
        for g in opt.param_groups:
            g["lr"] = lr_now
        # with a per-step decay the recorded epoch value already includes the decay reached
        # in the inner fit, so the epoch is trained at that value (lr_decay=None here)
        train_loss, step = _train_epoch(model, opt, Z_all, y_all, int(config["batch_size"]), gen, device,
                                        clip_norm, l2, None, lr_now, step)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rmsep": float("nan"),
                        "learning_rate": lr_now, "seconds": time.perf_counter() - t0})

    # convergence top-up: only when a reference loss is given.
    # the threshold is max(topup_factor x target_loss, floor) with floor = floor_fraction x
    # var(y): an inner fit that memorised its rows (training MSE ~0.001, R2 0.999) would otherwise
    # demand a training loss on MORE rows that no amount of training reaches, and the top-up
    # would run to the cap for nothing (seen on Wheat protein XDS r0_f3, seed 44). A training
    # MSE below 1% of the target variance (training R2 >= 0.99) counts as converged.
    def recent():                                                # mean train_loss of the last `window` epochs
        return float(np.mean([h["train_loss"] for h in history[-window:]])) if history else float("nan")

    test_on = target_loss is not None and np.isfinite(target_loss)
    floor = floor_fraction * float(y_all.var(unbiased=False))
    threshold = max(topup_factor * target_loss, floor) if test_on else float("nan")
    topup = 0
    if test_on:
        while recent() > threshold and len(history) < max_epochs:   # NaN > x is False: stops
            t0 = time.perf_counter()
            train_loss, step = _train_epoch(model, opt, Z_all, y_all, int(config["batch_size"]), gen, device,
                                            clip_norm, l2, None, lr_now, step)
            history.append({"epoch": len(history) + 1, "train_loss": train_loss, "val_rmsep": float("nan"),
                            "learning_rate": lr_now, "seconds": time.perf_counter() - t0, "stage": "refit_topup"})
            topup += 1
    converged = (not test_on) or bool(recent() <= threshold)
    model.eval()
    peak = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else float("nan")
    return {"model": model, "history": history, "seconds": time.perf_counter() - t_start,
            "peak_gpu_mb": float(peak), "n_params": sum(p.numel() for p in trainable(model)),
            "topup_epochs": topup, "converged": converged, "target_loss": target_loss, "threshold": threshold,
            "floor": floor, "train_loss_end": recent()}


def state_to_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# =============================================================================
# SECTION E - self-test on synthetic spectra (CPU is fine, ~1 minute)
# =============================================================================
def selftest(device=None):
    import cnn_models as cm
    device = device or setup_device(deterministic=True)
    rng = np.random.default_rng(0)
    n, p = 600, 700
    wl = np.linspace(1100, 2498, p)
    y = rng.normal(12, 1.5, n)
    band = np.exp(-((wl - 2180) / 15) ** 2)
    X = 0.4 + rng.normal(0, 0.05, (n, 1)) + 0.03 * np.outer(y - 12, band) + rng.normal(0, 0.002, (n, p))
    Z = (X - X[:400].mean(0)) / X[:400].std(0, ddof=1)
    tr, va, te = slice(0, 400), slice(400, 500), slice(500, 600)
    cfg = cm.baseline_config()
    make = lambda: cm.FlexCNN(p, cfg)

    # 1) same seed twice -> identical result (determinism)
    a = train_inner(make, Z[tr], y[tr], Z[va], y[va], cfg, seed=42, max_epochs=60, patience=60, device=device)
    b = train_inner(make, Z[tr], y[tr], Z[va], y[va], cfg, seed=42, max_epochs=60, patience=60, device=device)
    pa, pb = predict(a["model"], as_tensor(Z[te], device)), predict(b["model"], as_tensor(Z[te], device))
    print(f"check 1: same seed twice -> max |difference| of test predictions {np.abs(pa - pb).max():.2e} "
          f"({'bit-identical' if np.array_equal(pa, pb) else 'NOT identical - check the determinism warnings'})")
    c = train_inner(make, Z[tr], y[tr], Z[va], y[va], cfg, seed=43, max_epochs=60, patience=60, device=device)
    assert not np.array_equal(pa, predict(c["model"], as_tensor(Z[te], device))), "seed 43 gave the same model as 42"

    # 2) early stopping and history
    r = train_inner(make, Z[tr], y[tr], Z[va], y[va], cfg, seed=42, max_epochs=400, patience=30, device=device)
    rm = np.sqrt(np.mean((predict(r["model"], as_tensor(Z[te], device)) - y[te]) ** 2))
    print(f"check 2: early stopping at epoch {r['stopped_epoch']}, best epoch {r['best_epoch']}, "
          f"val RMSEP {r['val_rmsep']:.3f}, test RMSEP {rm:.3f} (y SD 1.5); history rows {len(r['history'])}; "
          f"{r['seconds']:.1f} s")
    assert len(r["history"]) == r["stopped_epoch"] == len(r["lr_per_epoch"])
    assert r["history"][r["best_epoch"] - 1]["val_rmsep"] == min(h["val_rmsep"] for h in r["history"])

    # 3) refit replay: epochs and learning rates as recorded, trained on train + val
    Z_all, y_all = np.vstack([Z[tr], Z[va]]), np.concatenate([y[tr], y[va]])
    f = refit_replay(make, Z_all, y_all, cfg, seed=42, n_epochs=r["best_epoch"], lr_per_epoch=r["lr_per_epoch"], device=device)
    rf = np.sqrt(np.mean((predict(f["model"], as_tensor(Z[te], device)) - y[te]) ** 2))
    assert len(f["history"]) == r["best_epoch"]
    assert [h["learning_rate"] for h in f["history"]] == r["lr_per_epoch"][:r["best_epoch"]]
    assert f["topup_epochs"] == 0 and f["converged"]
    print(f"check 3: refit replayed {r['best_epoch']} epochs on {len(y_all)} rows, test RMSEP {rf:.3f}")

    # 3b) convergence top-up: a replay cut to 3 epochs cannot have reached the inner fit's training
    #     loss, so with target_loss the refit must continue until it has (stage 'refit_topup')
    ref = reference_loss(r["history"], r["best_epoch"])
    t = refit_replay(make, Z_all, y_all, cfg, seed=42, n_epochs=3, lr_per_epoch=r["lr_per_epoch"], device=device,
                     target_loss=ref, max_epochs=400)
    n_top = sum(1 for h in t["history"] if h.get("stage") == "refit_topup")
    print(f"check 3b: reference loss {ref:.4f}; replay of 3 epochs -> {n_top} top-up epochs, final window mean "
          f"{t['train_loss_end']:.4f}, converged={t['converged']}")
    assert n_top == t["topup_epochs"] > 0 and len(t["history"]) == 3 + n_top
    assert all(h["learning_rate"] == r["lr_per_epoch"][2] for h in t["history"][3:])   # top-up at the last replayed lr
    assert t["converged"] == (t["train_loss_end"] <= TOPUP_FACTOR * ref)
    u = refit_replay(make, Z_all, y_all, cfg, seed=42, n_epochs=r["best_epoch"], lr_per_epoch=r["lr_per_epoch"],
                     device=device, target_loss=ref)
    assert np.array_equal(predict(u["model"], as_tensor(Z[te], device)), predict(f["model"], as_tensor(Z[te], device))) \
        or u["topup_epochs"] > 0, "a refit that needed no top-up must be bit-identical to the plain replay"
    print(f"check 3c: full replay with the test on -> {u['topup_epochs']} top-up epochs "
          f"({'identical to check 3' if u['topup_epochs'] == 0 else 'the loss had not reached 2 x reference'})")
    # 3d) the floor: a reference far below 1% of var(y) must not send the refit to the cap -
    #     the threshold is the floor, and the top-up stops as soon as the loss is under it
    v = refit_replay(make, Z_all, y_all, cfg, seed=42, n_epochs=3, lr_per_epoch=r["lr_per_epoch"], device=device,
                     target_loss=1e-6, max_epochs=400)
    floor = TOPUP_FLOOR * float(np.var(y_all))
    assert abs(v["threshold"] - floor) < 1e-9 and abs(v["floor"] - floor) < 1e-9, (v["threshold"], floor)
    assert v["converged"] == (v["train_loss_end"] <= v["threshold"])
    if v["converged"]:
        assert v["train_loss_end"] <= floor and len(v["history"]) < 400
    print(f"check 3d: reference 1e-6 -> threshold = floor {floor:.4f} (1% of var y); {v['topup_epochs']} top-up epochs, "
          f"final window mean {v['train_loss_end']:.4f}, converged={v['converged']}")

    # 4) a frozen control keeps its filter; DeepSpectra trains with its L2 loss and lr decay
    frozen_cfg = cm.control_configs(p)["C3-FrozenSG"]
    g = train_inner(lambda: cm.FlexCNN(p, frozen_cfg), Z[tr], y[tr], Z[va], y[va], frozen_cfg, seed=42,
                    max_epochs=5, patience=5, device=device)
    from scipy.signal import savgol_coeffs
    w = g["model"].conv_block[0].weight.detach().cpu().numpy().ravel()
    assert np.allclose(w, savgol_coeffs(11, 2, deriv=1, use="dot"), atol=1e-6), "the frozen filter changed"
    ds_cfg = dict(cm.DEEPSPECTRA_CONFIG, learning_rate=0.003)
    d = train_inner(lambda: cm.DeepSpectra(p, ds_cfg), Z[tr], y[tr], Z[va], y[va], ds_cfg, seed=42, max_epochs=20,
                    patience=20, device=device, clip_norm=None, l2=True, lr_decay=ds_cfg["lr_decay"], plateau=False)
    print(f"check 4: frozen SG filter unchanged after training; DeepSpectra 20 epochs, val RMSEP {d['val_rmsep']:.3f}, "
          f"lr after 20 epochs {d['history'][-1]['learning_rate']:.5f} (decayed from 0.003)")
    assert d["history"][-1]["learning_rate"] < 0.003
    print("All self-tests passed.")


if __name__ == "__main__":
    selftest()
