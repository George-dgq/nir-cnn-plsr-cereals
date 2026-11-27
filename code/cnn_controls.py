#!/usr/bin/env python3
"""
cnn_controls.py
===============
Tools for the analysis of the convolutional layer:

    learned filters     the effective kernel of a trained first layer, its frequency response, its
                        comparison with Savitzky-Golay kernels, and the consistency of the kernels
                        between seeds and outer splits
    kernel transplant   the learned kernel applied to the spectra as a fixed preprocessing for PLSR
    perturbation test   change of the predictions when an offset, a scaling or a tilt is added to the
                        test spectra

The module also defines CNN-Baseline and the control architectures for its own self-test; the
models trained in the benchmark are built by cnn_models.py.

    python code/cnn_controls.py --selftest     # parameter counts, filter mathematics, transplant (seconds)
"""

import argparse
import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:              # the filter maths below still works without PyTorch
    TORCH_AVAILABLE = False

# =============================================================================
# SECTION A - architecture of CNN-Baseline as described in the manuscript
# =============================================================================
KERNEL_SIZE = 11
FC_SIZES = (32, 18, 12)
BN_EPS = 1e-5                    # PyTorch default; used when folding BatchNorm into the filter


# =============================================================================
# SECTION B - the models
# =============================================================================
if TORCH_AVAILABLE:

    def _fc_head(n_in, sizes=FC_SIZES):
        """The fully connected block shared by every model: Linear -> BN -> ELU, three times,
        then one linear output neuron."""
        layers = []
        for h in sizes:
            layers += [nn.Linear(n_in, h), nn.BatchNorm1d(h), nn.ELU()]
            n_in = h
        layers.append(nn.Linear(n_in, 1))
        return nn.Sequential(*layers)

    class CNNBaseline(nn.Module):
        """Reference re-implementation of CNN-Baseline (for parameter checks and as a template)."""

        def __init__(self, n_wavelengths, kernel_size=KERNEL_SIZE, fc_sizes=FC_SIZES):
            super().__init__()
            self.conv = nn.Conv1d(1, 1, kernel_size, padding="same")   # the only learned filter
            self.bn = nn.BatchNorm1d(1)
            self.act = nn.ELU()
            self.pool = nn.AvgPool1d(2)                               # 700 -> 350 positions
            self.head = _fc_head(n_wavelengths // 2, fc_sizes)

        def first_layer(self, x):
            return self.conv(x)

        def forward(self, x):
            if x.dim() == 2:                       # (batch, wavelengths) -> (batch, 1, wavelengths)
                x = x.unsqueeze(1)
            x = self.pool(self.act(self.bn(self.first_layer(x))))
            return self.head(x.flatten(1))

    class IdentityConvControl(CNNBaseline):
        """
        Control C1 - "convolution removed". The 11-tap filter is replaced by the identity
        (the spectrum passes through unfiltered); BatchNorm, ELU, pooling and the fully
        connected block are unchanged. Only the 12 convolution parameters disappear.
        """

        def __init__(self, n_wavelengths, fc_sizes=FC_SIZES):
            super().__init__(n_wavelengths, KERNEL_SIZE, fc_sizes)
            del self.conv                          # remove the learned filter entirely

        def first_layer(self, x):
            return x

    class FrozenSGConv(CNNBaseline):
        """
        Control C3 - the filter is FIXED to a Savitzky-Golay kernel of the same width and
        never trained. deriv=1 -> first derivative (what the CNNs chose as preprocessing on
        5 of 6 datasets in the original study); deriv=0 -> smoothing.
        BatchNorm right after the filter rescales its output, so only the SHAPE of the
        kernel matters, not its absolute size.
        """

        def __init__(self, n_wavelengths, deriv=1, polyorder=2, fc_sizes=FC_SIZES):
            super().__init__(n_wavelengths, KERNEL_SIZE, fc_sizes)
            # use="dot": coefficients in the orientation of a sliding dot product, which is
            # what PyTorch's Conv1d computes (cross-correlation, kernel not reversed)
            coeffs = savgol_coeffs(KERNEL_SIZE, polyorder, deriv=deriv, use="dot")
            with torch.no_grad():
                self.conv.weight.copy_(torch.tensor(coeffs, dtype=torch.float32).view(1, 1, -1))
                self.conv.bias.zero_()
            self.conv.weight.requires_grad_(False)
            self.conv.bias.requires_grad_(False)

    class MatchedMLP(nn.Module):
        """
        Control C2 - a parameter-matched multilayer perceptron: no convolution,
        no pooling. hidden=(17, 12) gives 12,204 parameters for 700 channels (CNN-Baseline:
        12,205). For other input lengths use matched_mlp_hidden() to pick the first width.
        """

        def __init__(self, n_wavelengths, hidden=(17, 12)):
            super().__init__()
            self.net = _fc_head(n_wavelengths, hidden)

        def forward(self, x):
            if x.dim() == 3:
                x = x.flatten(1)
            return self.net(x)

    def count_params(model, trainable_only=True):
        """Number of (trainable) parameters; BatchNorm running statistics are buffers, not parameters."""
        return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)

    def matched_mlp_hidden(n_wavelengths, second=12, max_first=64):
        """First hidden width whose MatchedMLP parameter count is closest to CNN-Baseline's."""
        target = count_params(CNNBaseline(n_wavelengths))
        best = min(range(2, max_first + 1),
                   key=lambda h: abs(count_params(MatchedMLP(n_wavelengths, (h, second))) - target))
        return best, second


# =============================================================================
# SECTION C - learned-filter analysis (numpy only)
# =============================================================================
def _to_numpy(v):
    return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)


def effective_kernel(state_dict, eps=BN_EPS):
    """
    Extracts the convolution filter from a saved CNN-Baseline state_dict and folds in the
    BatchNorm that follows it:   w_eff = w * gamma / sqrt(running_var + eps).
    Why fold? BatchNorm divides by the batch standard deviation, so the raw w can be
    rescaled freely during training; gamma can even be negative. Only w_eff - what the
    ELU actually receives - has a meaningful shape and sign.
    Works whatever your layers are called: it looks for the first weight of shape (1, 1, k)
    and the first BatchNorm with a single channel.
    """
    sd = {k: _to_numpy(v) for k, v in state_dict.items()}
    conv_key = next((k for k, v in sd.items() if k.endswith("weight") and v.ndim == 3 and v.shape[:2] == (1, 1)), None)
    if conv_key is None:
        raise KeyError("No single-filter Conv1d weight of shape (1, 1, k) found in this state_dict.")
    w = sd[conv_key].ravel().astype(float)
    bn_prefix = next((k[: -len("running_var")] for k, v in sd.items() if k.endswith("running_var") and v.size == 1), None)
    info = {"conv_key": conv_key, "bn_prefix": bn_prefix}
    if bn_prefix is None:
        info["note"] = "no single-channel BatchNorm found; returning the raw filter"
        return w, info
    gamma = float(sd[bn_prefix + "weight"].ravel()[0])
    var = float(sd[bn_prefix + "running_var"].ravel()[0])
    info.update(gamma=gamma, running_var=var)
    return w * gamma / np.sqrt(var + eps), info


def raw_kernel(state_dict):
    """The conv weight (k taps) and bias of the single-filter Conv1d in a state_dict, as the
    network applies them (no BatchNorm folding). Returns (weight, bias)."""
    sd = {k: _to_numpy(v) for k, v in state_dict.items()}
    conv_key = next((k for k, v in sd.items() if k.endswith("weight") and v.ndim == 3 and v.shape[:2] == (1, 1)), None)
    if conv_key is None:
        raise KeyError("No single-filter Conv1d weight of shape (1, 1, k) found in this state_dict.")
    bias_key = conv_key[: -len("weight")] + "bias"
    bias = float(sd[bias_key].ravel()[0]) if bias_key in sd else 0.0
    return sd[conv_key].ravel().astype(float), bias


def sg_reference_kernels(width=KERNEL_SIZE):
    """Savitzky-Golay smoothing, first- and second-derivative kernels of the same width
    (duplicates removed: e.g. the smoothing kernels for polyorder 2 and 3 are identical)."""
    refs = {}
    for name, p, d in (("SG smoothing", 2, 0), ("SG 1st derivative (p=2)", 2, 1),
                       ("SG 1st derivative (p=3)", 3, 1), ("SG 2nd derivative", 2, 2)):
        c = savgol_coeffs(width, p, deriv=d, use="dot")
        if not any(np.allclose(c, r) for r in refs.values()):
            refs[name] = c
    return refs


def filter_diagnostics(w):
    """
    Four plain-number descriptions of one 11-tap filter:
      dc_ratio  = |sum w| / sum|w|      ~0 -> ignores constant offsets (derivative-like)
                                         ~1 -> passes them (smoothing-like)
      m1_ratio  = |sum j*w| / sum|j*w|  (j = -5 ... 5). With dc_ratio ~0: ~1 -> first-
                  derivative shape; ~0 -> second-derivative shape (also ignores linear baselines)
      best_match, cosine: the most similar Savitzky-Golay kernel and the cosine similarity
                  (sign kept: -1 means the same shape upside down)
      peak_frequency (cycles per channel; 1 channel = 2 nm) and lowpass_share = share of
                  the filter's energy below 0.1 cycles/channel
    """
    w = np.asarray(w, dtype=float)
    j = np.arange(len(w)) - (len(w) - 1) / 2
    refs = sg_reference_kernels(len(w))
    cos = {n: float(w @ r / (np.linalg.norm(w) * np.linalg.norm(r))) for n, r in refs.items()}
    best = max(cos, key=lambda n: abs(cos[n]))
    f = np.fft.rfftfreq(256)
    H = np.abs(np.fft.rfft(w, 256))
    return {
        "dc_ratio": float(abs(w.sum()) / np.abs(w).sum()),
        "m1_ratio": float(abs((j * w).sum()) / np.abs(j * w).sum()),
        "best_match": best,
        "cosine": cos[best],
        **{f"cos[{n}]": v for n, v in cos.items()},
        "peak_frequency": float(f[np.argmax(H)]),
        "lowpass_share": float((H[f <= 0.1] ** 2).sum() / (H ** 2).sum()),
    }


def kernel_consistency(kernels):
    """Mean |cosine similarity| between all pairs of filters (1 = identical shapes)."""
    K = np.array([k / np.linalg.norm(k) for k in kernels])
    C = np.abs(K @ K.T)
    iu = np.triu_indices(len(K), 1)
    return float(C[iu].mean()) if len(iu[0]) else float("nan")


# =============================================================================
# SECTION D - kernel transplant (numpy only)
# =============================================================================
def transplant_kernel(X, kernel, bias=0.0):
    """
    Applies a 1-D filter to every row of X (n_samples, n_channels) exactly like
    torch.nn.Conv1d(1, 1, k, padding='same') with that weight and bias:
        y[i, j] = bias + sum_{t=0}^{k-1} kernel[t] * x[i, j + t - k//2],   x = 0 outside the row
    i.e. a CROSS-CORRELATION (the kernel is not reversed, unlike a mathematical convolution),
    zero padding of (k-1)//2 on the left and k//2 on the right, output length = input length.
    Vectorised over samples: one pass per tap. Returns an array of the same shape as X.
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(kernel, dtype=float).ravel()
    k = len(w)
    left, right = (k - 1) // 2, k // 2                      # PyTorch 'same' padding for stride 1
    Xp = np.pad(X, ((0, 0), (left, right)))
    n = X.shape[1]
    Y = np.full_like(X, float(bias))
    for t in range(k):
        Y += w[t] * Xp[:, t:t + n]
    return Y


def transplant_features(X_raw, x_mean, x_sd, kernel, bias=0.0):
    """
    The transplanted preprocessing of E3: standardize the raw spectra column by column
    with the mean and SD the network was trained with (the refit model's x_mean / x_sd,
    stored next to its weights), then apply its kernel as the network does. The result is
    handed to PLSR as if it were one more preprocessing method; PLSR's own column
    standardization follows, so the filter's scale, sign and bias do not affect the model.
    """
    Z = (np.asarray(X_raw, dtype=float) - np.asarray(x_mean, dtype=float)) / np.asarray(x_sd, dtype=float)
    return transplant_kernel(Z, kernel, bias)


# =============================================================================
# SECTION E - input-perturbation test (numpy only)
# =============================================================================
def _centred_wavelength(wavelengths):
    wl = np.asarray(wavelengths, dtype=float)
    return (wl - wl.mean()) / (wl.max() - wl.min())


def suggest_perturbations(X_train_raw, wavelengths, quantiles=(0.05, 0.95)):
    """
    Realistic perturbation sizes taken from the TRAINING spectra themselves, so the test
    measures robustness within the range seen in the data, not extrapolation:
      offset : additive shift      (MSC intercept a_i, centred on its median)
      tilt   : linear baseline     (slope of x_i - mean spectrum against centred wavelength)
      scale  : multiplicative      (MSC slope b_i, divided by its median)
    Each spectrum is regressed on the mean spectrum, x_i ~ a_i + b_i * mean (that is MSC).
    """
    X = np.asarray(X_train_raw, dtype=float)
    ref = X.mean(axis=0)
    A = np.column_stack([np.ones_like(ref), ref])
    (a, b), *_ = np.linalg.lstsq(A, X.T, rcond=None)
    tilt = np.polyfit(_centred_wavelength(wavelengths), (X - ref).T, 1)[0]
    q = np.asarray(quantiles)
    return {"offset": np.quantile(a - np.median(a), q),
            "tilt": np.quantile(tilt - np.median(tilt), q),
            "scale": np.quantile(b / np.median(b), q)}


def perturbation_test(predict_fn, X_test_raw, wavelengths, magnitudes):
    """
    Adds each perturbation to the RAW test spectra and records how far the predictions move.
    predict_fn(X_raw) -> predictions; it must apply the model's own preprocessing and column
    scaling (fitted on the training data) before the model. Returns one row per perturbation.
    A model that is insensitive to a perturbation has a mean_abs_shift close to 0.
    """
    X = np.asarray(X_test_raw, dtype=float)
    lam = _centred_wavelength(wavelengths)
    base = np.asarray(predict_fn(X)).ravel()
    rows = []
    for kind, values in magnitudes.items():
        for v in np.atleast_1d(values):
            Xp = X + v if kind == "offset" else X + v * lam if kind == "tilt" else X * v
            d = np.asarray(predict_fn(Xp)).ravel() - base
            rows.append({"perturbation": kind, "magnitude": float(v),
                         "mean_abs_shift": float(np.mean(np.abs(d))), "mean_shift": float(np.mean(d))})
    return pd.DataFrame(rows)


# =============================================================================
# SECTION F - self-test
# =============================================================================
def selftest():
    print("== Filter maths (numpy) ==")
    for name, k in sg_reference_kernels().items():
        d = filter_diagnostics(k)
        print(f"  {name:26s} dc_ratio {d['dc_ratio']:.2f}  m1_ratio {d['m1_ratio']:.2f}  "
              f"best match: {d['best_match']} ({d['cosine']:+.2f})")
    print("== Kernel transplant (numpy) ==")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 40))
    w = savgol_coeffs(11, 2, deriv=1, use="dot")
    Y = transplant_kernel(X, w)
    # by hand, for one sample and one interior position, and one position at the edge
    j = 20
    assert np.isclose(Y[2, j], sum(w[t] * X[2, j + t - 5] for t in range(11)))
    assert np.isclose(Y[2, 0], sum(w[t] * X[2, t - 5] for t in range(5, 11)))     # left zeros
    print("  transplant_kernel = sliding dot product with zero padding, same length")
    if not TORCH_AVAILABLE:
        print("PyTorch not installed: model and Conv1d checks skipped.")
        return
    conv = nn.Conv1d(1, 1, 11, padding="same")
    with torch.no_grad():
        conv.weight.copy_(torch.tensor(w, dtype=torch.float64).view(1, 1, -1))
        conv.bias.fill_(0.3)
    conv.double()
    Yt = conv(torch.tensor(X).unsqueeze(1)).squeeze(1).detach().numpy()
    assert np.allclose(Yt, transplant_kernel(X, w, 0.3), atol=1e-10), "transplant differs from Conv1d"
    print("  transplant_kernel == torch.nn.Conv1d(padding='same') with the same weight and bias")
    print("== Parameter counts ==")
    expected = {700: 12205, 1050: 17805}
    for n in (700, 1050):
        h = (17, 12) if n == 700 else matched_mlp_hidden(n)
        models = {"CNNBaseline": CNNBaseline(n), "IdentityConvControl": IdentityConvControl(n),
                  "FrozenSGConv": FrozenSGConv(n), f"MatchedMLP{h}": MatchedMLP(n, h)}
        counts = {k: count_params(m) for k, m in models.items()}
        print(f"  {n} channels: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
        assert counts["CNNBaseline"] == expected[n], "CNN-Baseline count differs from the manuscript"
        x = torch.randn(8, n)
        for m in models.values():
            m.train(); assert m(x).shape == (8, 1)
            m.eval(); assert m(x).shape == (8, 1)
    frozen = FrozenSGConv(700)
    assert not frozen.conv.weight.requires_grad
    assert np.allclose(frozen.conv.weight.detach().numpy().ravel(), savgol_coeffs(11, 2, deriv=1, use="dot"), atol=1e-6)
    print("== Folding BatchNorm into the filter ==")
    m = CNNBaseline(700)
    with torch.no_grad():
        m.conv.weight.copy_(torch.tensor(savgol_coeffs(11, 2, deriv=1, use="dot"), dtype=torch.float32).view(1, 1, -1))
        m.bn.weight.fill_(-2.0)
        m.bn.running_var.fill_(4.0)
    w_eff, info = effective_kernel(m.state_dict())
    d = filter_diagnostics(w_eff)
    print(f"  found '{info['conv_key']}' and BatchNorm '{info['bn_prefix']}': best match {d['best_match']}, "
          f"cosine {d['cosine']:+.3f} (expected -1: gamma = -2 flips the sign)")
    assert d["best_match"].startswith("SG 1st derivative") and d["cosine"] < -0.999
    w_raw, b_raw = raw_kernel(m.state_dict())
    assert np.allclose(w_raw, savgol_coeffs(11, 2, deriv=1, use="dot"), atol=1e-6)
    # the transplant with the raw weight and the network's own first layer agree
    m.eval()
    x = torch.randn(3, 700)
    first = m.conv(x.unsqueeze(1)).squeeze(1).detach().numpy()
    assert np.allclose(first, transplant_kernel(x.numpy(), w_raw, b_raw), atol=1e-5)
    print("  raw_kernel() + transplant_kernel() reproduce the network's first layer")
    print("All self-tests passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    args, _ = p.parse_known_args()
    selftest()
