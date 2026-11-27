#!/usr/bin/env python3
"""
cnn_models.py
=============
The network architectures (PyTorch), all in one place.

    CNN-Baseline      the fixed reference architecture: Conv1d(1 filter, kernel 11, 'same') -> BatchNorm ->
                      ELU -> AvgPool(2) -> flatten -> FC 32-18-12 (each Linear -> BN -> ELU) -> Linear(1).
                      12,205 parameters for 700 channels. Training: Adam, learning rate 0.0025, weight
                      decay 0, batch 256 (see cnn_train.py).
    CNN-RS            random search: filters in {1, 2, 4, 8, 16, 32} and kernel in {5, 7, 11, 15, 21, 31},
                      the same in every convolutional layer; 1-3 convolutional layers; pool type avg/max;
                      head flatten or global average pooling; and the fully connected, dropout,
                      batch-norm, activation, learning-rate, weight-decay and batch-size factors.
                      sample_rs_config().
    Factorial (E4)    kernel {5, 11, 21} x filters {1, 4, 16} x convolutional layers {1, 2, 3}, everything
                      else as CNN-Baseline. factorial_configs().
    Controls (E2)     C1-NoConv, C2-MLP, C3-FrozenSG, C3b-FrozenSmooth, and C4-MultiFilterGAP: 16 filters,
                      kernel 11, BN, ELU, AvgPool(2), global average pooling -> FC 32-18-12 -> 1.
                      control_configs().
    DeepSpectra (E9)  Zhang et al. (2019), Anal. Chim. Acta 1058, 48-57, Fig. 1, with the 'Wheat' column
                      of their Table 1: Conv1 8 filters kernel 7 stride 3; then four parallel branches -
                      (1) 1x1 conv straight from Conv1 (the "short connection"), (2) 1x1 conv -> conv
                      kernel 3 stride 2, (3) 1x1 conv -> conv kernel 5 stride 2, (4) max pool -> 1x1
                      conv; 4 filters in every branch module - concatenated, flattened -> BN -> F1 (32)
                      -> BN -> dropout 0.1 -> Linear(1). Leaky ReLU, L2 penalty 0.01 on the weights
                      (their eq. 1), batch 128, Adam with a learning rate from {0.001, 0.003, 0.01} and
                      the Keras-style decay 0.001 per step. The paper does not state the pool size or
                      the leaky slope: pool 2 (stride 2) and slope 0.3 (the Keras default) are used;
                      both are SECTION A settings.

Every network takes x of shape (batch, n_channels) - already preprocessed and column-standardized
(csbj_common.make_inputs) - and returns (batch, 1).

One class, FlexCNN, builds CNN-Baseline, the CNN-RS candidates, the factorial configurations and the
controls from a config dict, so that they differ only in what the config says. DeepSpectra has its own
class (its branches do not fit the template). build_model() is the factory used by the training scripts.

SELF-TEST (no data needed; CPU is fine):
    python code/cnn_models.py --selftest
prints the parameter counts (CNN-Baseline must give 12,205 for 700 channels), checks the output shapes of
every architecture, and checks that sample_rs_config() is reproducible.
"""

import copy
import argparse

import numpy as np
from scipy.signal import savgol_coeffs

import torch
import torch.nn as nn

# =============================================================================
# SECTION A - the fixed settings
# =============================================================================
BASELINE_CONFIG = {                  # architecture and training settings of CNN-Baseline
    "n_conv_layers": 1, "filters": [1], "kernels": [11], "pool_sizes": [2], "pool_type": "avg",
    "head": "flatten", "fc_sizes": [32, 18, 12], "dropout_rate": 0.0, "use_batch_norm": True,
    "activation": "elu", "learning_rate": 0.0025, "weight_decay": 0.0, "batch_size": 256,
}
C4_FILTERS = 16                      # C4-MultiFilterGAP: number of filters
C2_HIDDEN_700 = (17, 12)             # C2-MLP for 700 channels: 12,204 parameters (CNN-Baseline: 12,205)

# CNN-RS search space (the FC / regularisation / optimiser factors are the
# manuscript's). Filters and kernel are shared by all conv layers (implementation convention).
RS_SPACE = {
    "n_conv_layers": [1, 2, 3],
    "filters": [1, 2, 4, 8, 16, 32],
    "kernel": [5, 7, 11, 15, 21, 31],
    "pool_type": ["avg", "max"],
    "head": ["flatten", "gap"],
    "n_fc_layers": [1, 2, 3, 4],
    "fc_menu": [[16, 32, 64, 128, 256], [12, 18, 24, 32, 64], [8, 12, 16, 24], [4, 8, 12]],
    "dropout_rate": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
    "use_batch_norm": [True, False],
    "activation": ["relu", "elu", "leaky_relu", "selu"],
    "learning_rate": ("log_uniform", 5e-5, 1e-2),
    "weight_decay": [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.012, 0.015, 0.02],
    "batch_size": [32, 64, 128, 256],
}
E4_LEVELS = {"kernel": [5, 11, 21], "filters": [1, 4, 16], "n_conv_layers": [1, 2, 3]}

DEEPSPECTRA_CONFIG = {               # 'Wheat' column of Table 1 in Zhang et al. (2019)
    "conv1_filters": 8, "kernel1": 7, "stride1": 3, "kernel2": 3, "kernel3": 5, "stride2": 2,
    "branch_filters": 4, "hidden": 32, "dropout_rate": 0.1, "l2": 0.01, "batch_size": 128,
    "learning_rate": 0.01, "lr_decay": 0.001, "pool_size": 2, "leaky_slope": 0.3,
}
DEEPSPECTRA_LR_GRID = [0.001, 0.003, 0.01]        # chosen once on raw input

SG_WINDOW, SG_POLYORDER = 11, 2                   # frozen Savitzky-Golay filters of C3 / C3b


# =============================================================================
# SECTION B - FlexCNN: one template for CNN-Baseline, CNN-RS, E4 and the controls
# =============================================================================
ACTIVATIONS = {"elu": nn.ELU, "relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.1), "selu": nn.SELU}


class FlexCNN(nn.Module):
    """
    [conv block] x n_conv_layers -> head -> [FC block] x len(fc_sizes) -> Linear(1)

    conv block : Conv1d(kernel, padding 'same') -> BatchNorm (if use_batch_norm) -> activation
                 -> AvgPool/MaxPool(pool_size)   (pool_type 'none' = no pooling)
    head       : 'flatten' (all positions x channels -> vector) or 'gap' (global average over
                 positions -> one value per channel)
    FC block   : Linear -> BatchNorm (if use_batch_norm) -> activation -> Dropout (if > 0)

    Extra keys for the controls:
      first_layer : 'conv' (default) | 'identity' (C1: no filter at all, the spectrum enters
                    BN -> activation -> pool unchanged) | 'frozen_sg' (C3/C3b: the single
                    filter is a Savitzky-Golay kernel that is never trained; 'sg_deriv' 1 or 0)
      n_conv_layers = 0 : no conv block and no pooling at all (C2-MLP: FC layers on the input)
    """

    def __init__(self, n_channels, config):
        super().__init__()
        cfg = dict(config)
        self.config = cfg
        act = ACTIVATIONS[cfg.get("activation", "elu")]
        use_bn = cfg.get("use_batch_norm", True)
        n_conv = int(cfg.get("n_conv_layers", 1))
        first = cfg.get("first_layer", "conv")
        layers, length, channels = [], n_channels, 1
        for i in range(n_conv):
            f, k = int(cfg["filters"][i]), int(cfg["kernels"][i])
            if i == 0 and first == "identity":
                pass                                             # C1: no filter (f must be 1)
            elif i == 0 and first == "frozen_sg":
                conv = nn.Conv1d(1, 1, k, padding="same")
                coeffs = savgol_coeffs(k, SG_POLYORDER, deriv=int(cfg.get("sg_deriv", 1)), use="dot")
                with torch.no_grad():
                    conv.weight.copy_(torch.tensor(coeffs, dtype=torch.float32).view(1, 1, -1))
                    conv.bias.zero_()
                conv.weight.requires_grad_(False)
                conv.bias.requires_grad_(False)
                layers.append(conv)
            else:
                layers.append(nn.Conv1d(channels, f, k, padding="same"))
            channels = f
            if use_bn:
                layers.append(nn.BatchNorm1d(channels))
            layers.append(act())
            pool_type, pool = cfg.get("pool_type", "avg"), int(cfg.get("pool_sizes", [2] * n_conv)[i])
            if pool_type != "none" and pool > 1:
                layers.append(nn.AvgPool1d(pool) if pool_type == "avg" else nn.MaxPool1d(pool))
                length = length // pool
        if n_conv and length < 1:
            raise ValueError(f"input too short after pooling (length {length})")
        self.conv_block = nn.Sequential(*layers)
        self.head = cfg.get("head", "flatten") if n_conv else "flatten"
        n_in = (channels if self.head == "gap" else length * channels) if n_conv else n_channels
        fc = []
        for h in cfg.get("fc_sizes", []):
            fc += [nn.Linear(n_in, int(h))] + ([nn.BatchNorm1d(int(h))] if use_bn else []) + [act()]
            if cfg.get("dropout_rate", 0.0) > 0:
                fc.append(nn.Dropout(float(cfg["dropout_rate"])))
            n_in = int(h)
        fc.append(nn.Linear(n_in, 1))
        self.fc_block = nn.Sequential(*fc)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)                                   # (batch, 1, channels)
        if len(self.conv_block):
            x = self.conv_block(x)
            x = x.mean(dim=2) if self.head == "gap" else x.flatten(1)
        else:
            x = x.flatten(1)
        return self.fc_block(x)


def count_params(model, trainable_only=True):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


# =============================================================================
# SECTION C - configurations: baseline, controls, E4 factorial, CNN-RS sampling
# =============================================================================
def baseline_config():
    return copy.deepcopy(BASELINE_CONFIG)


def matched_mlp_hidden(n_channels, second=12, max_first=64):
    """First hidden width of the MLP whose parameter count is closest to CNN-Baseline's."""
    target = count_params(FlexCNN(n_channels, baseline_config()))
    best = min(range(2, max_first + 1),
               key=lambda h: abs(count_params(FlexCNN(n_channels, mlp_config((h, second)))) - target))
    return best, second


def mlp_config(hidden):
    cfg = baseline_config()
    cfg.update(n_conv_layers=0, filters=[], kernels=[], pool_sizes=[], fc_sizes=list(hidden))
    return cfg


def control_configs(n_channels=700):
    """The five architecture controls of E2, each = CNN-Baseline with ONE change."""
    base = baseline_config()
    c1 = dict(base, first_layer="identity")
    c3 = dict(base, first_layer="frozen_sg", sg_deriv=1)
    c3b = dict(base, first_layer="frozen_sg", sg_deriv=0)
    c4 = dict(base, filters=[C4_FILTERS], head="gap")
    hidden = C2_HIDDEN_700 if n_channels == 700 else matched_mlp_hidden(n_channels)
    return {"C1-NoConv": c1, "C2-MLP": mlp_config(hidden), "C3-FrozenSG": c3,
            "C3b-FrozenSmooth": c3b, "C4-MultiFilterGAP": c4}


def factorial_configs():
    """The 27 E4 configurations (config_id = 'k<kernel>_f<filters>_L<layers>')."""
    out = {}
    for k in E4_LEVELS["kernel"]:
        for f in E4_LEVELS["filters"]:
            for L in E4_LEVELS["n_conv_layers"]:
                cfg = baseline_config()
                cfg.update(n_conv_layers=L, filters=[f] * L, kernels=[k] * L, pool_sizes=[2] * L)
                out[f"k{k}_f{f}_L{L}"] = cfg
    return out


def sample_rs_config(rng):
    """One CNN-RS candidate drawn from RS_SPACE with a numpy Generator (reproducible)."""
    sp = RS_SPACE
    L = int(rng.choice(sp["n_conv_layers"]))
    f, k = int(rng.choice(sp["filters"])), int(rng.choice(sp["kernel"]))
    n_fc = int(rng.choice(sp["n_fc_layers"]))
    lo, hi = sp["learning_rate"][1], sp["learning_rate"][2]
    return {
        "n_conv_layers": L, "filters": [f] * L, "kernels": [k] * L, "pool_sizes": [2] * L,
        "pool_type": str(rng.choice(sp["pool_type"])), "head": str(rng.choice(sp["head"])),
        "fc_sizes": [int(rng.choice(sp["fc_menu"][i])) for i in range(n_fc)],
        "dropout_rate": float(rng.choice(sp["dropout_rate"])),
        "use_batch_norm": bool(rng.choice(sp["use_batch_norm"])),
        "activation": str(rng.choice(sp["activation"])),
        "learning_rate": float(np.exp(rng.uniform(np.log(lo), np.log(hi)))),
        "weight_decay": float(rng.choice(sp["weight_decay"])),
        "batch_size": int(rng.choice(sp["batch_size"])),
    }


def rs_candidates(seed, n):
    """n candidates for one search seed: candidate i is the same for every run with this seed."""
    rng = np.random.default_rng(seed)
    return [sample_rs_config(rng) for _ in range(n)]


def config_summary(cfg):
    """Short text of an architecture for logs and tables."""
    if cfg.get("n_conv_layers", 1) == 0:
        return f"MLP {cfg['fc_sizes']}"
    return (f"L{cfg['n_conv_layers']} f{cfg['filters'][0]} k{cfg['kernels'][0]} {cfg.get('pool_type', 'avg')} "
            f"{cfg.get('head', 'flatten')} fc{cfg['fc_sizes']} do{cfg.get('dropout_rate', 0)} "
            f"bn{int(cfg.get('use_batch_norm', True))} {cfg.get('activation', 'elu')} "
            f"lr{cfg['learning_rate']:.2g} wd{cfg.get('weight_decay', 0)} bs{cfg['batch_size']}")


# =============================================================================
# SECTION D - DeepSpectra
# =============================================================================
class DeepSpectra(nn.Module):
    """
    Zhang et al. (2019), Fig. 1, 'Wheat' hyperparameters (Table 1). See the module docstring.
    forward(x) -> (batch, 1).  l2_penalty() -> lambda * sum(w^2) over conv and linear weights
    (their loss, eq. 1); add it to the MSE in the training loop.
    """

    def __init__(self, n_channels, config=None):
        super().__init__()
        c = dict(DEEPSPECTRA_CONFIG, **(config or {}))
        self.config = c
        act = lambda: nn.LeakyReLU(c["leaky_slope"])
        f1, b = c["conv1_filters"], c["branch_filters"]
        self.conv1 = nn.Sequential(nn.Conv1d(1, f1, c["kernel1"], stride=c["stride1"]), act())
        self.branch1 = nn.Sequential(nn.Conv1d(f1, b, 1), act())                            # short connection
        self.branch2 = nn.Sequential(nn.Conv1d(f1, b, 1), act(), nn.Conv1d(b, b, c["kernel2"], stride=c["stride2"]), act())
        self.branch3 = nn.Sequential(nn.Conv1d(f1, b, 1), act(), nn.Conv1d(b, b, c["kernel3"], stride=c["stride2"]), act())
        self.branch4 = nn.Sequential(nn.MaxPool1d(c["pool_size"]), nn.Conv1d(f1, b, 1), act())
        with torch.no_grad():                                      # size of the flattened vector
            n_flat = self._features(torch.zeros(1, 1, n_channels)).shape[1]
        self.flat_bn = nn.BatchNorm1d(n_flat)
        self.f1 = nn.Sequential(nn.Linear(n_flat, c["hidden"]), act(), nn.BatchNorm1d(c["hidden"]),
                                nn.Dropout(c["dropout_rate"]))
        self.out = nn.Linear(c["hidden"], 1)
        self.n_flat = n_flat
        for m in self.modules():                                   # "variance scaling" initialisation
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu", a=c["leaky_slope"])
                nn.init.zeros_(m.bias)

    def _features(self, x):
        h = self.conv1(x)
        return torch.cat([self.branch1(h).flatten(1), self.branch2(h).flatten(1),
                          self.branch3(h).flatten(1), self.branch4(h).flatten(1)], dim=1)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.out(self.f1(self.flat_bn(self._features(x))))

    def l2_penalty(self):
        return self.config["l2"] * sum((m.weight ** 2).sum() for m in self.modules()
                                       if isinstance(m, (nn.Conv1d, nn.Linear)))


# =============================================================================
# SECTION E - factory
# =============================================================================
def build_model(name, n_channels, config=None):
    """
    name   : 'CNN-Baseline', 'CNN-RS', 'E4', a control name, or 'DeepSpectra'
    config : the architecture dict (required for CNN-RS and E4; ignored for the fixed ones
             except DeepSpectra, where it may override learning_rate etc.)
    Returns (model, config_used).
    """
    if name == "CNN-Baseline":
        cfg = baseline_config()
    elif name == "CNN-RS" or name.startswith("E4"):              # 'E4' or 'E4_k11_f4_L2' (run_e4.py row names)
        if config is None:
            raise ValueError(f"{name} needs a config")
        cfg = copy.deepcopy(config)
    elif name == "DeepSpectra":
        cfg = dict(DEEPSPECTRA_CONFIG, **(config or {}))
        return DeepSpectra(n_channels, cfg), cfg
    else:
        controls = control_configs(n_channels)
        if name not in controls:
            raise ValueError(f"unknown model name {name!r}; controls are {list(controls)}")
        cfg = controls[name]
    return FlexCNN(n_channels, cfg), cfg


# =============================================================================
# SECTION F - self-test
# =============================================================================
def selftest():
    torch.manual_seed(0)
    print("== parameter counts (trainable) ==")
    for n in (700, 1050):
        counts = {}
        for name in ["CNN-Baseline", "C1-NoConv", "C2-MLP", "C3-FrozenSG", "C3b-FrozenSmooth", "C4-MultiFilterGAP",
                     "DeepSpectra"]:
            m, cfg = build_model(name, n)
            counts[name] = count_params(m)
            y = m(torch.randn(8, n))
            assert y.shape == (8, 1), name
            m.eval()
            assert m(torch.randn(3, n)).shape == (3, 1)
        print(f"  {n} channels: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
        if n == 700:
            assert counts["CNN-Baseline"] == 12205, "CNN-Baseline must have 12,205 parameters (manuscript)"
            assert counts["C1-NoConv"] == 12193 and counts["C3-FrozenSG"] == 12193 and counts["C2-MLP"] == 12204
    frozen, _ = build_model("C3-FrozenSG", 700)
    w = frozen.conv_block[0].weight
    assert not w.requires_grad and np.allclose(w.detach().numpy().ravel(), savgol_coeffs(11, 2, deriv=1, use="dot"), atol=1e-6)
    print("  C3 filter = Savitzky-Golay first derivative, frozen")

    print("== E4 factorial ==")
    fc = factorial_configs()
    assert len(fc) == 27
    line = []
    for cid, cfg in fc.items():
        m = FlexCNN(700, cfg)
        assert m(torch.randn(4, 700)).shape == (4, 1)
        line.append(f"{cid} {count_params(m):,}")
    print("  " + ", ".join(line[:9]) + " ...")

    print("== CNN-RS sampling ==")
    a, b = rs_candidates(seed=60, n=100), rs_candidates(seed=60, n=100)
    assert a == b, "sampling is not reproducible"
    assert rs_candidates(seed=61, n=100) != a
    sizes = []
    for cfg in a:
        m = FlexCNN(700, cfg)
        assert m(torch.randn(4, 700)).shape == (4, 1), config_summary(cfg)
        sizes.append(count_params(m))
    print(f"  100 candidates (seed 60): parameters {min(sizes):,} - {max(sizes):,}, "
          f"GAP heads {sum(c['head'] == 'gap' for c in a)}, 3-layer {sum(c['n_conv_layers'] == 3 for c in a)}")
    print("  e.g. " + config_summary(a[0]))

    print("== DeepSpectra ==")
    ds, cfg = build_model("DeepSpectra", 700)
    print(f"  flattened features {ds.n_flat}, parameters {count_params(ds):,}, "
          f"L2 penalty at init {float(ds.l2_penalty()):.3f}")
    print("All self-tests passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    args, _ = p.parse_known_args()
    selftest()
