"""Frozen Omnilingual ASR encoder with low-rank adapters, for scoring (training is in training/)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fairseq2.models.hub import load_model
from fairseq2.nn import BatchLayout
from fairseq2.nn.projection import Linear as F2Linear

from .config import BACKBONE_300M, N_ADAPTED

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GATE_LAYERS = [3, 7, 11, 15, 19, 23]     # encoder layers examined for the gate, counted from 0
FLOOR = -10.0                            # log-probs below this in every frame of a clip are not cached
SCALING = 2.0                            # alpha / r in every run
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "output_proj")


class LoRALinear(nn.Module):
    """base(x) + 2 B A x, plus an optional frozen shared adapter 2 B_s A_s x."""

    def __init__(self, base, r):
        super().__init__()
        self.base, self.scaling = base, SCALING
        self.lora_A = nn.Parameter(torch.zeros(r, base.input_dim))
        self.lora_B = nn.Parameter(torch.zeros(base.output_dim, r))
        self.shared_A = self.shared_B = None

    def forward(self, x):
        y = self.base(x) + self.scaling * (x @ self.lora_A.t() @ self.lora_B.t())
        if self.shared_A is not None:
            y = y + SCALING * (x @ self.shared_A.t() @ self.shared_B.t())
        return y


def build(r, shared=None, backbone=BACKBONE_300M):
    """Backbone with empty rank-r adapters; `shared` is the path of a shared adapter to keep underneath them."""
    model = load_model(backbone, device=torch.device("cpu"), dtype=torch.float32)
    sh = torch.load(shared, map_location="cpu", weights_only=True) if shared else None
    n = 0
    for name, module in list(model.named_modules()):
        if not name.endswith("self_attn"):
            continue
        for proj in PROJECTIONS:
            child = getattr(module, proj, None)
            if isinstance(child, F2Linear):
                lora = LoRALinear(child, r)
                if sh is not None:
                    lora.shared_A = nn.Parameter(sh[f"{name}.{proj}.lora_A"], requires_grad=False)
                    lora.shared_B = nn.Parameter(sh[f"{name}.{proj}.lora_B"], requires_grad=False)
                setattr(module, proj, lora)
                n += 1
    assert n == N_ADAPTED[backbone], f"{n} adapters attached, expected {N_ADAPTED[backbone]}"
    return model.to(DEVICE).eval()


def lora_modules(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def set_scaling(model, value):
    for m in lora_modules(model).values():
        m.scaling = value


def load_adapter(model, path):
    missing, unexpected = model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
    assert not unexpected, unexpected[:3]
    assert not [k for k in missing if "lora_" in k], "the file does not hold every adapter tensor"
    set_scaling(model, SCALING)
    return model


def adapters_off(model):
    """The untouched base model."""
    set_scaling(model, 0.0)
    return model


def load_full_finetune(path, backbone=BACKBONE_300M):
    """A public checkpoint in which all weights were trained (used only as an outside reference)."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
        sd = sd["model"]
    model = load_model(backbone, device=torch.device("cpu"), dtype=torch.float32)
    ref = model.state_dict()
    sd = {k[6:] if k.startswith("model.") and k[6:] in ref else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:3], unexpected[:3])
    return model.to(DEVICE).eval()


@torch.no_grad()
def forward(model, waves):
    """Logits and output lengths. Each clip is normalised to zero mean and unit variance on its own."""
    x = torch.zeros(len(waves), max(len(w) for w in waves))
    for j, w in enumerate(waves):
        a = torch.from_numpy(w.copy())
        x[j, :len(a)] = (a - a.mean()) / (a.std() + 1e-7)
    layout = BatchLayout(x.shape, seq_lens=[len(w) for w in waves], device=torch.device(DEVICE))
    logits, out = model(x.to(DEVICE), layout, return_logits=True)
    return logits, list(out.seq_lens)


def sparse_log_probs(logits, length):
    """(label ids, frames x ids log-probs). Greedy decoding from this is exact."""
    lp = F.log_softmax(logits[:length].float(), -1).cpu().numpy()
    ids = np.where(lp.max(0) >= FLOOR)[0].astype(np.int32)
    return ids, lp[:, ids].astype(np.float16)


def score_clips(model, items, batch=2):
    out = []
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        logits, lens = forward(model, [w for _, w in chunk])
        out += [sparse_log_probs(logits[j], lens[j]) for j in range(len(chunk))]
    return out


class LayerPooler:
    """Mean and standard deviation over time of the chosen encoder layers, collected with forward hooks."""

    def __init__(self, model, layers=GATE_LAYERS):
        self.layers, self.state = list(layers), {}
        self.values = {i: [] for i in self.layers}
        self.hooks = [model.encoder.layers[i].register_forward_hook(self._keep(i)) for i in self.layers]

    def _keep(self, i):
        def hook(module, inputs, output):
            self.state[i] = output[0] if isinstance(output, (tuple, list)) else output
        return hook

    def collect(self, lens):
        for i in self.layers:
            for j, n in enumerate(lens):
                v = self.state[i][j, :n].float()
                self.values[i].append(torch.cat([v.mean(0), v.std(0)]).cpu().numpy())
        self.state.clear()

    def close(self):
        for h in self.hooks:
            h.remove()
        return {i: np.stack(v).astype(np.float32) for i, v in self.values.items()}


def gate_features(model, items, layers=GATE_LAYERS, batch=2):
    """Gate features of the BASE encoder (adapters switched off)."""
    adapters_off(model)
    pooler = LayerPooler(model, layers)
    try:
        for s in range(0, len(items), batch):
            _, lens = forward(model, [w for _, w in items[s:s + batch]])
            pooler.collect(lens)
    finally:
        feats = pooler.close()
    return feats
