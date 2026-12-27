

# ===================== low-rank adapters (appended by training/train.py) =====================
import math as _math
import torch as _torch
import torch.nn as _nn
from fairseq2.nn.projection import Linear as _F2Linear


class _LoRALinear(_nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = 2.0          # alpha / r
        w = base.weight             # same device and dtype as the base layer; DDP needs one device
        self.lora_A = _nn.Parameter(_torch.zeros(r, base.input_dim, device=w.device, dtype=w.dtype))
        self.lora_B = _nn.Parameter(_torch.zeros(base.output_dim, r, device=w.device, dtype=w.dtype))
        _nn.init.kaiming_uniform_(self.lora_A, a=_math.sqrt(5))
        _nn.init.zeros_(self.lora_B)

    def forward(self, x):
        y = self.base(x) + self.scaling * (x @ self.lora_A.t() @ self.lora_B.t())
        if getattr(self, "shared_A", None) is not None:
            y = y + 2.0 * (x @ self.shared_A.t() @ self.shared_B.t())
        return y


def _apply_lora(asr_module, r, expect, shared=None, init=None):
    """Put a trainable rank-r adapter on every self-attention projection.
    shared: adapter file added underneath as frozen buffers. init: adapter file copied into the trainable adapter."""
    shared_sd = _torch.load(shared, map_location="cpu", weights_only=True) if shared else None
    init_sd = _torch.load(init, map_location="cpu", weights_only=True) if init else None
    n = 0
    for name, module in asr_module.named_modules():
        if not name.endswith("self_attn"):
            continue
        for proj in ("q_proj", "k_proj", "v_proj", "output_proj"):
            child = getattr(module, proj, None)
            if not isinstance(child, _F2Linear):    # fairseq2's own Linear, not torch.nn.Linear
                continue
            lora, w, key = _LoRALinear(child, r), child.weight, f"{name}.{proj}"
            if shared_sd is not None:
                lora.register_buffer("shared_A", shared_sd[f"{key}.lora_A"].to(w.device, w.dtype))
                lora.register_buffer("shared_B", shared_sd[f"{key}.lora_B"].to(w.device, w.dtype))
            if init_sd is not None:
                lora.lora_A.data.copy_(init_sd[f"{key}.lora_A"].to(w.device, w.dtype))
                lora.lora_B.data.copy_(init_sd[f"{key}.lora_B"].to(w.device, w.dtype))
            setattr(module, proj, lora)
            n += 1
    log.info(f"[LoRA] {n} adapters attached (rank {r}, shared: {shared}, init: {init})")
    if n != expect:
        raise RuntimeError(f"[LoRA] {n} adapters attached, expected {expect}")
    for pn, p in asr_module.named_parameters():     # before DDP builds its reducer, only the adapters may need gradients
        p.requires_grad = ("lora_A" in pn) or ("lora_B" in pn)
    return n


@final
class LoRATrainUnit(Wav2Vec2AsrTrainUnit):
    @override
    def set_step_nr(self, step_nr: int) -> None:
        # The stock unit unfreezes or freezes the whole encoder here, which would silently switch the adapters off.
        base = cast(Wav2Vec2AsrModel, self._criterion.model.base_module)
        freeze_parameters(base)
        k = 0
        for n_, p in base.named_parameters():
            if "lora_A" in n_ or "lora_B" in n_:
                p.requires_grad = True
                k += 1
        if step_nr == 1:
            tr = sum(p.numel() for p in base.parameters() if p.requires_grad)
            tot = sum(p.numel() for p in base.parameters())
            log.info(f"[LoRA] {k} adapter tensors trainable | {tr:,}/{tot:,} = {100 * tr / tot:.3f}%")


# Layer drop skips whole encoder layers, so their adapters get no gradient on some steps; this tells DDP to expect it.
Wav2Vec2AsrRecipe.has_static_autograd_graph = lambda self, context: False
