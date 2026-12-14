"""Anka v2 — Hafif, Sıfır-Bağımlılıklı LoRA Adaptör Modülü.

Özellikler:
- AnkaV2Model içindeki seçili `nn.Linear` projeksiyonlarını (varsayılan:
  `qkv_proj`, `out_proj`, `w_gate`, `w_up`, `w_down`) LoRALinear ile sarar.
- Temel ağırlıkları (base weights) dondurur; sadece A/B düşük-rank matrisleri eğitilir.
- Adaptör diskte ~4–12 MB yer kaplar (422 MB tam kopya yerine).
- `merge_lora(model)` ile ağırlıklar tek adımda sıfır çıkarım gecikmesiyle birleştirilebilir.
- Tek-dosyalı, atomik `save_lora_adapter` / `load_lora_adapter` sözleşmesi.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.llm.anka_v2 import AnkaV2Model

DEFAULT_TARGET_MODULES: Tuple[str, ...] = (
    "qkv_proj",
    "out_proj",
    "w_gate",
    "w_up",
    "w_down",
)


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    target_modules: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_TARGET_MODULES)

    def __post_init__(self) -> None:
        if self.r <= 0:
            raise ValueError(f"LoRA rank r > 0 olmalı, verilen: {self.r}")
        if self.alpha <= 0:
            raise ValueError(f"LoRA alpha > 0 olmalı, verilen: {self.alpha}")
        self.target_modules = tuple(self.target_modules)

    @property
    def scaling(self) -> float:
        return self.alpha / float(self.r)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["target_modules"] = list(self.target_modules)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoRAConfig":
        return cls(
            r=int(d.get("r", 16)),
            alpha=float(d.get("alpha", 32.0)),
            dropout=float(d.get("dropout", 0.05)),
            target_modules=tuple(d.get("target_modules", DEFAULT_TARGET_MODULES)),
        )


class LoRALinear(nn.Module):
    """Mevcut bir nn.Linear katmanını dondurup düşük-rank (B @ A) artımı ekler."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear sadece nn.Linear sarar, verilen: {type(base)}")
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad = False

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((r, self.in_features), device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """LoRA ağırlıklarını temel nn.Linear içine birleştirir ve yeni/temiz Linear döner."""
        delta_w = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
        self.base.weight.data.add_(delta_w.to(self.base.weight.dtype))
        return self.base


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def inject_lora(
    model: AnkaV2Model,
    config: LoRAConfig,
    freeze_base: bool = True,
) -> List[str]:
    """AnkaV2Model'deki hedef nn.Linear katmanlarını LoRALinear ile değiştirir."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    targets = set(config.target_modules)
    replaced: List[str] = []
    # İterasyon sırasında ağaç değişmesin diye önce listele
    matches: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            continue
        leaf = name.split(".")[-1]
        if leaf in targets and isinstance(module, nn.Linear):
            matches.append((name, module))

    for name, linear in matches:
        wrapped = LoRALinear(
            base=linear,
            r=config.r,
            alpha=config.alpha,
            dropout=config.dropout,
        )
        _set_submodule(model, name, wrapped)
        replaced.append(name)

    if not replaced:
        raise ValueError(
            f"Hiçbir hedef katman bulunamadı (target_modules={config.target_modules})."
        )
    return replaced


def merge_lora(model: AnkaV2Model) -> int:
    """Tüm LoRALinear katmanlarını temel nn.Linear içine birleştirir."""
    lora_mods: List[Tuple[str, LoRALinear]] = [
        (name, m) for name, m in model.named_modules() if isinstance(m, LoRALinear)
    ]
    for name, mod in lora_mods:
        merged_linear = mod.merge_to_linear()
        _set_submodule(model, name, merged_linear)
    if model.config.tie_weights:
        model.lm_head.weight = model.tok_emb.weight
    return len(lora_mods)


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Sadece LoRA (lora_a / lora_b) tensörlerini CPU kopyası olarak döner."""
    out: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if name.endswith(".lora_a") or name.endswith(".lora_b"):
            out[name] = param.detach().cpu().clone()
    return out


def count_trainable_params(model: nn.Module) -> Dict[str, int]:
    seen_all: set[int] = set()
    seen_train: set[int] = set()
    total = 0
    trainable = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_all:
            seen_all.add(ptr)
            total += p.numel()
        if p.requires_grad and ptr not in seen_train:
            seen_train.add(ptr)
            trainable += p.numel()
    return {"total_unique": total, "trainable": trainable}


def save_lora_adapter(
    model: AnkaV2Model,
    config: LoRAConfig,
    path: str,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    state = lora_state_dict(model)
    if not state:
        raise ValueError("Modelde kaydedilecek LoRA parametresi bulunamadı.")
    payload: Dict[str, Any] = {
        "arch": "anka_v2_lora",
        "lora_config": config.to_dict(),
        "base_config": model.config.to_dict(),
        "lora_state_dict": state,
        "meta": extra_meta or {},
    }
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_lora_adapter(
    model: AnkaV2Model,
    path: str,
    device: str | torch.device = "cpu",
    merge: bool = False,
) -> Tuple[LoRAConfig, Dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("arch") != "anka_v2_lora":
        raise ValueError(f"Geçersiz AnkaV2 LoRA adaptör dosyası: {path}")
    cfg = LoRAConfig.from_dict(payload["lora_config"])
    # Zaten LoRA enjekte edilmemişse enjekte et
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        inject_lora(model, cfg, freeze_base=True)
    state = payload["lora_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_lora = [k for k in missing if k.endswith(".lora_a") or k.endswith(".lora_b")]
    if missing_lora or unexpected:
        raise RuntimeError(
            f"LoRA ağırlık uyuşmazlığı: missing_lora={missing_lora}, unexpected={unexpected}"
        )
    model.to(device)
    if merge:
        merge_lora(model)
    return cfg, payload.get("meta", {})
