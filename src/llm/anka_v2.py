"""Anka v2 — Modern, Causal-Clean, Weight-Tied Transformer Çekirdeği.

Özellikler:
- Nedensellik sızıntısı (sign_mask) yok; tam otoregresif + KV-cache uyumlu.
- Weight tying (tok_emb.weight == lm_head.weight, bias=False).
- Pre-RMSNorm + RoPE + SwiGLU + PyTorch scaled_dot_product_attention (SDPA).
- RTX 2080 Ti (sm_75 FP16 AMP) ve modern CUDA/MPS/CPU hedefleriyle tam uyumlu.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint


@dataclass
class AnkaV2Config:
    vocab_size: int = 33114
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    d_ff: int = 2048
    block_size: int = 512
    dropout: float = 0.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) n_head ({self.n_head}) ile tam bölünmeli"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AnkaV2Config":
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in d.items() if k in valid_fields}
        return cls(**filtered)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0).to(dtype=dtype)
        sin = emb.sin().unsqueeze(0).unsqueeze(0).to(dtype=dtype)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class SwiGLU(nn.Module):
    def __init__(self, n_embd: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(n_embd, d_ff, bias=False)
        self.w_up = nn.Linear(n_embd, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, n_embd, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return self.drop(out)


PastKV = Tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttentionV2(nn.Module):
    def __init__(self, config: AnkaV2Config) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.resid_drop = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )
        self.rotary_emb = RotaryEmbedding(self.head_dim, theta=config.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[PastKV] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[PastKV]]:
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.n_embd, dim=-1)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        offset = past_kv[0].size(2) if past_kv is not None else 0
        cos, sin = self.rotary_emb(T, device=x.device, dtype=q.dtype, offset=offset)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        new_kv: Optional[PastKV] = (k, v) if use_cache else None
        dropout_p = self.dropout if self.training else 0.0

        if past_kv is None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=(T > 1)
            )
        elif T == 1:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False
            )
        else:
            total_len = k.size(2)
            q_pos = torch.arange(offset, offset + T, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, dropout_p=dropout_p, is_causal=False
            )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.out_proj(y))
        return y, new_kv


class AnkaV2Block(nn.Module):
    def __init__(self, config: AnkaV2Config) -> None:
        super().__init__()
        self.ln1 = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.attn = CausalSelfAttentionV2(config)
        self.ln2 = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config.n_embd, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[PastKV] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[PastKV]]:
        attn_out, new_kv = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


class AnkaV2Model(nn.Module):
    def __init__(self, config: AnkaV2Config) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.blocks = nn.ModuleList([AnkaV2Block(config) for _ in range(config.n_layer)])
        self.ln_f = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.gradient_checkpointing = enabled

    def encode_hidden(self, x: torch.Tensor) -> torch.Tensor:
        """Son katman RMSNorm (ln_f) gizli durumlarını (B, T, n_embd) döner; lm_head hesaplamaz."""
        h = self.drop(self.tok_emb(x))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                def _block_fn(inp: torch.Tensor, blk: AnkaV2Block = block) -> torch.Tensor:
                    out, _ = blk(inp, past_kv=None, use_cache=False)
                    return out

                h = grad_checkpoint(_block_fn, h, use_reentrant=False)
            else:
                h, _ = block(h, past_kv=None, use_cache=False)
        return self.ln_f(h)

    def forward(
        self,
        x: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        past_key_values: Optional[Sequence[Optional[PastKV]]] = None,
        use_cache: bool = False,
        return_hidden: bool = False,
    ) -> Any:
        h = self.drop(self.tok_emb(x))
        new_past_kv: Optional[List[PastKV]] = [] if use_cache else None

        for idx, block in enumerate(self.blocks):
            past_kv = past_key_values[idx] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and not use_cache:
                def _block_fn(inp: torch.Tensor, blk: AnkaV2Block = block) -> torch.Tensor:
                    out, _ = blk(inp, past_kv=None, use_cache=False)
                    return out

                h = grad_checkpoint(_block_fn, h, use_reentrant=False)
            else:
                h, blk_kv = block(h, past_kv=past_kv, use_cache=use_cache)
                if new_past_kv is not None and blk_kv is not None:
                    new_past_kv.append(blk_kv)

        h = self.ln_f(h)
        logits = self.lm_head(h)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=ignore_index,
            )

        if use_cache:
            if return_hidden:
                return logits, loss, tuple(new_past_kv or ()), h
            return logits, loss, tuple(new_past_kv or ())
        if return_hidden:
            return logits, loss, h
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        eos_id: Optional[int] = None,
        suppress_ids: Optional[Iterable[int]] = None,
        repetition_penalty: float = 1.0,
        no_repeat_ngram_size: int = 0,
        logit_processor: Optional[Any] = None,
        return_telemetry: bool = False,
    ) -> Any:
        was_training = self.training
        self.eval()
        suppress_list = list(suppress_ids) if suppress_ids is not None else []
        prompt_len = idx.size(1)
        step_entropies: List[float] = []
        try:
            if max_new_tokens <= 0:
                if return_telemetry:
                    return idx, {"mean_entropy": 0.0, "first_entropy": 0.0, "max_entropy": 0.0, "steps": 0}
                return idx

            if logit_processor is not None and hasattr(logit_processor, "reset"):
                logit_processor.reset(idx.size(0))

            past_kv = None
            out = idx
            if out.size(1) > self.config.block_size:
                context = out[:, -self.config.block_size :]
            else:
                context = out

            logits, _, past_kv = self(context, use_cache=True)

            for _ in range(max_new_tokens):
                raw_logits = logits[:, -1, :].float()
                if return_telemetry:
                    log_p = F.log_softmax(raw_logits, dim=-1)
                    probs_raw = log_p.exp()
                    ent = -(probs_raw * log_p).sum(dim=-1).mean().item()
                    step_entropies.append(float(ent))

                next_logits = raw_logits.clone() if return_telemetry else raw_logits
                if suppress_list:
                    next_logits[:, suppress_list] = float("-inf")

                # Yalnızca üretilen çıktı kısmında tekrar cezası ve n-gram kilidi uygula
                # (prompt içindeki <BELGE> alıntı kopyalamasına ceza vermez!)
                gen_len = out.size(1) - prompt_len
                if repetition_penalty > 1.0 and gen_len > 0:
                    for b in range(out.size(0)):
                        seen_ids = torch.unique(out[b, prompt_len:])
                        scores = next_logits[b, seen_ids]
                        next_logits[b, seen_ids] = torch.where(
                            scores < 0,
                            scores * repetition_penalty,
                            scores / repetition_penalty,
                        )

                if no_repeat_ngram_size >= 2 and gen_len >= no_repeat_ngram_size - 1:
                    n = no_repeat_ngram_size
                    for b in range(out.size(0)):
                        gen_seq = out[b, prompt_len:].tolist()
                        prefix = tuple(gen_seq[-(n - 1) :])
                        banned: List[int] = []
                        for i in range(len(gen_seq) - n + 1):
                            if tuple(gen_seq[i : i + n - 1]) == prefix:
                                banned.append(gen_seq[i + n - 1])
                        if banned:
                            next_logits[b, banned] = float("-inf")

                if logit_processor is not None:
                    if hasattr(logit_processor, "apply"):
                        next_logits = logit_processor.apply(next_logits)
                    else:
                        next_logits = logit_processor(next_logits, out[:, prompt_len:])

                if temperature <= 0.0:
                    next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / temperature
                    if top_k is not None and top_k > 0:
                        k = min(top_k, scaled.size(-1))
                        vals, _ = torch.topk(scaled, k)
                        scaled = scaled.masked_fill(scaled < vals[:, [-1]], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs, num_samples=1)

                if logit_processor is not None and hasattr(logit_processor, "advance"):
                    logit_processor.advance(next_tok)

                out = torch.cat((out, next_tok), dim=1)
                if eos_id is not None and torch.all(next_tok == eos_id):
                    break

                if past_kv is not None and past_kv[0][0].size(2) >= self.config.block_size:
                    # Keep sliding window within block_size if exceeded
                    window = out[:, -self.config.block_size :]
                    logits, _, past_kv = self(window, use_cache=True)
                else:
                    logits, _, past_kv = self(next_tok, past_key_values=past_kv, use_cache=True)

            if return_telemetry:
                telem = {
                    "mean_entropy": round(sum(step_entropies) / len(step_entropies), 4) if step_entropies else 0.0,
                    "first_entropy": round(step_entropies[0], 4) if step_entropies else 0.0,
                    "max_entropy": round(max(step_entropies), 4) if step_entropies else 0.0,
                    "steps": len(step_entropies),
                }
                return out, telem
            return out
        finally:
            if was_training:
                self.train()

    def param_summary(self) -> Dict[str, int]:
        seen: set[int] = set()
        total_unique = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total_unique += p.numel()

        emb_seen: set[int] = set()
        emb_params = 0
        for p in (self.tok_emb.weight, self.lm_head.weight):
            ptr = p.data_ptr()
            if ptr not in emb_seen:
                emb_seen.add(ptr)
                emb_params += p.numel()

        return {
            "total_unique": total_unique,
            "embedding": emb_params,
            "transformer_body": total_unique - emb_params,
        }

    def save_checkpoint(
        self, path: str, extra_meta: Optional[Dict[str, Any]] = None
    ) -> None:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload: Dict[str, Any] = {
            "arch": "anka_v2",
            "config": self.config.to_dict(),
            "model_state_dict": self.state_dict(),
            "meta": extra_meta or {},
        }
        tmp_path = f"{path}.tmp.{os.getpid()}"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    @classmethod
    def load_checkpoint(
        cls, path: str, device: str | torch.device = "cpu"
    ) -> Tuple["AnkaV2Model", Dict[str, Any]]:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(ckpt, dict) or ckpt.get("arch") != "anka_v2":
            raise ValueError(f"Geçersiz AnkaV2 checkpoint biçimi: {path}")
        cfg = AnkaV2Config.from_dict(ckpt["config"])
        model = cls(cfg)
        state = dict(ckpt["model_state_dict"])
        if cfg.tie_weights and "lm_head.weight" not in state and "tok_emb.weight" in state:
            state["lm_head.weight"] = state["tok_emb.weight"]
        model.load_state_dict(state, strict=True)
        if cfg.tie_weights:
            model.lm_head.weight = model.tok_emb.weight
        model.to(device)
        return model, ckpt.get("meta", {})
