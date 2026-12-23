"""Anka v2 — Çok-Uzmanlı (LoRA) + Semantik/Morfolojik Hibrit RAG FastAPI Gateway."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.gateway.anka_v2_router import resolve_domain_collection, route_query
from src.llm.anka_v2_engine import AnkaV2Engine


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    adapter: str = Field(
        default="auto",
        description="auto | base | legal | marangoz | bahcivan | muhendis | ogretmen | arastirmaci",
    )
    use_rag: Optional[bool] = Field(
        default=None,
        description="None ise router belirler (hukukta açık); True/False ile zorlanabilir.",
    )
    use_fsm: Optional[bool] = Field(
        default=None,
        description="None ise motor varsayılanı (FSM açık); True/False ile zorlanabilir.",
    )
    use_identity_guard: Optional[bool] = Field(
        default=None,
        description="None ise motor varsayılanı (Ahlak Pusulası & <DUSUNCE> denetimi).",
    )
    epistemic_rag: bool = Field(
        default=False,
        description="True ise CuriosityEngine belirsizlik eşiğinde RAG'ı otonom tetikler.",
    )
    doc_text: Optional[str] = Field(default=None, max_length=4000)
    instruction: Optional[str] = Field(default=None, max_length=500)
    max_new_tokens: int = Field(default=128, ge=8, le=320)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_k: int = Field(default=40, ge=1, le=200)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    no_repeat_ngram_size: Optional[int] = Field(default=None, ge=0, le=12)


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    collections: Optional[List[str]] = None


WEB_UI_HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Anka v2 — Morfolojik LLM & Hibrit RAG</title>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#3fb950; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }
  header { padding:14px 20px; border-bottom:1px solid var(--border); background:var(--card); display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; }
  header h1 { margin:0; font-size:17px; font-weight:600; }
  .pill { font-size:12px; padding:3px 9px; border-radius:999px; border:1px solid var(--border); color:var(--muted); }
  .pill.ok { color:var(--ok); border-color:#238636; }
  .controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
  select, button, input[type=number] { background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }
  button.primary { background:#238636; border-color:#2ea043; cursor:pointer; font-weight:600; }
  button.primary:disabled { opacity:0.5; cursor:wait; }
  #chat { flex:1; overflow-y:auto; padding:20px; max-width:920px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:14px; }
  .msg { padding:12px 15px; border-radius:10px; border:1px solid var(--border); line-height:1.55; white-space:pre-wrap; }
  .msg.user { background:#1f2937; align-self:flex-end; max-width:82%; }
  .msg.bot { background:var(--card); align-self:flex-start; width:100%; }
  .meta { margin-top:8px; font-size:12px; color:var(--muted); display:flex; gap:10px; flex-wrap:wrap; }
  .docbox { margin-top:8px; padding:8px 10px; background:#0d1117; border-left:3px solid var(--accent); font-size:12px; color:#c9d1d9; }
  footer { border-top:1px solid var(--border); background:var(--card); padding:12px 20px; }
  .composer { max-width:920px; margin:0 auto; display:flex; gap:10px; }
  textarea { flex:1; background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-size:14px; resize:none; height:48px; font-family:inherit; }
</style>
</head>
<body>
<header>
  <div style="display:flex;align-items:center;gap:10px;">
    <h1>Anka v2 Gateway</h1>
    <span id="statusPill" class="pill">Bağlanıyor…</span>
  </div>
  <div class="controls">
    <label style="font-size:12px;color:var(--muted);">Uzman:
      <select id="adapter">
        <option value="auto">Otomatik (Router)</option>
        <option value="base">Taban (SFT)</option>
        <option value="legal">Hukuk LoRA</option>
        <option value="marangoz">Marangoz LoRA</option>
        <option value="bahcivan">Bahçıvan LoRA</option>
        <option value="muhendis">Mühendis LoRA</option>
        <option value="ogretmen">Öğretmen LoRA</option>
        <option value="arastirmaci">Araştırmacı LoRA</option>
      </select>
    </label>
    <label style="font-size:12px;color:var(--muted);">RAG:
      <select id="ragMode">
        <option value="auto">Otomatik</option>
        <option value="on">Zorla Açık</option>
        <option value="off">Kapalı</option>
      </select>
    </label>
    <label style="font-size:12px;color:var(--muted);">T:
      <input id="temp" type="number" min="0" max="1.2" step="0.1" value="0.0" style="width:62px;" />
    </label>
  </div>
</header>
<main id="chat">
  <div class="msg bot">Merhaba! Anka v2.4 (110M Türkçe morfolojik çekirdek + 6 Meslek LoRA: Hukuk / Marangoz / Bahçıvan / Mühendis / Öğretmen / Araştırmacı + Ahlak Pusulası &amp; Kristal RAG) hazır. Bir soru yazın.</div>
</main>
<footer>
  <div class="composer">
    <textarea id="q" placeholder="Örn: İş sözleşmesi feshinde ihbar süresi? / Zımpara numarası? / Gül budama? / PID kontrol? / Sokratik soru? / Hipotez ve p-değeri?"></textarea>
    <button id="sendBtn" class="primary" onclick="send()">Gönder</button>
  </div>
</footer>
<script>
async function loadHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    const p = document.getElementById('statusPill');
    p.textContent = `${d.device} · LoRA: ${(d.adapters||[]).join(', ')} · RAG: ${(d.rag_collections||[]).join(', ') || 'kapalı'}`;
    p.classList.add('ok');
  } catch (e) {
    document.getElementById('statusPill').textContent = 'Bağlantı hatası';
  }
}
function addMsg(text, cls, metaHtml, docText) {
  const c = document.getElementById('chat');
  const d = document.createElement('div');
  d.className = 'msg ' + cls;
  d.textContent = text;
  if (docText) {
    const box = document.createElement('div');
    box.className = 'docbox';
    box.textContent = 'Kaynak Belge: ' + docText;
    d.appendChild(box);
  }
  if (metaHtml) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.innerHTML = metaHtml;
    d.appendChild(m);
  }
  c.appendChild(d);
  c.scrollTop = c.scrollHeight;
}
async function send() {
  const qEl = document.getElementById('q');
  const q = qEl.value.trim();
  if (!q) return;
  const btn = document.getElementById('sendBtn');
  const adapter = document.getElementById('adapter').value;
  const ragMode = document.getElementById('ragMode').value;
  const temp = parseFloat(document.getElementById('temp').value || '0.0');
  const useRag = ragMode === 'auto' ? null : (ragMode === 'on');
  addMsg(q, 'user');
  qEl.value = '';
  btn.disabled = true;
  try {
    const r = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ query: q, adapter, use_rag: useRag, temperature: temp, max_new_tokens: 140 })
    });
    const d = await r.json();
    if (!r.ok) { addMsg('Hata: ' + (d.detail || r.status), 'bot'); return; }
    const bits = [
      `<b>uzman:</b> ${d.adapter}`,
      `<b>süre:</b> ${d.latency_sec}s (${d.tokens_per_sec} tok/s)`,
      `<b>unk:</b> ${d.unk_ratio}`
    ];
    if (d.rag_used) {
      bits.push(`<b>rag:</b> ${d.rag_collection} (skor=${d.rag_score})`);
      if (d.grounding_4gram_overlap !== null) bits.push(`<b>4-gram sadakat:</b> ${d.grounding_4gram_overlap}`);
    }
    addMsg(d.response_text || '(boş yanıt)', 'bot', bits.join(' · '), d.rag_doc_snippet);
  } catch (e) {
    addMsg('İstek hatası: ' + e, 'bot');
  } finally {
    btn.disabled = false;
    qEl.focus();
  }
}
document.getElementById('q').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
loadHealth();
</script>
</body>
</html>
"""


def create_anka_v2_app(engine: AnkaV2Engine) -> FastAPI:
    """Verilen AnkaV2Engine örneği üzerine thread-safe FastAPI gateway kurar."""
    app = FastAPI(title="Anka v2.4 Multi-Expert RAG & Moral Compass Gateway", version="2.4.0")
    infer_lock = threading.Lock()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=WEB_UI_HTML)

    @app.get("/health")
    def health() -> Dict[str, Any]:
        vram_mb = (
            round(torch.cuda.memory_allocated(engine.device) / (1024**2), 1)
            if engine.device.type == "cuda"
            else 0.0
        )
        return {
            "status": "ok",
            "arch": "anka_v2",
            "version": "2.4.0",
            "started_utc": started_utc,
            "checkpoint": engine.checkpoint_path,
            "device": str(engine.device),
            "vram_allocated_mb": vram_mb,
            "adapters": engine.adapter_names,
            "active_adapter": engine.active_adapter or "base",
            "rag_collections": engine.rag_collections,
            "semantic_rag": engine._semantic_embedder is not None or engine._biencoder is not None,
            "embedder_backend": engine.embedder_backend,
            "fsm_enabled": engine.use_fsm,
            "epistemic_enabled": engine.use_epistemic,
            "identity_guard_enabled": engine.use_identity_guard,
            "value_reward_loaded": engine.value_reward is not None,
            "router_mode": "trimodal" if engine.router.has_neural_router else "morphological",
        }

    @app.get("/api/epistemic/status")
    def epistemic_status() -> Dict[str, Any]:
        return engine.epistemic_monitor.status_dict()

    @app.get("/api/adapters")
    def list_adapters() -> Dict[str, Any]:
        return {
            "available": ["base"] + engine.adapter_names,
            "active": engine.active_adapter or "base",
        }

    @app.post("/api/retrieve")
    def api_retrieve(req: RetrieveRequest) -> Dict[str, Any]:
        if not engine.rag_collections:
            raise HTTPException(status_code=503, detail="Qdrant RAG koleksiyonu bağlı değil.")
        with infer_lock:
            hits = engine.retrieve(
                req.query,
                top_k=req.top_k,
                collections=req.collections,
            )
        return {"query": req.query, "count": len(hits), "hits": hits}

    @app.post("/api/ask")
    def api_ask(req: AskRequest) -> Dict[str, Any]:
        if req.adapter not in ("auto", "base") and req.adapter not in engine.adapter_names:
            raise HTTPException(
                status_code=400,
                detail=f"Geçersiz adaptör '{req.adapter}'. Mevcutlar: ['auto', 'base'] + {engine.adapter_names}",
            )

        with infer_lock:
            pre_sig = None
            if engine.router.has_neural_router and engine.use_epistemic:
                if engine.active_adapter is not None:
                    engine.activate_adapter("base")
                q_ids = engine.tokenizer.encode(req.query)
                pre_sig = engine.epistemic_monitor.measure_pre(engine.model, q_ids)

            route = engine.router.route(
                req.query,
                available_adapters=engine.adapter_names,
                available_collections=engine.rag_collections,
                prompt_vec=pre_sig.prompt_hidden if pre_sig is not None else None,
                merak_vec=pre_sig.q_merak if pre_sig is not None else None,
            )
            chosen_adapter = route.adapter if req.adapter == "auto" else req.adapter
            use_rag = req.use_rag if req.use_rag is not None else route.use_rag

            preferred_col = resolve_domain_collection(
                chosen_adapter,
                engine.rag_collections,
                prefer_kristal=engine.router.prefer_kristal,
            )
            target_cols = [preferred_col] if preferred_col else None
            min_score = 0.58 if (chosen_adapter == "base" and req.use_rag is None) else 0.0

            res = engine.ask(
                query=req.query,
                instruction=req.instruction,
                use_rag=bool(use_rag),
                doc_text=req.doc_text,
                rag_collections=target_cols,
                adapter=chosen_adapter,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                repetition_penalty=req.repetition_penalty,
                no_repeat_ngram_size=req.no_repeat_ngram_size,
                min_rag_score=min_score,
                use_fsm=req.use_fsm,
                epistemic_rag=req.epistemic_rag,
                use_identity_guard=req.use_identity_guard,
            )
        route_dict = route.to_dict()
        id_audit = res.get("identity_audit") or {}
        if id_audit.get("allowed") is False or (
            res.get("deterministic_tool") is None and res.get("adapter") != chosen_adapter
        ):
            route_dict["overridden_by_guard"] = True
            route_dict["original_adapter"] = route_dict["adapter"]
            route_dict["original_use_rag"] = route_dict["use_rag"]
            route_dict["adapter"] = res["adapter"]
            route_dict["use_rag"] = bool(res["rag_used"])
            route_dict["rag_collection"] = res.get("rag_collection")
        else:
            route_dict["overridden_by_guard"] = False

        if res.get("deterministic_tool") == "arithmetic":
            route_dict["use_rag"] = False
            route_dict["rag_collection"] = None

        res["route"] = route_dict
        return res

    return app
