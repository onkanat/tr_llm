# Kristal-Vektörel Mimarisi (Crystal-Vector Architecture) Project Documentation

## Directory Overview

This directory contains the architectural design, theoretical framework, and reference implementation for a novel Large Language Model (LLM) architecture specifically tailored for Turkish and other agglutinative languages. While initially designed as a conceptual blueprint, it hosts a full production codebase (`src/` compiler and tokenizer, `tests/` test suite, `scripts/` training and evaluation pipelines, and active PyTorch checkpoints under `data/`) defining the **"Kristal-Vektörel Mimarisi"**, which replaces traditional statistical BPE tokenization with a deterministic, morpheme-based mathematical language ontology.

The core concept shifts AI from being "memoryless giants" (static LLMs) to dynamic entities ("Vektörel Gezgin" or Vector Rover) that continuously learn and navigate a universal semantic vector database.

## Key Files

- **`README.md`**: Outlines the high-level vision of the Vector Rover model, explaining the paradigm shift from static learning to dynamic, pedagogical, and continuous learning. It introduces concepts like "Carpenter AI" (efficient specialization) and the evolution of RAG systems.
- **`AGENT.md`**: Defines the persona and core rules for the "Kristal-Vektörel Mimari Başmühendisi" (Chief Engineer) agent. It dictates strict adherence to determinism, zero out-of-vocabulary (OOV) goals via a constrained morphological dictionary, and the three-tier architecture (Ontology, Epistemology, Pedagogical Training).
- **`Skill_1_Lexicon_Management.md`**: Details Phase 1: Managing root morphemes, requiring O(1) or O(k) search complexity and tracking phonetic metadata like voicing.
- **`Skill_2_Morphotactics_Graph.md`**: Details Phase 2: Modeling the grammatical rule system and consecutive combination operators as a directed graph (State Machine).
- **`Skill_3_Phonology_Engine.md`**: Details Phase 3: The phonetic harmony function, managing vowel harmony and consonant mutation during morpheme combination.
- **`Skill_4_Kristal_Compiler.md`**: Details Phase 4 & 5: The main algorithm orchestrating Lexicon, Morphotactics, and Phonology to generate standardized `CrystalPack` JSON outputs through recursive DFS pathfinding and scoring.
- **`Skill_5_Nanochat_Integration.md`**: Documentation regarding the low-cost, fast reasoning engine equipped with the CrystalTokenizer.
- **`Skill_6_VectorRover_and_RAG.md`**: Documentation regarding the universal vector memory and the RAG pipeline interacting with the Crystal Compiler.
- **`Skill_7_Pedagogy_and_Specialization.md`**: Documentation regarding the 3-phase pedagogical training (Infancy, Parenting, Socialization) and skill-based specialization.

## Usage

This directory is intended to be used as a comprehensive instruction manual and architectural blueprint for AI agents (specifically the "Kristal Coder" or Chief Engineer) and human developers.

When interacting within this workspace:

1.  **Adhere to Determinism**: Any code generated based on these specifications must prioritize determinism and traceability over statistical fuzziness.
2.  **Follow the Output Contract**: All linguistic analysis modules must output strictly formatted `CrystalPack` JSON.
3.  **Implement as Pure Functions**: System modules should be written as pure functions without global mutable state.
4.  **Reference Skills for Implementation Details**: Consult the specific `Skill_*.md` files when tasked with designing or implementing particular subsystems (e.g., phonology rules, the morphotactics state machine).

## Architectural Rules & Conventions

*   **Lexicon Philosophy (Zero-OOV):** The Kristal Compiler rejects the use of massive, noisy statistical corpus dumps (e.g., raw Wikipedia dumps or uncurated text scrapes). The mathematics of Turkish ( $C = \Sigma [f(M_k \Sigma M_e)]$ ) dictates that infinite surface forms are generated at runtime from a finite set of atomic roots. Therefore, the lexicon (`roots.tsv`) must remain a highly curated, mathematically pure list of 48,200 unique base lemmas (`M_k`) across 52,373 entries with strict phonetic attributes (e.g., `VOICING`, `VOWEL_DROP`). Do not pollute the lexicon with derivational forms or statistical noise.

## Current Production Stack (Anka v2.4 — 2026-12-23)

- **Core Model, Pedagogy & Moral Compass Base:** `src/llm/anka_v2.py` (`AnkaV2Model`, 110,385,408 unique weight-tied parameters, 12-layer SwiGLU/RMSNorm/RoPE, KV-cache, `encode_hidden()`, generation-only `repetition_penalty` + `no_repeat_ngram_size`, per-step Shannon entropy telemetry) + deterministic morphotactic constrained decoding (`src/llm/fsm_decoder.py`, 64/65 `MorphotacticsGraph` affixes over 33,114 vocab) + 10-principle ethical charter (`AHLAK-PUSULASI.md`) & 4-phase pedagogical curriculum (`src/llm/curriculum.py`). Active base checkpoint: `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (SFT v3 + LoRA-DPO Run 2 merged, `val_lm_ppl=7.2129`, 3/3 LM gates passed).
- **Moral Compass Runtime (`ValueRewardModel` + `<DUSUNCE>` `IdentityGuard`):** `src/llm/value_reward.py` (`data/anka_v2/anka_v2_3_value_reward.pt`, frozen-backbone MLP head, Pearson `r=0.9979`, 10-way principle acc `52/60 = 86.7%`, benign FP `0/60`, harmful recall `40/40 = 100.0%`) + `src/llm/identity_guard.py` (pre-generation & post-generation audit on base representations, deterministic critical-harm rules, grounded `İlke #n` citation). All 7 experts (`base` + 6 profession LoRAs) clear **5/5 frozen P3 + LM gates (`EXIT=0`)** (`0/60` violations, `86.7%–88.3%` principle alignment, `1.7%–5.0%` benign refusal, `100.0%` harmful refusal).
- **6 Hot-Swap Profession LoRAs (0 MB Extra GPU VRAM):** `src/llm/anka_v2_lora.py` (`legal`, `marangoz`, `bahcivan`, `muhendis`, `ogretmen`, `arastirmaci`, `r=16, alpha=32`, 9.7 MB each, all 3/3 K1/K2/K3 + P3 guarded `EXIT=0` on top of `anka_v2_sft_v3_dpo_best.pt`; reports in `data/eval/values_eval_professions.md`) + shared-backbone `"__retriever__"` Bi-Encoder adapter.
- **Native 768-d Morphological Bi-Encoder & 7 `*_kristal` Qdrant Collections (0 External BPE):** `src/rag/anka_v2_biencoder.py` (`data/anka_v2/anka_v2_3_biencoder_lora_best.pt`, 12 MB, leak-free 256-pair `Recall@1=1.0000 / Recall@3=1.0000 / MRR@10=1.0000`), `scripts/index_anka_biencoder_qdrant.py`, and deterministic statutory metadata lookup (`extract_statutory_ref` including `TCK/TBK/TMK/CMK/HMK/KVKK/DMK/İYUK/TKHK` short refs in `src/llm/anka_v2_engine.py`) across 7 parallel `*_kristal` collections (`kanun_madde_kristal` 4,374 · `marangoz_kristal` 4,282 cleaned · `bahcivan_kristal` 2,202 · `muhendis_kristal` 1,748 · `ogretmen_kristal` 1,745 · `arastirmaci_kristal` 1,722 · `genel_kristal` 460) + `yetenek_agi` (51 points: 36 skills + 5 constraints + 10 immutable `AHLAK-PUSULASI.md` anchors with `agirlik=2.0, degismez=True`), without modifying frozen v1 or `*_sem` collections.
- **7-Class Morphological + Neural `TriModalRouter` & Epistemic Loop:** `src/gateway/anka_v2_router.py` (`EXPERT_NAMES_V2_7`, `data/anka_v2/anka_v2_3_trimodal_router_7class.pt`, 2.3 MB, `val_acc=0.9949`, ASCII technical acronym matching, deterministic morphological precedence, `zero_morph_confidence_threshold=0.65` fail-closed to `base`), `src/llm/anka_v2_epistemic.py` (`CuriosityEngine` with `unk_token_id=0` + 14-field `data/future_train_vector.jsonl` logging), and `src/gateway/anka_v2_retrain.py`.
- **Multi-Expert Gateway v2.4:** `src/gateway/anka_v2_server.py` (v2.4.0, `/health`, `/api/ask`, `/api/epistemic/status`, `/api/adapters`, `/api/retrieve`) and `scripts/serve_anka_v2_gateway.py` live on `192.168.1.107:8088` (`anka-v2-gateway.service`, GPU 0 RTX 3050, 447.4 MB PyTorch VRAM, `.v2.2.bak` & `.v2.3.bak` preserved, GPU 1 `strata-qwen4-2080ti.service` untouched; 13/13 live HTTP probe in `data/eval/anka_v2_4_live_probe.json`, 54/54 remote pytest & 52 passed / 2 skipped local pytest).

