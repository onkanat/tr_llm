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

## Current Production Stack (Anka v2.2 — 2026-12-14)

- **Core Model & FSM Decoding:** `src/llm/anka_v2.py` (`AnkaV2Model`, 110,385,408 unique weight-tied parameters, 12-layer SwiGLU/RMSNorm/RoPE, KV-cache, `encode_hidden()`, generation-only `repetition_penalty` + `no_repeat_ngram_size`, per-step Shannon entropy telemetry) + deterministic morphotactic constrained decoding (`src/llm/fsm_decoder.py`, 64/65 `MorphotacticsGraph` affixes over 33,114 vocab). Active checkpoint: `data/anka_v2/anka_v2_sft_v2_best.pt` (`val_sft_ce=1.4509`, `val_lm_ppl=7.0273`, 3/3 gates passed).
- **Hot-Swap Domain LoRAs:** `src/llm/anka_v2_lora.py` (`legal`, `marangoz`, `bahcivan`, `r=16, alpha=32`, 9.7 MB each, all 3/3 gates passed on top of `sft_v2`) + shared-backbone `"__retriever__"` Bi-Encoder adapter.
- **Native 768-d Morphological Bi-Encoder & `*_kristal` RAG (0 External BPE):** `src/rag/anka_v2_biencoder.py` (`data/anka_v2/anka_v2_biencoder_lora_best.pt`, 12 MB, `morph_gate=0.745`, leak-free 256-pair A/B vs E5-base `Recall@1=0.9883 / Recall@3=1.0000 / MRR@10=0.9941`, `1.0449×` E5 in `data/eval/anka_v2_biencoder_ab.json`), `scripts/index_anka_biencoder_qdrant.py`, and deterministic statutory metadata lookup (`extract_statutory_ref` including `TCK/TBK/TMK/CMK/HMK/KVKK/DMK/İYUK/TKHK` short refs in `src/llm/anka_v2_engine.py`) across 4 parallel `*_kristal` Qdrant collections (`kanun_madde_kristal` 4,373 · `marangoz_kristal` 4,349 · `bahcivan_kristal` 2,202 · `genel_kristal` 460) without modifying frozen v1 or `*_sem` collections.
- **Morphological + Neural `TriModalRouter` & Epistemic Loop:** `src/gateway/anka_v2_router.py` (`data/anka_v2/anka_v2_trimodal_router.pt`, 2.3 MB, `val_acc=0.9930`, `zero_morph_confidence_threshold=0.65` fail-closed to `base`), `src/llm/anka_v2_epistemic.py` (`CuriosityEngine` with `unk_token_id=0` + 14-field `data/future_train_vector.jsonl` logging), and `src/gateway/anka_v2_retrain.py` (continuous LoRA refresh).
- **Multi-Expert Gateway v2.2:** `src/gateway/anka_v2_server.py` (v2.2.0, `/health`, `/api/ask`, `/api/epistemic/status`) and `scripts/serve_anka_v2_gateway.py` live on `192.168.1.107:8088` (`anka-v2-gateway.service`, GPU 0 RTX 3050, 440.0 MB VRAM, 8s startup, 8/8 GPU probe in `data/eval/anka_v2_2_convergence_live_probe.json` & 37/37 remote pytest passed).

