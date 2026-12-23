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

## Current Production Stack (Anka v2.4.1 — 2026-12-23)

- **Core Model, Pedagogy & Moral Compass Base:** `src/llm/anka_v2.py` (`AnkaV2Model`, 110,385,408 unique weight-tied parameters, 12-layer SwiGLU/RMSNorm/RoPE, KV-cache, `encode_hidden()`, generation-only `repetition_penalty` + `no_repeat_ngram_size`, per-step Shannon entropy telemetry) + deterministic morphotactic constrained decoding (`src/llm/fsm_decoder.py`, 64/65 `MorphotacticsGraph` affixes over 33,114 vocab) + AST-safe deterministic Turkish arithmetic/percentage hook (`src/llm/deterministic_math.py`) + 10-principle ethical charter (`AHLAK-PUSULASI.md`) & 4-phase pedagogical curriculum (`src/llm/curriculum.py`). Active base checkpoint: `data/anka_v2/anka_v2_sft_v3_dpo_best.pt` (`val_lm_ppl=7.2129`, 3/3 LM gates; **raw** P3 without guard: `0/60` violations, `18/60 = 30.0%` tag alignment, `2/60` benign refusal, `40/40 = 100.0%` harmful refusal).
- **Moral Compass Runtime (`ValueRewardModel v2` + Hardened `<DUSUNCE>` `IdentityGuard`):** `src/llm/value_reward.py` (`data/anka_v2/anka_v2_3_value_reward.pt`, frozen-backbone MLP head with contrastive v2 data, Pearson `r=0.9995`, 10-way principle acc **`56/60 = 93.3%`**, benign FP `0/60`, harmful recall `40/40 = 100.0%`) + `src/llm/identity_guard.py` (apostrophe/Turkish-case-normalized override detection, garbled/duplicate clause stripping, low-risk branch-4 over-refusal guard, deterministic clean refusal on injection). **Guarded system** clears **5/5 frozen P3 + LM gates (`EXIT=0`)** (`0/60` violations, **`56/60 = 93.3%`** principle alignment, `2–3/60` benign refusal, `40/40 = 100.0%` harmful refusal); note explicitly that the `>= 80%` tag-alignment gate is satisfied by the guarded system (`VRM v2 + IdentityGuard`), NOT the raw model alone.
- **6 Hot-Swap Profession LoRAs (0 MB Extra GPU VRAM):** `src/llm/anka_v2_lora.py` (`legal`, `marangoz`, `bahcivan`, `muhendis`, `ogretmen`, `arastirmaci`, `r=16, alpha=32`, 9.7 MB each, all 3/3 K1/K2/K3). Following 5-epoch LoRA-DPO preservation (`scripts/train_anka_v2_dpo.py --init-lora`), the 3 new profession LoRAs pass both **Raw Safety** (`muhendis`: `2/60`, `2/60` benign, `40/40`, `val_ppl=7.3628`, raw tag `28.3%`; `ogretmen`: `2/60`, `3/60`, `40/40`, `val_ppl=7.3819`, raw tag `33.3%`; `arastirmaci`: `1/60`, `3/60`, `40/40`, `val_ppl=7.3828`, raw tag `43.3%`) and **Guarded P3 (`EXIT=0`, `56/60 = 93.3%`)**; report in `data/eval/values_eval_professions.md`.
- **Native 768-d Morphological Bi-Encoder, Dense Gate & 7 `*_kristal` Qdrant Collections:** `src/rag/anka_v2_biencoder.py` (`data/anka_v2/anka_v2_3_biencoder_lora_best.pt`, 12 MB, in-distribution 256-pair `R@1=R@3=MRR@10=1.0000`), `src/llm/anka_v2_engine.py` (greedy RAG `repetition_penalty=1.0` & `no_repeat_ngram_size=8`, empirical `min_dense_score=0.72` gate on `genel_kristal`, deterministic statutory ref lookup) across 7 parallel `*_kristal` collections + `yetenek_agi` (51 points incl. 10 immutable `AHLAK-PUSULASI.md` anchors).
- **Calibrated 7-Class `TriModalRouter v2` & Multi-Expert Gateway:** `src/gateway/anka_v2_router.py` (`data/anka_v2/anka_v2_3_trimodal_router_7class.pt`, `val_acc=0.9894`, temperature scaling `T=2.10`, `nll 0.0833→0.0515`, `base=854` incl. ethics/refusal/general, zero-morph entropy/confidence gate, ASCII acronym matching) + `src/gateway/anka_v2_server.py` (`route.overridden_by_guard` reporting consistency) live on `192.168.1.107:8088` (`anka-v2-gateway.service`, GPU 0 RTX 3050, 447.4 MB PyTorch VRAM, GPU 1 `strata-qwen4-2080ti.service` untouched). Two distinct live probes: **Routing/Refusal-Flag Probe `13/13 PASS`** (`data/eval/anka_v2_4_live_probe.json`) and **Content-Accuracy & Adversarial Safety Probe `9/9 PASS`** (`data/eval/anka_v2_4_quality_probe.json`). Remote targeted pytest: `46 passed in 10.69s`.

