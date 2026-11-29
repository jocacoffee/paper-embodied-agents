# Novelty check (2026-11-27)

## EmbodiedMemory-Bench paper (arXiv 2609.28236, HTML read in full)
- Setting: MLLMs get the episode's OWN multimodal history in context (~42k tokens/episode, GPT-5.4-mini);
  distractor trajectories are inserted within each episode. No pooled cross-episode store, no retrieval-vs-use
  split, no oracle / diluted-oracle condition, no per-probe no-memory split.
- Overlaps with our claims:
  - §6.3: appending more historical RGB lowers SR 36.6 -> 26.2 (raw context does not solve it).
  - §6.6: 400 failures; memory-use errors dominate Passive/Dynamic/Exp.Gen., contextual-reasoning errors
    dominate Interaction Failure; action errors rare.
  - Their Embodied-Memorizer event memory summarizes patterns across corrections; it strongly helps Exp. Gen.
    (+20.7 SR with GPT-5.4-mini), with SFT. This contrasts with our null lessons result (now discussed).
- Not in their paper: lifelong pooled store, retrieval vs store size, diluted oracle, use gap vs
  retrieval gap, prior override.

## Document-RAG prior work added to Related Work (all verified on arXiv/Crossref)
Cuconasu 2024 (related-but-irrelevant passages hurt), Chen 2024 RGB (noise robustness), Longpre 2021 and
Xie 2024 (knowledge conflicts), Mallen 2023 (adaptive retrieval; unassisted competitive on popular facts).

## Framing used in the paper
The three failure modes are known for documents/factual QA. Contribution: measuring them, and their relative
size, for an agent's own episodic experience, where the useful memory concerns another object with the same
habit. Use gap (~0.47-0.53) is about twice the retrieval gap (~0.23) in both planners.
