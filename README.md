# CSER-Net

Context-Conditioned Semantic Evidence Reasoning for Interpretable Multimodal Sentiment Analysis.

## Primary datasets

- CMU-MOSI
- CMU-MOSEI
- CH-SIMS (original version)

## Core research pipeline

Multimodal sequence encoding
-> preceding-context retrieval
-> context validity estimation
-> semantic concept grounding
-> multimodal evidence extraction
-> evidence reliability and valence
-> sparse semantic evidence graph
-> relation-aware reasoning
-> continuous sentiment prediction
-> interpretable explanation

## Reproducibility principles

- Official dataset splits only
- Continuous regression as the primary task
- No future-context leakage
- Train-only semantic concept discovery
- Five independent random seeds for final results
- Mean ± standard deviation
- Automatic result aggregation
- Reproduced and reported baseline values kept separate
