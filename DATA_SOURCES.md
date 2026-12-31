# Dataset Sources

## CMU-MOSI

Authoritative source:
CMU-MultiComp-Lab / CMU-MultimodalSDK

Expected standard split:
- Train: 1284
- Validation: 229
- Test: 686
- Total: 2199

The counts above are verification targets, not blindly hard-coded assumptions.

## CMU-MOSEI

Authoritative source:
CMU-MultiComp-Lab / CMU-MultimodalSDK

Expected standard split:
- Train: 16326
- Validation: 1871
- Test: 4659
- Total: 22856

## CH-SIMS

Authoritative source:
THUIAR/MMSA ecosystem

Dataset version:
Original CH-SIMS, not CH-SIMS v2.

Expected standard split:
- Train: 1368
- Validation: 456
- Test: 457
- Total: 2281

## Rules

1. Dataset split membership is determined by authoritative sources.
2. Third-party processed feature files cannot define the split.
3. Any missing sample must be identified by exact sample ID and documented.
4. Train, validation, and test must have zero overlap.
5. Context must come only from preceding utterances within the same discourse/video.
6. Semantic concept discovery uses training transcripts only.
7. Feature normalization statistics are computed from training data only.
8. Every downloaded or derived canonical file receives a SHA-256 checksum.
