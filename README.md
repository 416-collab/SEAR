# SEAR

## Environment

| Component | Specification |
|---|---|
| Operating System | Linux |
| Python | 3.10.20 |
| CUDA | 13.2 |
| GPU | NVIDIA GeForce RTX 5090 D v2 |
| GPU Memory | 24 GB per GPU |
| Environment Manager | Conda |

## Dependencies

| Package | Version |
|---|---|
| PyTorch | 2.13.0 |
| Transformers | 5.19.0 |
| NumPy | 2.2.6 |
| SciPy | 1.15.3 |
| Scikit-learn | 1.7.2 |
| Pandas | 2.3.3 |
| Matplotlib | 3.10.9 |
| spaCy | 3.8.16 |
| Jieba | 0.42.1 |
| Hugging Face Hub | 1.33.0 |
| Tokenizers | 0.23.2 |
| PyYAML | 6.0.3 |
| tqdm | 4.70.1 |

## Dataset Sources

| Dataset | Language | Feature File | Source |
|---|---|---|---|
| CH-SIMS | Chinese | unaligned_39.pkl | [MMSA](https://github.com/thuiar/MMSA) |
| CMU-MOSI | English | unaligned_50.pkl | [MMSA](https://github.com/thuiar/MMSA) |
| CMU-MOSEI | English | unaligned_50.pkl | [MMSA](https://github.com/thuiar/MMSA) |

Original CMU-MOSI and CMU-MOSEI datasets: [CMU Multimodal SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK).

Datasets should be obtained from their respective sources in accordance with their original access and licensing conditions.
