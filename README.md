# BANDRP: Bidirectional Attention Network for Drug Response Prediction

A deep learning framework that integrates multi-omics data (gene expression, genomic mutation, DNA methylation) of cancer cell lines with multiple drug molecular fingerprints (ECFP, ESPF, PSFP) for anti-cancer drug response prediction.

## Model Architecture

![BANDRP Framework](RMMDRP.png)

BANDRP consists of three core components:

1. **Drug Representation Module**: Encodes molecular fingerprints (ECFP, ESPF, PSFP) into embedding vectors
2. **Cell Line Representation Module**: Processes multi-omics features (expression, mutation, methylation) with a VAE-based fusion mechanism
3. **Cross-Modal Attention Module**: Uses Bidirectional Attention Network (BAN) to capture drug-cell line interactions for response prediction

## Installation

```bash
pip install torch numpy scikit-learn pandas rdkit scipy
```

## Quick Start

```bash
python main.py
```

## Data Requirements

- **Cell line multi-omics**: Gene expression, genomic mutation, DNA methylation
- **Drug molecular fingerprints**: ECFP, ESPF, PSFP
- **Drug response**: IC50 values between cell lines and drugs

## Citation

If you use BANDRP in your research, please cite:

```
@article{BANDRP,
  title={BANDRP: A Bidirectional Attention Network for Multi-Omics Drug Response Prediction},
  author={},
  year={2024}
}
```
