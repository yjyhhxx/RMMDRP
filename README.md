# RMMDRP: Multi-Omics Drug Response Prediction

RMMDRP integrates multi-omics profiles of cancer cell lines (gene expression, genomic mutation, and DNA methylation) with drug molecular fingerprints (Morgan) to predict anti-cancer drug response as a binary classification task (sensitive vs. resistant) via a Bidirectional Attention Network (BAN).

## Project Structure

```
RMMDRP/
├── main.py                  # Training entry point (lightweight orchestration only)
├── requirements.txt         # Python dependencies
├── rmmdrp/                  # Core package
│   ├── config.py            # yacs configuration: paths, data, training, and model hyperparameters
│   ├── data/
│   │   ├── loader.py        # Raw data loading (IC50 binarization, omics features, drug fingerprints)
│   │   └── dataset.py       # PairDataset / make_collate_fn / build_dataloaders
│   ├── models/
│   │   ├── ban.py           # BAN attention layers (BANLayer / FCNet)
│   │   └── model.py         # RMMDRP model (drug encoder, tri-modal VAE fusion, BAN, MLP)
│   ├── training/
│   │   └── trainer.py       # Trainer: train_epoch / evaluate
│   └── utils/
│       ├── logging.py       # setup_logger
│       ├── metrics.py       # set_seed
│       └── plotting.py      # plot_results (training curves)
├── data/gdsc_preprocessed/  # Datasets (IC50, omics features, Morgan fingerprints)
├── log/                     # Runtime logs (generated automatically)
└── output_dir/              # Results (generated automatically)
```

## Model Architecture

![RMMDRP Framework](RMMDRP.png)

The framework consists of three core components:

1. **Drug Representation Module**: Encodes Morgan fingerprints (2,048-dimensional) into dense embedding vectors.
2. **Cell Line Representation Module**: Fuses the three omics features (expression, mutation, methylation) through a VAE-based fusion mechanism.
3. **Cross-Modal Attention Module**: Employs a Bidirectional Attention Network (BAN) to capture drug–cell line interactions and produce binary classification logits.

## Installation

```bash
conda create -n bandrp python=3.9 -y
conda activate bandrp
pip install -r requirements.txt
```

## Quick Start

```bash
conda activate bandrp
python main.py
```

Training outputs:

| Path | Description |
|---|---|
| `log/train.log` | Training logs |
| `output_dir/results.csv` | Per-epoch evaluation results for train/test/val (epoch, dataset, loss, loss_kl, acc) |
| `output_dir/training_curves.png` | Loss and accuracy curves |
| `output_dir/best_model.pth` | Best-performing model checkpoint (overwritten upon improvement) |

## TCGA External Evaluation

Evaluate the models trained with multiple random seeds on the TCGA clinical
dataset (see `/workspace/KDRUG/TCGA_DATASET.md`):

```bash
bash run.sh                                          # train all seeds (saves best_model_seed_<seed>.pth)
python evaluate_tcga.py --seeds 42 67 114 514 1919   # ROC/PR curves + metrics -> output_dir/
```

Outputs: `output_dir/tcga_roc_seed_<seed>.png`, `output_dir/tcga_pr_seed_<seed>.png`,
`output_dir/tcga_roc_all_seeds.png`, `output_dir/tcga_pr_all_seeds.png`,
`output_dir/tcga_metrics.csv`.

## Configuration

All tunable parameters are centralized in `rmmdrp/config.py`, including data paths, the data-splitting strategy, batch size, number of epochs, learning rate, the α/β loss weights, and model architecture dimensions.

## Data Requirements

- **Cell line multi-omics**: gene expression, genomic mutation, DNA methylation.
- **Drug molecular fingerprints**: Morgan fingerprints.
- **Drug response**: a cell line–drug IC50 matrix, binarized at the median IC50 during loading (sensitive/resistant).

## Citation

If you use this work in your research, please cite:

```
@article{BANDRP,
  title={BANDRP: A Bidirectional Attention Network for Multi-Omics Drug Response Prediction},
  author={},
  year={2024}
}
```
