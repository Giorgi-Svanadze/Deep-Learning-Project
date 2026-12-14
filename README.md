# TCGA – Hyperbolic Normalizing Flows

This project adapts the original [HyperbolicNF](https://github.com/joeybose/HyperbolicNF) implementation to TCGA gene-expression data.

It compares four variational autoencoder architectures:
- Euclidean VAE
- Euclidean VAE with RealNVP
- Hyperbolic VAE
- Hyperbolic VAE with TangentRealNVP

The objective is to learn 32-dimensional latent representations from gene-expression data and evaluate them on cancer-type and cancer-subtype classification tasks.

## Setup

Clone the original repository:

```bash
git clone https://github.com/joeybose/HyperbolicNF.git
```

Place the entire `tcga/` project directory inside the cloned repository:

```text
HyperbolicNF/
├── tcga/
│   ├── data/
│   │   └── raw/
│   ├── models/
│   └── ...
├── models/
└── ...
```

The project depends on the original repository's implementations and should not be run as a standalone directory.

## Conda Environments

Two separate Conda environments are required:

| Environment | Dependencies | Purpose |
|---|---|---|
| `hyperbolicnf-gpu` | Python 3.7.12, PyTorch 1.8.1, CUDA 11.1 | Model pretraining and fine-tuning |
| `tcga` | Modern Python environment | Preprocessing, baselines, evaluation, statistics and reporting |

Both environments must be installed before running the complete pipeline.

## Dataset

The TCGA datasets must be provided separately.

Place the two required Parquet files (gene-expression data and sample metadata) inside:

```text
tcga/data/raw/
```

The preprocessing pipeline reads the raw files from this directory. Generated datasets, checkpoints and experiment outputs are stored separately.

## Running

Open the TCGA workflow notebook and execute its cells in order.

The notebook orchestrates the pipeline, running each stage in its appropriate Conda environment. In particular, neural model pretraining and fine-tuning require the legacy `hyperbolicnf-gpu` environment.

Check that both environments are available before starting the workflow.
