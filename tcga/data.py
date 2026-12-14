import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tcga.losses import gaussian_reconstruction_loss
from tcga.paths import (
    PROCESSED_DATA_DIR,
    X_PATH,
    METADATA_PATH,
)
from tcga.config import (
    PARTITIONS,
    INPUT_DIM,
)

DATA_ROOT = PROCESSED_DATA_DIR

# DATASET
class TCGADataset(Dataset):
    def __init__(self, X, labels):
        self.X = torch.from_numpy(
            np.asarray(X, dtype=np.float32)
        )
        self.labels = torch.from_numpy(
            np.asarray(labels, dtype=np.int64)
        )
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.labels[idx]

# LOAD DATA
def load_tcga_data():
    """
    Load the processed TCGA expression matrix and metadata.
    Returns:
        X:
            float32 expression matrix.
        metadata:
            DataFrame with sample IDs, patients, labels,
            cancer types, subtypes and partitions.
    """
    if not X_PATH.exists():
        raise FileNotFoundError(
            "Processed expression matrix not found: {}".format(X_PATH)
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Processed metadata not found: {}".format(METADATA_PATH)
        )
    print("Loading TCGA dataset...")
    X = np.load(X_PATH)
    metadata = pd.read_csv(METADATA_PATH)

    # BASIC STRUCTURE CHECKS
    if X.ndim != 2:
        raise ValueError("Expression matrix must be two-dimensional.")
    if X.shape[1] != INPUT_DIM:
        raise ValueError(
            "Expected {} genes, found {}.".format(
                INPUT_DIM,
                X.shape[1],
            )
        )
    if len(X) != len(metadata):
        raise ValueError(
            "Matrix/metadata mismatch: {} vs {}".format(
                len(X),
                len(metadata),
            )
        )
    required_columns = [
        "sampleID",
        "patient",
        "sample_type",
        "cancer_type",
        "subtype",
        "partition",
    ]
    missing_columns = [
        column
        for column in required_columns
        if column not in metadata.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing metadata columns: {}".format(missing_columns)
        )
    non_nullable = [
        "sampleID",
        "patient",
        "sample_type",
        "cancer_type",
        "partition",
    ]
    if metadata[non_nullable].isna().any().any():
        raise ValueError("Missing required metadata values.")
    if metadata["sampleID"].duplicated().any():
        raise ValueError("Duplicate sample IDs.")
    if not np.isfinite(X).all():
        raise ValueError("Expression matrix contains NaN or Inf.")

    # Verify sample labels.
    labels = metadata["sample_type"].map({
        "Normal": 0,
        "Tumour": 1,
    })
    if labels.isna().any():
        raise ValueError("Unknown sample_type values.")
    metadata = metadata.copy()
    metadata["label"] = labels.astype(np.int64)

    # Verify partitions.
    if not set(metadata["partition"].unique()).issubset(PARTITIONS):
        raise ValueError("Unknown partition values.")
    observed_partitions = set(
        metadata["partition"].unique()
    )
    expected_partitions = set(PARTITIONS)
    if observed_partitions != expected_partitions:
        raise ValueError(
            "Unexpected partition assignments. "
            "Expected {}, found {}.".format(
                sorted(expected_partitions),
                sorted(observed_partitions),
            )
        )
    partition_counts = metadata["partition"].value_counts()
    for partition in PARTITIONS:
        actual = int(
            partition_counts.get(partition, 0)
        )
        if actual == 0:
            raise ValueError(
                "Partition '{}' is empty.".format(partition)
            )
    patient_partition_counts = (
        metadata.groupby("patient")["partition"].nunique()
    )
    leaking_patients = patient_partition_counts[
        patient_partition_counts > 1
    ]
    if len(leaking_patients):
        raise ValueError(
            "{} patients occur in multiple partitions.".format(
                len(leaking_patients)
            )
        )
    print("Dataset loaded successfully.")
    print("Samples:", len(X))
    print("Genes:", X.shape[1])
    print("Unique patients:", metadata["patient"].nunique())
    return X, metadata

# CREATE DATASETS
def create_datasets():
    X, metadata = load_tcga_data()
    datasets = {}
    for partition in PARTITIONS:
        mask = (
            metadata["partition"].to_numpy() == partition
        )
        X_part = X[mask]
        y_part = metadata.loc[
            mask,
            "label"
        ].to_numpy()
        datasets[partition] = TCGADataset(
            X_part,
            y_part,
        )
    return datasets, metadata

# CREATE DATALOADERS
def create_dataloaders(
    batch_size=32,
    num_workers=0,
):
    datasets, metadata = create_datasets()
    loaders = {
        "pretrain": DataLoader(
            datasets["pretrain"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "finetune": DataLoader(
            datasets["finetune"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    return loaders, datasets, metadata

# BASIC VALIDATION
def main():
    loaders, datasets, metadata = create_dataloaders(
        batch_size=8
    )
    print("\nPARTITION SUMMARY")
    print("=" * 60)
    for name, dataset in datasets.items():
        labels = dataset.labels.numpy()
        print(
            "{}: {} samples | Normal: {} | Tumour: {}".format(
                name,
                len(dataset),
                (labels == 0).sum(),
                (labels == 1).sum(),
            )
        )
    print("\nFeature dimensions:", datasets["pretrain"].X.shape[1])
    X_batch, y_batch = next(
        iter(loaders["pretrain"])
    )
    print("\nBATCH TEST")
    print("X:", X_batch.shape, X_batch.dtype)
    print("y:", y_batch.shape, y_batch.dtype)
    print("CUDA available:", torch.cuda.is_available())

if __name__ == "__main__":
    main()