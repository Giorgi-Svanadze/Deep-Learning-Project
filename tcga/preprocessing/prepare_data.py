import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tcga.config import (
    SEED,
    INPUT_DIM,
    N_CLASSES,
)
from tcga.paths import (
    EXPRESSION_FILE,
    LABEL_FILE,
    PROCESSED_DATA_DIR,
)

# CONFIGURATION
PARTITION_FRACTIONS = {
    "pretrain": 0.60,
    "finetune": 0.25,
    "test": 0.15,
}
PARTITIONS = (
    "pretrain",
    "finetune",
    "test",
)

# PARTITION GENERATION
def create_patient_partitions(metadata, seed=SEED):
    """
    Generate patient-disjoint partitions using the original
    TCGA partitioning methodology.
    Each patient receives one stratification label:
      - Their tumour cancer type, if tumour samples exist.
      - Normal, if no tumour samples exist.
    Target proportions:
      Pretrain: 60%
      Finetune: 25%
      Test:     15%
    """
    metadata = metadata.copy()
    metadata["patient"] = metadata["patient"].astype(str)

    # Generate one stratification label per patient
    def get_patient_label(group):
        tumour_types = group.loc[
            group["sample_type"] == "Tumour",
            "cancer_type"
        ].dropna().astype(str).unique()
        if len(tumour_types) > 1:
            raise ValueError(
                "Patient has multiple tumour cancer types: {}".format(
                    group["patient"].iloc[0]
                )
            )
        if len(tumour_types) == 1:
            return tumour_types[0]
        return "Normal"
    patient_labels = (
        metadata.groupby("patient")
        .apply(get_patient_label)
        .rename("stratification_label")
        .reset_index()
    )
    print("\nPATIENT STRATIFICATION")
    print("=" * 60)
    print("Patients:", len(patient_labels))
    print(
        patient_labels["stratification_label"]
        .value_counts()
        .to_string()
    )

    # Validate stratification feasibility
    class_counts = patient_labels[
        "stratification_label"
    ].value_counts()
    if class_counts.min() < 3:
        raise ValueError(
            "Insufficient patients for stratified partitioning:\n{}"
            .format(class_counts.to_string())
        )

    # First split: 85% development, 15% test
    development, test = train_test_split(
        patient_labels,
        test_size=0.15,
        random_state=seed,
        stratify=patient_labels["stratification_label"],
    )

    # Second split: 60% pretrain, 25% finetune
    pretrain, finetune = train_test_split(
        development,
        test_size=25 / 85,
        random_state=seed,
        stratify=development["stratification_label"],
    )

    # Assign partitions
    pretrain = pretrain.assign(partition="pretrain")
    finetune = finetune.assign(partition="finetune")
    test = test.assign(partition="test")
    partitions = pd.concat(
        [pretrain, finetune, test],
        ignore_index=True,
    )

    # Attach assignments to individual samples
    partition_mapping = partitions[
        ["patient", "partition"]
    ]
    metadata = metadata.merge(
        partition_mapping,
        on="patient",
        how="left",
        validate="many_to_one",
    )
    if metadata["partition"].isna().any():
        raise RuntimeError(
            "Some samples were not assigned to partitions."
        )

    # Verify patient independence
    assert partitions["patient"].nunique() == len(partitions)
    assert not (
        metadata.groupby("patient")["partition"].nunique() > 1
    ).any()

    # Report results
    print("\n=== PATIENT DISTRIBUTION ===")
    print(
        partitions["partition"].value_counts().to_string()
    )
    print("\n=== SAMPLE DISTRIBUTION ===")
    print(
        metadata["partition"].value_counts().to_string()
    )
    print("\n=== CANCER TYPE DISTRIBUTION ===")
    print(
        pd.crosstab(
            metadata["partition"],
            metadata["cancer_type"],
        ).to_string()
    )
    print("\n=== STRATIFICATION DISTRIBUTION ===")
    print(
        pd.crosstab(
            partitions["stratification_label"],
            partitions["partition"],
        ).to_string()
    )
    print("\nNo patient leakage detected.")
    return metadata


# MAIN PREPROCESSING
def main():
    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    # Load expression matrix
    if not EXPRESSION_FILE.exists():
        raise FileNotFoundError(EXPRESSION_FILE)
    if not LABEL_FILE.exists():
        raise FileNotFoundError(LABEL_FILE)
    print("Loading expression matrix...")
    expression = pd.read_parquet(
        EXPRESSION_FILE
    )
    if "caseID" not in expression.columns:
        raise ValueError(
            "Expression file has no caseID column."
        )
    gene_names = [
        column
        for column in expression.columns
        if column != "caseID"
    ]
    if len(gene_names) != INPUT_DIM:
        raise ValueError(
            "Expected {} genes, found {}.".format(
                INPUT_DIM,
                len(gene_names),
            )
        )
    print("Expression shape:", expression.shape)
    print("Gene count:", len(gene_names))

    # Generate sample identifiers
    if expression["caseID"].isna().any():
        raise ValueError(
            "Missing expression case IDs."
        )
    expression["sampleID"] = (
        expression["caseID"]
        .astype(str)
        .str.split("-")
        .str[:4]
        .str.join("-")
    )
    if expression["sampleID"].duplicated().any():
        raise ValueError(
            "Duplicate expression sample IDs."
        )
    expression_samples = expression[
        ["sampleID"]
    ].copy()

    # Load labels
    print("\nLoading label metadata...")
    labels = pd.read_parquet(
        LABEL_FILE
    )
    required_label_columns = [
        "sampleID",
        "patient",
        "sample_type",
        "cancer_type",
        "subtype",
    ]
    missing = (
        set(required_label_columns)
        - set(labels.columns)
    )
    if missing:
        raise ValueError(
            "Label file is missing columns: {}".format(
                sorted(missing)
            )
        )
    labels = labels[
        required_label_columns
    ].copy()
    if labels["sampleID"].duplicated().any():
        raise ValueError(
            "Duplicate label sample IDs."
        )

    # Match expression samples with metadata
    print("\nMatching expression samples with labels...")
    metadata = expression_samples.merge(
        labels,
        on="sampleID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = metadata["_merge"] != "both"
    if unmatched.any():
        examples = (
            metadata.loc[unmatched, "sampleID"]
            .head(10)
            .tolist()
        )
        raise ValueError(
            "{} expression samples have no matching labels. "
            "Examples: {}".format(
                unmatched.sum(),
                examples,
            )
        )
    metadata = metadata.drop(
        columns=["_merge"]
    )
    required_nonnullable = [
        "sampleID",
        "patient",
        "sample_type",
        "cancer_type",
    ]
    if metadata[required_nonnullable].isna().any().any():
        raise ValueError(
            "Missing required metadata after joining."
        )
    metadata["patient"] = (
        metadata["patient"]
        .astype(str)
        .str.strip()
    )
    if metadata["patient"].eq("").any():
        raise ValueError(
            "Empty patient identifiers found."
        )
    print("Matched samples:", len(metadata))
    print("Unique patients:", metadata["patient"].nunique())

    # Generate fresh patient-level partitions
    metadata = create_patient_partitions(
        metadata,
        seed=SEED,
    )

    # Save partition manifests
    patient_partitions = (
        metadata[
            ["patient", "partition"]
        ]
        .drop_duplicates()
        .sort_values("patient")
        .reset_index(drop=True)
    )
    sample_partitions = (
        metadata[
            ["sampleID", "patient", "partition"]
        ]
        .copy()
    )
    patient_partitions.to_csv(
        PROCESSED_DATA_DIR / "patient_partitions.csv",
        index=False,
    )
    sample_partitions.to_csv(
        PROCESSED_DATA_DIR / "sample_partitions.csv",
        index=False,
    )

    # Extract expression values
    print("\nExtracting expression values...")
    X = expression[
        gene_names
    ].to_numpy(
        dtype=np.float32
    )
    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite expression values."
        )
    if (X < 0).any():
        raise ValueError(
            "Negative expression values found; log1p is unsafe."
        )

    # Log transform
    print("Applying log1p...")
    X = np.log1p(X)

    # Fit scaler on pretraining partition only
    pretrain_mask = (
        metadata["partition"].to_numpy()
        == "pretrain"
    )
    if pretrain_mask.sum() == 0:
        raise ValueError(
            "No pretraining samples."
        )
    print("\nCalculating pretraining statistics...")
    mean = X[pretrain_mask].mean(
        axis=0,
        dtype=np.float64,
    )
    std = X[pretrain_mask].std(
        axis=0,
        dtype=np.float64,
    )
    constant_genes = std < 1e-8
    std[constant_genes] = 1.0
    print(
        "Constant genes:",
        constant_genes.sum(),
    )

    # Standardize
    print("Standardizing...")
    X = (
        X - mean.astype(np.float32)
    ) / std.astype(np.float32)
    X = X.astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite standardized values."
        )

    # Save processed dataset
    print("\nSaving processed dataset...")
    np.save(
        PROCESSED_DATA_DIR / "X.npy",
        X,
    )
    metadata.to_csv(
        PROCESSED_DATA_DIR / "metadata.csv",
        index=False,
    )
    np.savez(
        PROCESSED_DATA_DIR / "scaler.npz",
        mean=mean,
        std=std,
    )
    pd.Series(gene_names).to_csv(
        PROCESSED_DATA_DIR / "gene_names.txt",
        index=False,
        header=False,
    )

    # Save preprocessing information
    with open(
        PROCESSED_DATA_DIR / "preprocessing_info.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "Original expression normalization: unknown\n"
        )
        file.write(
            "Transformation: natural logarithm of (x + 1)\n"
        )
        file.write(
            "Standardization: gene-wise z-score\n"
        )
        file.write(
            "Scaler fitting partition: pretrain only\n"
        )
        file.write(
            "Partitioning: patient-level stratified split\n"
        )
        file.write(
            "Partition seed: {}\n".format(SEED)
        )
        file.write(
            "Partition fractions: {}\n".format(
                PARTITION_FRACTIONS
            )
        )
        file.write(
            "Samples: {}\n".format(X.shape[0])
        )
        file.write(
            "Genes: {}\n".format(X.shape[1])
        )
        file.write(
            "Patients: {}\n".format(
                metadata["patient"].nunique()
            )
        )
        file.write(
            "Cancer classes: {}\n".format(
                metadata["cancer_type"].nunique()
            )
        )
        file.write(
            "Constant genes: {}\n".format(
                constant_genes.sum()
            )
        )

    # Final summary
    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED")
    print("=" * 65)
    print("Matrix shape:", X.shape)
    print("Data type:", X.dtype)
    print("Mean:", X.mean())
    print("Standard deviation:", X.std())
    print("Minimum:", X.min())
    print("Maximum:", X.max())
    print("\nOutput:", PROCESSED_DATA_DIR)
    print("\nGenerated partition manifests:")
    print(PROCESSED_DATA_DIR / "patient_partitions.csv")
    print(PROCESSED_DATA_DIR / "sample_partitions.csv")

if __name__ == "__main__":
    main()