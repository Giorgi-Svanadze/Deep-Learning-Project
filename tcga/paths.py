import os
from pathlib import Path

# PROJECT ROOTS
TCGA_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = TCGA_ROOT.parent

# DATA DIRECTORIES
DATA_DIR = Path(
    os.environ.get(
        "TCGA_DATA_DIR",
        str(TCGA_ROOT / "data"),
    )
).expanduser().resolve()
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = Path(
    os.environ.get(
        "TCGA_PROCESSED_DATA_DIR",
        str(DATA_DIR / "processed"),
    )
).expanduser().resolve()

# RAW DATA FILES
EXPRESSION_FILE = RAW_DATA_DIR / "mRNA_coding.omics.parquet"
LABEL_FILE = RAW_DATA_DIR / "label.parquet"
SAMPLE_PARTITION_FILE = RAW_DATA_DIR / "tcga_partitions.csv"
PATIENT_PARTITION_FILE = RAW_DATA_DIR / "tcga_patient_partitions.csv"

# PROCESSED DATA FILES
X_PATH = PROCESSED_DATA_DIR / "X.npy"
METADATA_PATH = PROCESSED_DATA_DIR / "metadata.csv"
SCALER_PATH = PROCESSED_DATA_DIR / "scaler.npz"
GENE_NAMES_PATH = PROCESSED_DATA_DIR / "gene_names.txt"
PREPROCESSING_INFO_PATH = PROCESSED_DATA_DIR / "preprocessing_info.txt"

# RESULTS
RESULTS_DIR = Path(
    os.environ.get(
        "TCGA_RESULTS_DIR",
        str(TCGA_ROOT / "results"),
    )
).expanduser().resolve()
PRETRAINING_DIR = RESULTS_DIR / "pretraining"
FINETUNING_DIR = RESULTS_DIR / "finetuning"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
BASELINES_DIR = RESULTS_DIR / "baselines"

# REPORTS
REPORTS_DIR = Path(
    os.environ.get(
        "TCGA_REPORTS_DIR",
        str(TCGA_ROOT / "reports"),
    )
).expanduser().resolve()
FIGURES_DIR = REPORTS_DIR / "figures"

# NOTEBOOKS
NOTEBOOKS_DIR = TCGA_ROOT / "notebooks"

# RUN DIRECTORIES
def finetuning_run_dir(model_key, seed):
    return FINETUNING_DIR / model_key / "seed{}".format(int(seed))
def baseline_run_dir(task, seed):
    return BASELINES_DIR / task / "seed{}".format(int(seed))
def bootstrap_run_dir(seed):
    return EVALUATION_DIR / "bootstrap_comparison" / "seed{}".format(int(seed))