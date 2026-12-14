import argparse
import json
import warnings
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tcga.config import INPUT_DIM, LATENT_DIM, SEED
from tcga.paths import (
    X_PATH,
    METADATA_PATH,
    PRETRAINING_DIR,
    FINETUNING_DIR,
    BASELINES_DIR,
    EVALUATION_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    finetuning_run_dir,
    baseline_run_dir,
    bootstrap_run_dir,
)

# CONFIGURATION
TABLES_DIR = REPORTS_DIR / "tables"
MODEL_ORDER = [
    "euclidean_vae",
    "euclidean_realnvp",
    "hyperbolic_vae",
    "hyperbolic_tangentrealnvp",
]
MODEL_LABELS = {
    "euclidean_vae": "Euclidean VAE",
    "euclidean_realnvp": "Euclidean + RealNVP",
    "hyperbolic_vae": "Hyperbolic VAE",
    "hyperbolic_tangentrealnvp": "Hyperbolic + TangentRealNVP",
}
BASELINE_LABELS = {
    "raw_logistic": "Raw expression + Logistic",
    "raw_expression": "Raw expression + Logistic",
    "pca_logistic": "PCA + Logistic",
}
BOOTSTRAP_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
]
BRCA_MODEL_ORDER = [
    "raw_expression",
    "euclidean_vae",
    "euclidean_realnvp",
    "hyperbolic_vae",
    "hyperbolic_tangentrealnvp",
]
BRCA_MODEL_LABELS = {
    "raw_expression": "Raw expression",
    **MODEL_LABELS,
}
ACTIVE_SEED = SEED

# GENERAL UTILITIES
WARNINGS = []
GENERATED_FILES = []

def warn(message):
    """Record a missing optional artifact without terminating the run."""
    message = str(message)
    WARNINGS.append(message)
    print("[WARNING]", message)

def ensure_directories():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

def save_table(frame, filename):
    """Save a report table as CSV."""
    if frame is None or frame.empty:
        warn("Skipping empty table: " + filename)
        return
    path = TABLES_DIR / filename
    frame.to_csv(path, index=False)
    GENERATED_FILES.append(str(path))
    print("Saved table:", path)

def save_figure(fig, filename):
    """Save each figure in high-resolution PNG and vector PDF formats."""
    stem = Path(filename).stem
    png_path = FIGURES_DIR / (stem + ".png")
    pdf_path = FIGURES_DIR / (stem + ".pdf")
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    plt.close(fig)
    GENERATED_FILES.extend([
        str(png_path),
        str(pdf_path),
    ])
    print("Saved figure:", png_path)

def load_json(path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

def normalize_name(value):
    """Normalize strings for robust matching of artifact names."""
    return "".join(
        character.lower()
        for character in str(value)
        if character.isalnum()
    )

def short_class_name(name):
    """Shorten TCGA-BLCA to BLCA for plots."""
    name = str(name)
    if name.startswith("TCGA-"):
        return name.replace("TCGA-", "")
    return name

def safe_float(value):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass
    return np.nan

def load_csv_if_exists(path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        warn("Could not read {}: {}".format(path, exc))
        return None

def get_nested_value(data, key):
    """Find a metric in potentially nested JSON summaries."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        for value in data.values():
            result = get_nested_value(value, key)
            if result is not None:
                return result
    return None

# DATASET TABLES AND FIGURES
def load_metadata():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Processed metadata not found: {}".format(METADATA_PATH)
        )
    metadata = pd.read_csv(METADATA_PATH)
    required = [
        "sampleID",
        "patient",
        "sample_type",
        "cancer_type",
        "subtype",
        "partition",
    ]
    missing = set(required) - set(metadata.columns)
    if missing:
        raise ValueError(
            "Missing metadata columns: {}".format(sorted(missing))
        )
    if metadata["sampleID"].duplicated().any():
        raise ValueError("Duplicate sample IDs in metadata.")
    return metadata

def create_dataset_tables(metadata):
    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)
    n_samples = len(metadata)
    n_patients = metadata["patient"].nunique()
    if X_PATH.exists():
        X = np.load(X_PATH, mmap_mode="r")
        if X.ndim != 2:
            raise ValueError("Expected a 2D expression matrix.")
        n_features = X.shape[1]
        if len(X) != n_samples:
            raise ValueError(
                "Expression/metadata mismatch."
            )
        del X
    else:
        n_features = INPUT_DIM
        warn("X.npy unavailable; using INPUT_DIM from config.")
    n_classes = metadata["cancer_type"].nunique()
    cohort = pd.DataFrame([{
        "samples": n_samples,
        "patients": n_patients,
        "genes": n_features,
        "cancer_classes": n_classes,
        "latent_dimension": LATENT_DIM,
        "dimensionality_reduction_factor": (
            float(n_features) / LATENT_DIM
        ),
    }])
    save_table(
        cohort,
        "cohort_summary.csv",
    )

    # Partition counts
    partition_summary = (
        metadata.groupby("partition")
        .agg(
            samples=("sampleID", "count"),
            patients=("patient", "nunique"),
        )
        .reset_index()
    )
    partition_summary["sample_fraction"] = (
        partition_summary["samples"] / n_samples
    )
    save_table(
        partition_summary,
        "partition_summary.csv",
    )

    # Cancer type distribution
    grouped = (
        metadata.groupby(
            ["cancer_type", "partition"]
        )
        .agg(
            samples=("sampleID", "count"),
            patients=("patient", "nunique"),
        )
    )
    cancer_table = grouped.unstack("partition", fill_value=0)
    cancer_table.columns = [
        "{}_{}".format(metric, partition)
        for metric, partition in cancer_table.columns
    ]
    cancer_table = cancer_table.reset_index()
    save_table(
        cancer_table,
        "cancer_type_distribution.csv",
    )

    # Sample type distribution
    sample_type_table = (
        metadata.groupby(["partition", "sample_type"])
        .agg(
            samples=("sampleID", "count"),
            patients=("patient", "nunique"),
        )
        .reset_index()
    )
    save_table(
        sample_type_table,
        "sample_type_distribution.csv",
    )

    # Subtype distribution
    clean_subtype = (
        metadata["subtype"]
        .astype("string")
        .str.strip()
    )
    metadata = metadata.copy()
    metadata["subtype_clean"] = clean_subtype.mask(
        clean_subtype.eq("")
    )
    subtype_data = metadata[
        metadata["subtype_clean"].notna()
    ].copy()
    subtype_table = (
        subtype_data.groupby(
            ["subtype_clean", "partition"],
            dropna=False,
        )
        .agg(
            samples=("sampleID", "count"),
            patients=("patient", "nunique"),
        )
        .reset_index()
    )
    save_table(
        subtype_table,
        "subtype_distribution.csv",
    )
    return metadata, cancer_table, partition_summary

def plot_dataset_composition(
    metadata,
    cancer_table,
    partition_summary,
):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(17, 7),
    )

    # Partition sizes
    axes[0].bar(
        partition_summary["partition"],
        partition_summary["samples"],
    )
    axes[0].set_title("Samples per partition")
    axes[0].set_ylabel("Number of samples")
    axes[0].grid(axis="y", alpha=0.25)
    for index, row in partition_summary.iterrows():
        axes[0].text(
            index,
            row["samples"],
            str(row["samples"]),
            ha="center",
            va="bottom",
        )

    # Cancer type distribution
    plot_data = metadata.pivot_table(
        index="cancer_type",
        columns="partition",
        values="sampleID",
        aggfunc="count",
        fill_value=0,
    )
    plot_data["total"] = plot_data.sum(axis=1)
    plot_data = plot_data.sort_values("total")
    plot_data = plot_data.drop(columns="total")
    plot_data.plot(
        kind="barh",
        stacked=True,
        ax=axes[1],
        width=0.8,
    )
    axes[1].set_title("Cancer type distribution")
    axes[1].set_xlabel("Number of samples")
    axes[1].set_ylabel("")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(title="Partition")
    fig.tight_layout()
    save_figure(
        fig,
        "dataset_composition.png",
    )

# PRETRAINING
def load_pretraining_histories():
    histories = {}
    for model_key in MODEL_ORDER:
        path = (
            PRETRAINING_DIR
            / model_key
            / "history.csv"
        )
        frame = load_csv_if_exists(path)
        if frame is None:
            warn("Missing pretraining history: " + str(path))
            continue
        required = [
            "epoch",
            "train_loss",
            "val_loss",
        ]
        if not set(required).issubset(frame.columns):
            warn(
                "Unexpected pretraining history columns: "
                + str(path)
            )
            continue
        histories[model_key] = frame.sort_values("epoch")
    return histories

def create_pretraining_summary(histories):
    rows = []
    for model_key, frame in histories.items():
        best_idx = frame["val_loss"].idxmin()
        best = frame.loc[best_idx]
        last = frame.iloc[-1]
        rows.append({
            "model": MODEL_LABELS[model_key],
            "best_epoch": int(best["epoch"]),
            "best_validation_loss": float(best["val_loss"]),
            "train_loss_at_best_epoch": float(best["train_loss"]),
            "final_epoch": int(last["epoch"]),
            "final_train_loss": float(last["train_loss"]),
            "final_validation_loss": float(last["val_loss"]),
        })
    result = pd.DataFrame(rows)
    save_table(
        result,
        "pretraining_summary.csv",
    )
    return result

def plot_pretraining_losses(histories):
    if not histories:
        warn("No pretraining histories available.")
        return
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 5),
        sharey=True,
    )
    colors = plt.get_cmap("tab10")
    for index, model_key in enumerate(MODEL_ORDER):
        if model_key not in histories:
            continue
        frame = histories[model_key]
        label = MODEL_LABELS[model_key]
        color = colors(index)
        axes[0].plot(
            frame["epoch"],
            frame["train_loss"],
            linestyle="--",
            color=color,
            label=label,
        )
        axes[0].plot(
            frame["epoch"],
            frame["val_loss"],
            linestyle="-",
            color=color,
            label=label,
        )
        axes[1].plot(
            frame["epoch"],
            frame["val_loss"],
            color=color,
            label=label,
        )
    axes[0].set_title("Training and validation ELBO")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Negative ELBO")
    axes[0].grid(alpha=0.25)
    axes[1].set_title("Validation ELBO")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        "pretraining_loss_curves.png",
    )

def plot_pretraining_components(histories):
    if not histories:
        return
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )
    colors = plt.get_cmap("tab10")
    for index, model_key in enumerate(MODEL_ORDER):
        if model_key not in histories:
            continue
        frame = histories[model_key]
        color = colors(index)
        label = MODEL_LABELS[model_key]
        if "val_reconstruction" in frame.columns:
            axes[0].plot(
                frame["epoch"],
                frame["val_reconstruction"],
                color=color,
                label=label,
            )
        if "val_kl" in frame.columns:
            axes[1].plot(
                frame["epoch"],
                frame["val_kl"],
                color=color,
                label=label,
            )
    axes[0].set_title("Validation reconstruction loss")
    axes[1].set_title("Validation KL divergence")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        "pretraining_components.png",
    )

# FINETUNING
def load_finetuning_histories():
    histories = {}
    for model_key in MODEL_ORDER:
        model_dir = finetuning_run_dir(
            model_key,
            ACTIVE_SEED,
        )
        stages = {
            "frozen_encoder": (
                model_dir / "frozen_encoder_best_history.csv"
            ),
            "encoder_finetuning": (
                model_dir / "finetuned_encoder_best_history.csv"
            ),
        }
        for stage, path in stages.items():
            frame = load_csv_if_exists(path)
            if frame is not None:
                histories[(model_key, stage)] = (
                    frame.sort_values("epoch")
                )
    return histories

def create_finetuning_summary(histories):
    rows = []
    for model_key in MODEL_ORDER:
        row = {
            "model": MODEL_LABELS[model_key],
        }
        for stage in [
            "frozen_encoder",
            "encoder_finetuning",
        ]:
            frame = histories.get((model_key, stage))
            if frame is None:
                continue
            if "val_balanced_accuracy" in frame.columns:
                idx = frame["val_balanced_accuracy"].idxmax()
                best = frame.loc[idx]
                row[stage + "_best_epoch"] = int(best["epoch"])
                row[stage + "_val_balanced_accuracy"] = float(
                    best["val_balanced_accuracy"]
                )
                if "val_macro_f1" in frame.columns:
                    row[stage + "_val_macro_f1"] = float(
                        best["val_macro_f1"]
                    )
        summary = load_json(
            finetuning_run_dir(
                model_key,
                ACTIVE_SEED,
            ) / "summary.json"
        )
        if summary:
            row["selected_stage"] = summary.get(
                "selected_stage"
            )
        rows.append(row)
    result = pd.DataFrame(rows)
    save_table(
        result,
        "finetuning_validation_summary.csv",
    )
    return result

def plot_finetuning_histories(histories):
    if not histories:
        warn("No fine-tuning histories available.")
        return
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9),
        sharex=False,
        sharey=True,
    )
    panels = [
        ("frozen_encoder", "val_balanced_accuracy",
         "Frozen encoder: balanced accuracy"),
        ("encoder_finetuning", "val_balanced_accuracy",
         "Encoder fine-tuning: balanced accuracy"),
        ("frozen_encoder", "val_macro_f1",
         "Frozen encoder: macro-F1"),
        ("encoder_finetuning", "val_macro_f1",
         "Encoder fine-tuning: macro-F1"),
    ]
    colors = plt.get_cmap("tab10")
    for ax, (stage, metric, title) in zip(
        axes.flat,
        panels,
    ):
        for index, model_key in enumerate(MODEL_ORDER):
            frame = histories.get((model_key, stage))
            if frame is None or metric not in frame.columns:
                continue
            ax.plot(
                frame["epoch"],
                frame[metric],
                color=colors(index),
                label=MODEL_LABELS[model_key],
            )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(
        fig,
        "finetuning_validation_curves.png",
    )

# PREDICTION ARCHIVES AND METRICS
def load_predictions(path, canonical_classes=None):
    if not path.exists():
        return None
    try:
        data = np.load(path, allow_pickle=True)
    except Exception as exc:
        warn("Could not load predictions {}: {}".format(path, exc))
        return None
    required = ["y_true", "y_pred"]
    if not set(required).issubset(data.files):
        warn("Incomplete prediction archive: " + str(path))
        return None
    y_true = np.asarray(data["y_true"])
    y_pred = np.asarray(data["y_pred"])
    if "class_names" in data.files:
        class_names = [
            str(value)
            for value in data["class_names"].tolist()
        ]
    else:
        warn("No class_names in: " + str(path))
        return None
    if canonical_classes is None:
        canonical_classes = class_names
    canonical_classes = list(canonical_classes)
    if set(class_names) != set(canonical_classes):
        warn(
            "Class mismatch in prediction file: {}".format(path)
        )
        return None
    class_to_idx = {
        name: index
        for index, name in enumerate(canonical_classes)
    }

    def convert_labels(values):
        result = []
        for value in values:
            if isinstance(value, (str, np.str_)):
                name = str(value)
            else:
                index = int(value)
                if index < 0 or index >= len(class_names):
                    raise ValueError("Invalid class index.")
                name = class_names[index]
            result.append(class_to_idx[name])
        return np.asarray(result, dtype=np.int64)
    y_true = convert_labels(y_true)
    y_pred = convert_labels(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("Prediction arrays have different lengths.")
    sample_ids = None
    patient_ids = None
    if "sample_ids" in data.files:
        sample_ids = data["sample_ids"].astype(str)
    elif "sampleID" in data.files:
        sample_ids = data["sampleID"].astype(str)
    if "patient_ids" in data.files:
        patient_ids = data["patient_ids"].astype(str)
    elif "patient" in data.files:
        patient_ids = data["patient"].astype(str)
    if sample_ids is not None and len(sample_ids) != len(y_true):
        raise ValueError("sample_ids/prediction length mismatch.")
    if patient_ids is not None and len(patient_ids) != len(y_true):
        raise ValueError("patient_ids/prediction length mismatch.")
    return {
        "path": str(path),
        "y_true": y_true,
        "y_pred": y_pred,
        "class_names": canonical_classes,
        "sample_ids": sample_ids,
        "patient_ids": patient_ids,
    }

def calculate_prediction_metrics(prediction):
    y_true = prediction["y_true"]
    y_pred = prediction["y_pred"]
    class_names = prediction["class_names"]
    labels = np.arange(len(class_names))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            y_pred,
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=labels,
        ),
    }

# MAIN CLASSIFICATION RESULTS
def collect_main_predictions(class_names):
    prediction_specs = []
    baseline_root = baseline_run_dir(
        "cancer_type",
        ACTIVE_SEED,
    )

    # Conventional baselines.
    prediction_specs.append((
        "raw_logistic",
        "Raw expression + Logistic",
        baseline_root / "raw_logistic" / "test_predictions.npz",
        "Baseline",
    ))
    prediction_specs.append((
        "pca_logistic",
        "PCA + Logistic",
        baseline_root / "pca_logistic" / "test_predictions.npz",
        "Baseline",
    ))

    # Fine-tuned VAEs.
    for model_key in MODEL_ORDER:
        prediction_specs.append((
            model_key,
            MODEL_LABELS[model_key],
            (
                finetuning_run_dir(
                    model_key,
                    ACTIVE_SEED,
                )
                / "test_predictions.npz"
            ),
            "Fine-tuned VAE",
        ))
    predictions = {}
    rows = []
    per_class_rows = []
    for model_key, label, path, group in prediction_specs:
        prediction = load_predictions(
            path,
            canonical_classes=class_names,
        )
        if prediction is None:
            warn(
                "Skipping unavailable main prediction: "
                + model_key
            )
            continue
        metrics = calculate_prediction_metrics(
            prediction
        )
        summary = {
            "model_key": model_key,
            "model": label,
            "group": group,
            "n_test_samples": len(
                prediction["y_true"]
            ),
            "n_test_patients": (
                len(np.unique(prediction["patient_ids"]))
                if prediction["patient_ids"] is not None
                else np.nan
            ),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        if group == "Fine-tuned VAE":
            finetune_summary = load_json(
                finetuning_run_dir(
                    model_key,
                    ACTIVE_SEED,
                ) / "summary.json"
            )
            if finetune_summary:
                summary["selected_stage"] = (
                    finetune_summary.get("selected_stage")
                )
        rows.append(summary)
        report = classification_report(
            prediction["y_true"],
            prediction["y_pred"],
            labels=np.arange(len(class_names)),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        for class_name in class_names:
            class_metrics = report[class_name]
            per_class_rows.append({
                "model": label,
                "class": class_name,
                "precision": class_metrics["precision"],
                "recall": class_metrics["recall"],
                "f1_score": class_metrics["f1-score"],
                "support": class_metrics["support"],
            })
        predictions[model_key] = prediction
    main_table = pd.DataFrame(rows)
    if not main_table.empty:
        save_table(
            main_table,
            "main_test_metrics.csv",
        )
    per_class = pd.DataFrame(per_class_rows)
    if not per_class.empty:
        save_table(
            per_class,
            "main_per_class_metrics.csv",
        )
    return predictions, main_table, per_class

def plot_main_performance(main_table):
    if main_table.empty:
        return
    metrics = [
        ("accuracy", "Accuracy"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("macro_f1", "Macro-F1"),
    ]
    fig, ax = plt.subplots(
        figsize=(12, max(5, len(main_table) * 0.75)),
    )
    y = np.arange(len(main_table))
    offsets = [-0.20, 0.0, 0.20]
    markers = ["o", "s", "^"]
    colors = plt.get_cmap("tab10")
    for index, (column, label) in enumerate(metrics):
        values = main_table[column].to_numpy() * 100
        ax.scatter(
            values,
            y + offsets[index],
            label=label,
            marker=markers[index],
            s=75,
            color=colors(index),
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(main_table["model"])
    ax.set_xlabel("Test performance (%)")
    ax.set_title("Multiclass cancer classification performance")
    ax.set_xlim(85, 100)
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(
        fig,
        "main_test_performance.png",
    )

def plot_confusion_matrices(
    predictions,
    model_order,
    model_labels,
    filename,
    title,
    short_labels=True,
):
    available = [
        model
        for model in model_order
        if model in predictions
    ]
    if not available:
        return
    ncols = 3
    nrows = int(np.ceil(len(available) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(18, 5.8 * nrows),
        squeeze=False,
    )
    class_names = predictions[available[0]]["class_names"]
    display_names = (
        [short_class_name(name) for name in class_names]
        if short_labels
        else class_names
    )
    last_image = None
    for index, model_key in enumerate(available):
        ax = axes.flat[index]
        prediction = predictions[model_key]
        matrix = calculate_prediction_metrics(
            prediction
        )["confusion_matrix"]

        # Row normalization: recall distribution per actual class.
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums != 0,
        )
        last_image = ax.imshow(
            normalized,
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_title(model_labels[model_key])
        ax.set_xticks(np.arange(len(display_names)))
        ax.set_yticks(np.arange(len(display_names)))
        ax.set_xticklabels(
            display_names,
            rotation=90,
            fontsize=7,
        )
        ax.set_yticklabels(
            display_names,
            fontsize=7,
        )
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")
    for index in range(len(available), nrows * ncols):
        axes.flat[index].axis("off")
    fig.suptitle(
        title,
        fontsize=15,
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.90,
        top=0.92,
        bottom=0.13,
        wspace=0.35,
        hspace=0.40,
    )
    cbar_ax = fig.add_axes([
        0.925,  # left
        0.18,   # bottom
        0.015,  # width
        0.68,   # height
    ])
    colorbar = fig.colorbar(
        last_image,
        cax=cbar_ax,
        label="Fraction of actual class",
    )
    colorbar.ax.tick_params(labelsize=8)
    save_figure(fig, filename)

def plot_classwise_recall(per_class):
    if per_class.empty:
        return
    table = per_class.pivot(
        index="model",
        columns="class",
        values="recall",
    )
    if table.empty:
        return
    table.columns = [
        short_class_name(name)
        for name in table.columns
    ]
    fig, ax = plt.subplots(
        figsize=(16, max(4, len(table) * 0.75)),
    )
    image = ax.imshow(
        table.to_numpy(),
        aspect="auto",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_yticks(np.arange(len(table)))
    ax.set_yticklabels(table.index)
    ax.set_xticks(np.arange(len(table.columns)))
    ax.set_xticklabels(
        table.columns,
        rotation=90,
        fontsize=8,
    )
    ax.set_title("Per-class recall across classification models")
    ax.set_xlabel("Cancer type")
    ax.set_ylabel("Model")
    fig.colorbar(
        image,
        ax=ax,
        label="Recall",
    )
    fig.tight_layout()
    save_figure(
        fig,
        "classwise_recall_heatmap.png",
    )

# BOOTSTRAP ANALYSIS
def find_bootstrap_file():
    path = (
        bootstrap_run_dir(ACTIVE_SEED)
        / "bootstrap_scores.npz"
    )
    return path if path.exists() else None

BOOTSTRAP_ALIASES = {
    "raw_logistic": [
        "rawlogistic",
        "rawexpression",
        "rawexpressionlogistic",
    ],
    "pca_logistic": [
        "pcalogistic",
        "pcaexpression",
    ],
    "euclidean_vae": [
        "euclideanvae",
        "euclidean",
    ],
    "euclidean_realnvp": [
        "euclideanrealnvp",
    ],
    "hyperbolic_vae": [
        "hyperbolicvae",
        "hyperbolic",
    ],
    "hyperbolic_tangentrealnvp": [
        "hyperbolictangentrealnvp",
        "hyperbolictangentrealnvpvae",
    ],
}

def resolve_bootstrap_key(key):
    normalized = normalize_name(key)
    for model_key, aliases in BOOTSTRAP_ALIASES.items():
        if normalized == normalize_name(model_key):
            return model_key
        if normalized in aliases:
            return model_key
    return None

def load_bootstrap_distributions():
    path = find_bootstrap_file()
    if path is None:
        warn("No bootstrap_scores.npz found.")
        return {}
    print("\nLoading bootstrap distributions:", path)
    data = np.load(path, allow_pickle=True)
    distributions = {}
    for key in data.files:
        values = np.asarray(data[key])
        if values.ndim != 2 or values.shape[1] != 3:
            continue
        model_key = resolve_bootstrap_key(key)
        if model_key is None:
            warn("Unrecognized bootstrap model key: " + key)
            continue
        distributions[model_key] = values
    return distributions

def create_bootstrap_tables(distributions, main_predictions):
    if not distributions:
        return pd.DataFrame(), pd.DataFrame()

    # Per-model confidence intervals
    rows = []
    point_estimates = {}
    for model_key, samples in distributions.items():
        if samples.shape[0] < 10:
            warn("Too few bootstrap replicates: " + model_key)
            continue
        if model_key in main_predictions:
            point = calculate_prediction_metrics(
                main_predictions[model_key]
            )
            point_estimates[model_key] = np.asarray([
                point["accuracy"],
                point["balanced_accuracy"],
                point["macro_f1"],
            ])
        else:
            point_estimates[model_key] = np.nanmean(
                samples,
                axis=0,
            )
        for index, metric in enumerate(BOOTSTRAP_METRICS):
            low, high = np.percentile(
                samples[:, index],
                [2.5, 97.5],
            )
            rows.append({
                "model_key": model_key,
                "model": (
                    MODEL_LABELS.get(
                        model_key,
                        BASELINE_LABELS.get(model_key, model_key),
                    )
                ),
                "metric": metric,
                "point_estimate": point_estimates[model_key][index],
                "ci_95_lower": low,
                "ci_95_upper": high,
            })
    confidence_table = pd.DataFrame(rows)
    save_table(
        confidence_table,
        "bootstrap_confidence_intervals.csv",
    )

    # Paired differences
    difference_rows = []
    available = list(distributions.keys())
    for model_a, model_b in combinations(available, 2):
        samples_a = distributions[model_a]
        samples_b = distributions[model_b]
        if len(samples_a) != len(samples_b):
            warn(
                "Bootstrap lengths differ for {} and {}; "
                "paired differences skipped.".format(
                    model_a,
                    model_b,
                )
            )
            continue
        differences = samples_a - samples_b
        for index, metric in enumerate(BOOTSTRAP_METRICS):
            values = differences[:, index]
            low, high = np.percentile(
                values,
                [2.5, 97.5],
            )
            difference_rows.append({
                "model_a": model_a,
                "model_b": model_b,
                "metric": metric,
                "observed_difference": (
                    point_estimates[model_a][index]
                    - point_estimates[model_b][index]
                ),
                "ci_95_lower": low,
                "ci_95_upper": high,
                "fraction_a_better": float(
                    np.mean(values > 0)
                ),
            })
    difference_table = pd.DataFrame(difference_rows)
    save_table(
        difference_table,
        "bootstrap_paired_differences.csv",
    )
    return confidence_table, difference_table

def plot_bootstrap_intervals(confidence_table):
    if confidence_table.empty:
        return
    table = confidence_table[
        confidence_table["metric"].eq("balanced_accuracy")
    ].copy()
    if table.empty:
        return
    table = table.sort_values("point_estimate")
    y = np.arange(len(table))
    fig, ax = plt.subplots(
        figsize=(11, max(4, len(table) * 0.75)),
    )
    point = table["point_estimate"].to_numpy() * 100
    low = table["ci_95_lower"].to_numpy() * 100
    high = table["ci_95_upper"].to_numpy() * 100
    ax.errorbar(
        point,
        y,
        xerr=[
            point - low,
            high - point,
        ],
        fmt="o",
        capsize=4,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(table["model"])
    ax.set_xlabel("Balanced accuracy (%)")
    ax.set_title("Patient-level bootstrap: 95% confidence intervals")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    save_figure(
        fig,
        "bootstrap_balanced_accuracy.png",
    )

def plot_bootstrap_differences(difference_table):
    if difference_table.empty:
        return
    table = difference_table[
        difference_table["metric"].eq("balanced_accuracy")
    ].copy()
    if table.empty:
        return
    table["comparison"] = (
        table["model_a"].map(
            lambda key: MODEL_LABELS.get(
                key,
                BASELINE_LABELS.get(key, key),
            )
        )
        + " − "
        + table["model_b"].map(
            lambda key: MODEL_LABELS.get(
                key,
                BASELINE_LABELS.get(key, key),
            )
        )
    )
    y = np.arange(len(table))
    point = table["observed_difference"].to_numpy() * 100
    low = table["ci_95_lower"].to_numpy() * 100
    high = table["ci_95_upper"].to_numpy() * 100
    fig, ax = plt.subplots(
        figsize=(12, max(5, len(table) * 0.55)),
    )
    ax.errorbar(
        point,
        y,
        xerr=[
            point - low,
            high - point,
        ],
        fmt="o",
        capsize=3,
    )
    ax.axvline(
        0,
        linestyle="--",
        linewidth=1,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(
        table["comparison"],
        fontsize=8,
    )
    ax.set_xlabel("Balanced accuracy difference (percentage points)")
    ax.set_title("Paired patient-bootstrap model differences")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(
        fig,
        "bootstrap_paired_differences.png",
    )

# LINEAR PROBE
def load_linear_probe_summary():
    path = EVALUATION_DIR / "linear_probe" / "summary.csv"
    frame = load_csv_if_exists(path)
    if frame is None:
        warn("Linear probe summary not found.")
        return pd.DataFrame()
    if "model" not in frame.columns:
        warn("Unexpected linear probe summary schema.")
        return pd.DataFrame()
    frame = frame.copy()
    frame["model_label"] = frame["model"].map(
        lambda value: MODEL_LABELS.get(
            value,
            str(value),
        )
    )
    save_table(
        frame,
        "linear_probe_summary.csv",
    )
    return frame

def plot_linear_probe_comparison(
    linear_summary,
    main_table,
):
    if linear_summary.empty or main_table.empty:
        return
    if "test_balanced_accuracy" not in linear_summary.columns:
        return
    if "balanced_accuracy" not in main_table.columns:
        return
    probe = linear_summary[
        ["model", "test_balanced_accuracy"]
    ].copy()

    finetuned = main_table[
        main_table["model_key"].isin(MODEL_ORDER)
    ][
        ["model_key", "balanced_accuracy"]
    ].copy()
    merged = probe.merge(
        finetuned,
        left_on="model",
        right_on="model_key",
        how="inner",
    )
    if merged.empty:
        return
    merged["display"] = merged["model"].map(MODEL_LABELS)
    fig, ax = plt.subplots(
        figsize=(11, 5),
    )
    x = np.arange(len(merged))
    width = 0.35
    ax.bar(
        x - width / 2,
        merged["test_balanced_accuracy"] * 100,
        width,
        label="Linear probe",
    )
    ax.bar(
        x + width / 2,
        merged["balanced_accuracy"] * 100,
        width,
        label="Fine-tuned classifier",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        merged["display"],
        rotation=20,
        ha="right",
    )
    ax.set_ylabel("Test balanced accuracy (%)")
    ax.set_title("Linear probe versus supervised fine-tuning")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(
        fig,
        "linear_probe_vs_finetuning.png",
    )

# LATENT-SPACE PCA VISUALIZATION
def plot_latent_space_pca(metadata):
    archive_path = (
        EVALUATION_DIR
        / "linear_probe"
        / "latent_representations.npz"
    )
    if not archive_path.exists():
        warn("Latent representation archive not found.")
        return
    data = np.load(
        archive_path,
        allow_pickle=True,
    )
    required = [
        "sample_ids_finetune",
        "sample_ids_test",
    ]
    if not set(required).issubset(data.files):
        warn("Latent archive lacks sample identifiers.")
        return
    metadata_lookup = (
        metadata.drop_duplicates("sampleID")
        .set_index("sampleID")
    )
    ft_ids = data["sample_ids_finetune"].astype(str)
    test_ids = data["sample_ids_test"].astype(str)
    missing = set(test_ids) - set(metadata_lookup.index)
    if missing:
        warn("Some latent test IDs are missing from metadata.")
        return
    test_classes = (
        metadata_lookup.loc[test_ids, "cancer_type"]
        .astype(str)
        .to_numpy()
    )
    class_names = sorted(np.unique(test_classes))
    class_to_idx = {
        name: index
        for index, name in enumerate(class_names)
    }
    labels = np.asarray([
        class_to_idx[name]
        for name in test_classes
    ])
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 12),
    )
    colors = plt.get_cmap("tab20")
    for index, model_key in enumerate(MODEL_ORDER):
        ax = axes.flat[index]
        ft_key = model_key + "_finetune"
        test_key = model_key + "_test"
        if ft_key not in data.files or test_key not in data.files:
            ax.axis("off")
            continue
        z_ft = np.asarray(data[ft_key])
        z_test = np.asarray(data[test_key])
        if len(z_ft) != len(ft_ids):
            warn("Latent fine-tuning ID mismatch: " + model_key)
            ax.axis("off")
            continue
        if len(z_test) != len(test_ids):
            warn("Latent test ID mismatch: " + model_key)
            ax.axis("off")
            continue

        # PCA is fitted only on fine-tuning embeddings.
        reducer = PCA(
            n_components=2,
            random_state=SEED,
        )
        reducer.fit(z_ft)
        projected = reducer.transform(z_test)
        for class_index, class_name in enumerate(class_names):
            mask = labels == class_index
            ax.scatter(
                projected[mask, 0],
                projected[mask, 1],
                s=10,
                alpha=0.65,
                color=colors(class_index % 20),
                label=short_class_name(class_name),
                rasterized=True,
            )
        variance = reducer.explained_variance_ratio_.sum() * 100
        ax.set_title(
            "{} (PC1 + PC2: {:.1f}%)".format(
                MODEL_LABELS[model_key],
                variance,
            )
        )
        ax.set_xlabel("Principal component 1")
        ax.set_ylabel("Principal component 2")
        ax.grid(alpha=0.15)
    handles, labels_legend = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_legend,
        loc="lower center",
        ncol=7,
        fontsize=8,
    )
    fig.suptitle(
        "PCA visualization of test latent representations\n"
        "PCA fitted on fine-tuning embeddings",
        fontsize=14,
    )
    fig.subplots_adjust(
        bottom=0.16,
        top=0.90,
        hspace=0.30,
    )
    save_figure(
        fig,
        "latent_space_pca.png",
    )

# BRCA SUBTYPE PROBE
def load_brca_predictions():
    brca_dir = EVALUATION_DIR / "brca_subtype_probe"
    predictions = {}
    for model_key in BRCA_MODEL_ORDER:
        path = (
            brca_dir
            / model_key
            / "test_predictions.npz"
        )
        if not path.exists():
            continue
        prediction = load_predictions(path)
        if prediction is not None:
            predictions[model_key] = prediction
    return predictions

def load_brca_summary():
    path = (
        EVALUATION_DIR
        / "brca_subtype_probe"
        / "summary.csv"
    )
    frame = load_csv_if_exists(path)
    if frame is None:
        warn("BRCA probe summary not found.")
        return pd.DataFrame()
    save_table(
        frame,
        "brca_probe_summary.csv",
    )
    return frame

def plot_brca_subtype_distribution(metadata):
    data = metadata.copy()
    subtype = (
        data["subtype"]
        .astype("string")
        .str.strip()
    )
    data["subtype_clean"] = subtype.mask(subtype.eq(""))
    selected = data[
        data["subtype_clean"].str.startswith(
            "BRCA.",
            na=False,
        )
    ].copy()
    if selected.empty:
        return
    table = (
        selected.groupby(
            ["subtype_clean", "partition"]
        )
        .size()
        .unstack(fill_value=0)
    )
    save_table(
        table.reset_index(),
        "brca_subtype_distribution_by_partition.csv",
    )
    tumour = selected[
        selected["cancer_type"].eq("TCGA-BRCA")
        & selected["sample_type"].eq("Tumour")
    ]
    tumour_table = (
        tumour.groupby(
            ["subtype_clean", "partition"]
        )
        .size()
        .unstack(fill_value=0)
    )
    tumour_table = tumour_table.sort_values(
        by=list(tumour_table.columns),
        ascending=False,
    )
    ax = tumour_table.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8,
    )
    ax.set_title("BRCA tumour subtype distribution")
    ax.set_ylabel("Number of samples")
    ax.set_xlabel("Subtype")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Partition")
    fig = ax.get_figure()
    fig.tight_layout()
    save_figure(
        fig,
        "brca_subtype_distribution.png",
    )

def plot_brca_performance(brca_summary):
    if brca_summary.empty:
        return
    required = {
        "model",
        "test_balanced_accuracy",
        "test_macro_f1",
    }
    if not required.issubset(brca_summary.columns):
        warn("BRCA summary does not contain expected metrics.")
        return
    table = brca_summary.copy()
    table["display"] = table["model"].map(
        lambda value: BRCA_MODEL_LABELS.get(
            value,
            str(value),
        )
    )
    metrics = [
        ("test_balanced_accuracy", "Balanced accuracy"),
        ("test_macro_f1", "Macro-F1"),
    ]
    fig, ax = plt.subplots(
        figsize=(11, 6),
    )
    x = np.arange(len(table))
    width = 0.35
    for index, (column, label) in enumerate(metrics):
        ax.bar(
            x + (index - 0.5) * width,
            table[column] * 100,
            width,
            label=label,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        table["display"],
        rotation=20,
        ha="right",
    )
    ax.set_ylabel("Test score (%)")
    ax.set_title("BRCA subtype classification")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(
        fig,
        "brca_subtype_performance.png",
    )

# MAIN
def main():
    parser = argparse.ArgumentParser(
        description="Generate TCGA report tables and figures."
    )
    parser.add_argument(
        "--skip-latent-pca",
        action="store_true",
        help="Skip PCA visualization of latent representations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )
    args = parser.parse_args()
    global ACTIVE_SEED
    ACTIVE_SEED = args.seed
    ensure_directories()
    print("=" * 70)
    print("TCGA REPORT ASSET GENERATION")
    print("=" * 70)

    # Dataset
    metadata = load_metadata()
    (
        metadata,
        cancer_table,
        partition_summary,
    ) = create_dataset_tables(metadata)
    plot_dataset_composition(
        metadata,
        cancer_table,
        partition_summary,
    )

    # Pretraining
    pretraining_histories = load_pretraining_histories()
    create_pretraining_summary(
        pretraining_histories
    )
    plot_pretraining_losses(
        pretraining_histories
    )
    plot_pretraining_components(
        pretraining_histories
    )

    # Fine-tuning
    finetuning_histories = load_finetuning_histories()
    create_finetuning_summary(
        finetuning_histories
    )
    plot_finetuning_histories(
        finetuning_histories
    )

    # Main classification
    class_names = sorted(
        metadata.loc[
            metadata["partition"].isin(["finetune", "test"]),
            "cancer_type",
        ]
        .astype(str)
        .unique()
        .tolist()
    )
    predictions, main_table, per_class = (
        collect_main_predictions(class_names)
    )
    plot_main_performance(main_table)
    plot_confusion_matrices(
        predictions,
        model_order=[
            "raw_logistic",
            "pca_logistic",
        ] + MODEL_ORDER,
        model_labels={
            **MODEL_LABELS,
            **BASELINE_LABELS,
        },
        filename="main_confusion_matrices.png",
        title="Main 19-class classification: normalized confusion matrices",
    )
    plot_classwise_recall(per_class)

    # Bootstrap
    distributions = load_bootstrap_distributions()
    confidence_table, difference_table = create_bootstrap_tables(
        distributions,
        predictions,
    )
    plot_bootstrap_intervals(confidence_table)
    plot_bootstrap_differences(difference_table)

    # Linear probe
    linear_summary = load_linear_probe_summary()
    plot_linear_probe_comparison(
        linear_summary,
        main_table,
    )
    if not args.skip_latent_pca:
        plot_latent_space_pca(metadata)

    # BRCA subtype probe
    brca_summary = load_brca_summary()
    brca_predictions = load_brca_predictions()
    plot_brca_subtype_distribution(metadata)
    plot_brca_performance(brca_summary)
    plot_confusion_matrices(
        brca_predictions,
        BRCA_MODEL_ORDER,
        BRCA_MODEL_LABELS,
        filename="brca_confusion_matrices.png",
        title="BRCA subtype classification: normalized confusion matrices",
        short_labels=False,
    )

    # Generation manifest
    manifest = {
        "figures_directory": str(FIGURES_DIR),
        "tables_directory": str(TABLES_DIR),
        "generated_files": GENERATED_FILES,
        "warnings": WARNINGS,
    }
    manifest_path = REPORTS_DIR / "generation_manifest.json"
    with open(
        manifest_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            manifest,
            file,
            indent=4,
        )
    print("\n" + "=" * 70)
    print("REPORT ASSET GENERATION COMPLETED")
    print("=" * 70)
    print("Generated files:", len(GENERATED_FILES))
    print("Warnings:", len(WARNINGS))
    print("Figures:", FIGURES_DIR)
    print("Tables:", TABLES_DIR)
    print("Manifest:", manifest_path)

if __name__ == "__main__":
    main()