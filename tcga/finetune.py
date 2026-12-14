import argparse
import csv
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tcga.config import PROJECT_ROOT, N_CLASSES, SEED
from tcga.data import create_dataloaders
from tcga.models import build_vae
from tcga.losses import multiclass_classification_loss
from tcga.representations import (
    encode,
    calculate_latent_statistics,
    RUNTIME_FLOW_BUFFERS,
)

# CONFIGURATION
BATCH_SIZE = 8
VALIDATION_FRACTION = 0.15
HEAD_EPOCHS = 50
FINETUNE_EPOCHS = 30
PATIENCE = 8
HEAD_LR = 1e-3
ENCODER_LR = 1e-5
FINETUNE_HEAD_LR = 1e-4
MAX_GRAD_NORM = 5.0
SAMPLE_TYPE_TO_LABEL = {
    "Normal": 0,
    "Tumour": 1,
}


# REPRODUCIBILITY
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# CHECHPOINT UTILITIES
def torch_load_checkpoint(path, map_location="cpu"):
    """
    Compatibility wrapper for different PyTorch versions.
    Checkpoints are assumed to be locally generated project
    artifacts, not untrusted files.
    """
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )

def get_model_state_for_saving(model):
    """
    Return a clean CPU copy of model weights.
    The flow's base_dist_mean and base_dist_var are runtime
    distribution caches, not learned parameters. They can acquire
    batch-dependent shapes during VAE training.

    We exclude them from saved checkpoints.
    """
    state = {}
    for key, value in model.state_dict().items():
        if key in RUNTIME_FLOW_BUFFERS:
            continue
        state[key] = value.detach().cpu().clone()
    return state

def load_clean_model_state(model, state_dict):
    """
    Load model weights while allowing only the intentional absence
    of runtime flow buffers.
    """
    state_dict = {
        key: value
        for key, value in state_dict.items()
        if key not in RUNTIME_FLOW_BUFFERS
    }
    model_state = model.state_dict()
    expected_missing = (
        set(model_state.keys())
        .intersection(RUNTIME_FLOW_BUFFERS)
    )
    missing_keys, unexpected_keys = model.load_state_dict(
        state_dict,
        strict=False,
    )
    if set(missing_keys) != expected_missing or unexpected_keys:
        raise RuntimeError(
            "Unexpected checkpoint mismatch.\n"
            "Missing keys: {}\n"
            "Unexpected keys: {}".format(
                missing_keys,
                unexpected_keys,
            )
        )

def save_model_checkpoint(
    path,
    model,
    classifier,
    epoch,
    validation_metrics,
    model_config,
):
    """
    Save a clean checkpoint for one fine-tuning stage.
    """
    checkpoint = {
        "model_state_dict": get_model_state_for_saving(model),
        "classifier_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in classifier.state_dict().items()
        },
        "epoch": epoch,
        "validation_metrics": {
            "accuracy": validation_metrics["accuracy"],
            "balanced_accuracy": validation_metrics["balanced_accuracy"],
            "macro_f1": validation_metrics["macro_f1"],
        },
        "model_config": model_config,
    }
    torch.save(
        checkpoint,
        path,
    )

def load_pretrained_model(
    checkpoint_path,
    model_type,
    input_dim,
    device,
):
    """
    Reconstruct a pretrained VAE from its checkpoint metadata.
    """
    checkpoint = torch_load_checkpoint(
        checkpoint_path,
        map_location="cpu",
    )
    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint does not contain model_state_dict."
        )
    checkpoint_config = (
        checkpoint.get("model_config")
        or checkpoint.get("configuration")
        or {}
    )
    state_dict = checkpoint["model_state_dict"]
    stored_model_type = checkpoint.get(
        "model_type",
        checkpoint_config.get("model_type"),
    )
    if stored_model_type is not None:
        if stored_model_type != model_type:
            raise ValueError(
                "Requested model type '{}' but checkpoint "
                "contains '{}'.".format(
                    model_type,
                    stored_model_type,
                )
            )
    def get_config_value(name, default):
        if name in checkpoint:
            return checkpoint[name]
        if name in checkpoint_config:
            return checkpoint_config[name]
        return default

    # RECOVER FLOW ARCHITECTURE
    stored_flow_args = get_config_value(
        "flow_args",
        None,
    )
    n_blocks = get_config_value(
        "n_blocks",
        2,
    )
    flow_hidden_size = get_config_value(
        "flow_hidden_size",
        128,
    )
    n_hidden = get_config_value(
        "n_hidden",
        1,
    )
    flow_layer_type = get_config_value(
        "flow_layer_type",
        "Linear",
    )
    flow_model = get_config_value(
        "flow_model",
        None,
    )
    if stored_flow_args is not None and len(stored_flow_args) >= 5:
        n_blocks = stored_flow_args[0]
        flow_hidden_size = stored_flow_args[1]
        n_hidden = stored_flow_args[2]
        if flow_model is None:
            flow_model = stored_flow_args[3]
        flow_layer_type = stored_flow_args[4]

    # RECOVER MODEL DIMENSIONS AND OTHER PARAMETERS
    hidden_dim = get_config_value(
        "hidden_dim",
        512,
    )
    latent_dim = get_config_value(
        "latent_dim",
        32,
    )
    beta = get_config_value(
        "beta",
        1.0,
    )
    fixed_curvature = get_config_value(
        "fixed_curvature",
        True,
    )

    # RECOVER RADIUS
    radius = get_config_value(
        "radius",
        None,
    )
    if radius is None:
        radius = state_dict.get("radius")
    if radius is None:
        radius = state_dict.get("flow_model.radius")
    if radius is None:
        radius = 4.0 if model_type == "hyperbolic" else 11.0
    radius = float(
        torch.as_tensor(radius).item()
    )

    # PRINT RECONSTRUCTED CONFIGURATION
    print("\nCheckpoint configuration:")
    print("Model type:", model_type)
    print("Hidden dimension:", hidden_dim)
    print("Latent dimension:", latent_dim)
    print("Beta:", beta)
    print("Flow:", flow_model)
    print("Flow blocks:", n_blocks)
    print("Flow hidden size:", flow_hidden_size)
    print("Flow internal layers:", n_hidden)
    print("Flow layer type:", flow_layer_type)
    print("Radius:", radius)

    # RECONSTRUCT MODEL
    model = build_vae(
        model_type=model_type,
        input_dim=input_dim,
        device=device,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        beta=beta,
        flow_model=flow_model,
        n_blocks=n_blocks,
        flow_hidden_size=flow_hidden_size,
        n_hidden=n_hidden,
        flow_layer_type=flow_layer_type,
        radius=radius,
        fixed_curvature=fixed_curvature,
    )

    # DO NOT RESTORE BATCH-DEPENDENT RUNTIME BUFFERS
    load_clean_model_state(
        model,
        state_dict,
    )
    model.to(device)
    print("\nLoaded pretrained checkpoint:")
    print("Path:", checkpoint_path)
    print("Epoch:", checkpoint.get("epoch", "unknown"))
    print(
        "Validation loss:",
        checkpoint.get("best_val_loss", "unknown"),
    )
    if model_type == "hyperbolic":
        print(
            "Restored radius:",
            model.radius.detach().cpu().item(),
        )
    model_config = {
        "model_type": model_type,
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "beta": beta,
        "flow_model": flow_model,
        "n_blocks": n_blocks,
        "flow_hidden_size": flow_hidden_size,
        "n_hidden": n_hidden,
        "flow_layer_type": flow_layer_type,
        "radius": radius,
        "fixed_curvature": fixed_curvature,
    }
    return model, checkpoint, model_config

# DATASET PREPARATION
def stack_dataset_inputs(dataset, metadata, partition_name):
    """
    Stack features and verify that dataset order matches metadata.
    The TCGADataset returns binary sample labels. We use these to
    cross-check the order of samples against metadata.sample_type.
    This matters because sample/patient IDs are later attached to
    predictions in exactly this order.
    """
    if len(dataset) != len(metadata):
        raise ValueError(
            "{} dataset has {} samples, but metadata has {}.".format(
                partition_name,
                len(dataset),
                len(metadata),
            )
        )
    features = []
    dataset_labels = []
    for idx in range(len(dataset)):
        x, y = dataset[idx]
        features.append(
            torch.as_tensor(
                x,
                dtype=torch.float32,
            )
        )
        dataset_labels.append(
            int(torch.as_tensor(y).item())
        )
    X = torch.stack(
        features,
        dim=0,
    )
    dataset_labels = np.asarray(
        dataset_labels,
        dtype=np.int64,
    )
    expected_labels = np.asarray([
        SAMPLE_TYPE_TO_LABEL.get(str(value), -1)
        for value in metadata["sample_type"]
    ])
    if np.any(expected_labels < 0):
        raise ValueError(
            "{} metadata contains an unknown sample_type.".format(
                partition_name
            )
        )
    if not np.array_equal(dataset_labels, expected_labels):
        raise ValueError(
            "{} dataset labels do not match metadata ordering. "
            "Cannot safely associate sample IDs with predictions."
            .format(partition_name)
        )
    if not torch.isfinite(X).all():
        raise FloatingPointError(
            "{} contains non-finite features.".format(
                partition_name
            )
        )
    return X

# PATIENT-LEVEL TRAIN/VALIDATION SPLIT
def create_patient_split(
    groups,
    labels,
    n_classes,
    validation_fraction=VALIDATION_FRACTION,
    seed=SEED,
    n_attempts=2000,
):
    """
    Generate a patient-disjoint train/validation split.
    Candidate splits are evaluated according to:
        - validation sample-size deviation
        - deviation in class distribution

    Training candidates that omit a class are rejected.
    """
    groups = np.asarray(groups).astype(str)
    labels = np.asarray(labels, dtype=np.int64)
    if len(groups) != len(labels):
        raise ValueError(
            "groups and labels have different lengths."
        )
    unique_groups = np.unique(groups)
    if len(unique_groups) < 3:
        raise ValueError(
            "Not enough unique patients for train/validation split."
        )
    n_val_groups = max(
        1,
        int(round(len(unique_groups) * validation_fraction)),
    )
    overall_distribution = (
        np.bincount(labels, minlength=n_classes) / len(labels)
    )
    rng = np.random.RandomState(seed)
    best_score = float("inf")
    best_val_mask = None
    for _ in range(n_attempts):
        selected_groups = rng.choice(
            unique_groups,
            size=n_val_groups,
            replace=False,
        )
        val_mask = np.isin(
            groups,
            selected_groups,
        )
        if not val_mask.any() or val_mask.all():
            continue
        train_labels = labels[~val_mask]
        val_labels = labels[val_mask]
        val_counts = np.bincount(
            val_labels,
            minlength=n_classes,
        )
        if np.any(val_counts == 0):
            continue
        train_counts = np.bincount(
            train_labels,
            minlength=n_classes,
        )
        if np.any(train_counts == 0):
            continue
        val_distribution = (
            np.bincount(
                val_labels,
                minlength=n_classes,
            ) / len(val_labels)
        )
        size_error = abs(
            val_mask.mean() - validation_fraction
        )
        distribution_error = np.mean(
            np.abs(
                val_distribution - overall_distribution
            )
        )
        score = size_error + distribution_error
        if score < best_score:
            best_score = score
            best_val_mask = val_mask
    if best_val_mask is None:
        raise RuntimeError(
            "Could not create a valid patient-level "
            "train/validation split."
        )
    train_indices = np.where(~best_val_mask)[0]
    val_indices = np.where(best_val_mask)[0]
    train_groups = set(groups[train_indices])
    val_groups = set(groups[val_indices])
    if not train_groups.isdisjoint(val_groups):
        raise RuntimeError(
            "Patient leakage detected in train/validation split."
        )
    print("\nSupervised train/validation split:")
    print("Training samples:", len(train_indices))
    print("Validation samples:", len(val_indices))
    print("Training patients:", len(train_groups))
    print("Validation patients:", len(val_groups))
    print("Patient overlap:", len(train_groups.intersection(val_groups)))
    val_classes = np.unique(labels[val_indices])
    if len(val_classes) != n_classes:
        missing = sorted(
            set(range(n_classes)) - set(val_classes.tolist())
        )
        print(
            "Warning: validation split does not contain all classes:",
            missing,
        )
    return train_indices, val_indices

# METRICS
def calculate_metrics(y_true, y_pred, n_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros(
        (n_classes, n_classes),
        dtype=np.int64,
    )
    np.add.at(
        cm,
        (y_true, y_pred),
        1,
    )
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    true_positive = np.diag(cm)
    recall = (
        true_positive / np.maximum(support, 1)
    )
    precision = (
        true_positive / np.maximum(predicted, 1)
    )
    f1 = (
        2 * precision * recall
        / np.maximum(precision + recall, 1e-12)
    )
    present_classes = support > 0
    return {
        "accuracy": float(
            true_positive.sum() / cm.sum()
        ),
        "balanced_accuracy": float(
            recall[present_classes].mean()
        ),
        "macro_f1": float(
            f1[present_classes].mean()
        ),
        "confusion_matrix": cm,
        "precision_per_class": precision,
        "recall_per_class": recall,
        "f1_per_class": f1,
        "support_per_class": support,
    }

def print_metrics(metrics, class_names):
    print(
        "Accuracy:          {:.4f}".format(
            metrics["accuracy"]
        )
    )
    print(
        "Balanced accuracy: {:.4f}".format(
            metrics["balanced_accuracy"]
        )
    )
    print(
        "Macro F1:          {:.4f}".format(
            metrics["macro_f1"]
        )
    )
    print("\nPer-class results:")
    print(
        "{:<20} {:>10} {:>10} {:>10} {:>10}".format(
            "Class",
            "Precision",
            "Recall",
            "F1",
            "Support",
        )
    )
    for i, name in enumerate(class_names):
        print(
            "{:<20} {:>10.3f} {:>10.3f} {:>10.3f} {:>10}".format(
                name,
                metrics["precision_per_class"][i],
                metrics["recall_per_class"][i],
                metrics["f1_per_class"][i],
                metrics["support_per_class"][i],
            )
        )

def compact_metrics(metrics):
    """
    Keep only scalar metrics for JSON/checkpoint metadata.
    """
    return {
        "accuracy": float(metrics["accuracy"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
    }

# EVALUATION
def evaluate(
    model,
    classifier,
    loader,
    device,
    latent_mean,
    latent_std,
    n_classes,
):
    model.eval()
    classifier.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            z = encode(
                model,
                x,
                latent_mean,
                latent_std,
            )
            logits = classifier(z)
            predictions = logits.argmax(dim=1)
            y_true.extend(
                y.cpu().numpy().tolist()
            )
            y_pred.extend(
                predictions.cpu().numpy().tolist()
            )
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    metrics = calculate_metrics(
        y_true,
        y_pred,
        n_classes,
    )
    return metrics, y_true, y_pred

# TRAINING HISTORY
def save_history(history, path):
    if not history:
        return
    fieldnames = list(history[0].keys())
    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(history)

# ONE TRAINING STAGE
def train_one_stage(
    model,
    classifier,
    train_loader,
    val_loader,
    device,
    latent_mean,
    latent_std,
    class_weights,
    n_classes,
    epochs,
    patience,
    train_encoder,
    output_path,
    model_config,
):
    """
    Train either:
        1. Frozen pretrained encoder + classifier
        2. Fine-tuned encoder + classifier

    The flow parameters remain frozen in both stages.
    """

    for parameter in model.parameters():
        parameter.requires_grad = False
    if train_encoder:
        # Fine-tune only the encoder and posterior mean.
        for parameter in model.encoder.parameters():
            parameter.requires_grad = True
        for parameter in model.fc_mean.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.Adam(
            [
                {
                    "params": model.encoder.parameters(),
                    "lr": ENCODER_LR,
                },
                {
                    "params": model.fc_mean.parameters(),
                    "lr": ENCODER_LR,
                },
                {
                    "params": classifier.parameters(),
                    "lr": FINETUNE_HEAD_LR,
                },
            ]
        )
        stage_name = "encoder_finetuning"
    else:
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=HEAD_LR,
        )
        stage_name = "frozen_encoder"
    best_key = (-1.0, -1.0)
    best_state = None
    epochs_without_improvement = 0
    history = []
    history_path = output_path.with_name(
        output_path.stem + "_history.csv"
    )
    print("\n" + "=" * 65)
    print(stage_name)
    print("=" * 65)
    for epoch in range(epochs):
        model.train(train_encoder)
        classifier.train()
        if model.flow_model is not None:
            model.flow_model.eval()
        total_loss = 0.0
        total_samples = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            if train_encoder:
                z = encode(
                    model,
                    x,
                    latent_mean,
                    latent_std,
                )
            else:
                with torch.no_grad():
                    z = encode(
                        model,
                        x,
                        latent_mean,
                        latent_std,
                    )
            logits = classifier(z)
            loss = multiclass_classification_loss(
                logits,
                y,
                class_weights,
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite classification loss."
                )
            loss.backward()
            if train_encoder:
                parameters = (
                    list(model.encoder.parameters())
                    + list(model.fc_mean.parameters())
                    + list(classifier.parameters())
                )
            else:
                parameters = list(classifier.parameters())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                MAX_GRAD_NORM,
            )
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    "Non-finite gradients detected."
                )
            optimizer.step()
            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        train_loss = total_loss / total_samples
        val_metrics, _, _ = evaluate(
            model,
            classifier,
            val_loader,
            device,
            latent_mean,
            latent_std,
            n_classes,
        )
        current_key = (
            val_metrics["balanced_accuracy"],
            val_metrics["macro_f1"],
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        save_history(
            history,
            history_path,
        )
        print(
            "Epoch {:03d}/{:03d} | "
            "Train loss: {:.4f} | "
            "Val BA: {:.4f} | "
            "Val F1: {:.4f}".format(
                epoch + 1,
                epochs,
                train_loss,
                val_metrics["balanced_accuracy"],
                val_metrics["macro_f1"],
            )
        )
        if current_key > best_key:
            best_key = current_key
            best_state = {
                "model_state_dict": get_model_state_for_saving(model),
                "classifier_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in classifier.state_dict().items()
                },
                "epoch": epoch + 1,
                "validation_metrics": compact_metrics(
                    val_metrics
                ),
            }
            torch.save(
                {
                    **best_state,
                    "model_config": model_config,
                },
                output_path,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            print("Early stopping.")
            break
    if best_state is None:
        raise RuntimeError(
            "No valid checkpoint was produced."
        )

    # RESTORE THE BEST MODEL
    load_clean_model_state(
        model,
        best_state["model_state_dict"],
    )
    classifier.load_state_dict(
        best_state["classifier_state_dict"]
    )
    print("\nBest epoch:", best_state["epoch"])
    print(
        "Best validation metrics:",
        best_state["validation_metrics"],
    )
    print("Saved:", output_path)
    print("History:", history_path)
    return best_state["validation_metrics"]

# MAIN
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["euclidean", "hyperbolic"],
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    set_seed(args.seed)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Checkpoint not found: {}".format(checkpoint_path)
        )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    print("Model:", args.model)
    print("Checkpoint:", checkpoint_path)
    print("Output:", output_dir)
    print("Batch size:", args.batch_size)

    # LOAD DATASETS
    _, datasets, metadata = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=0,
    )
    required_columns = {
        "sampleID",
        "patient",
        "sample_type",
        "cancer_type",
        "partition",
    }
    missing_columns = required_columns - set(metadata.columns)
    if missing_columns:
        raise ValueError(
            "Metadata is missing columns: {}".format(
                sorted(missing_columns)
            )
        )
    metadata_ft = metadata[
        metadata["partition"] == "finetune"
    ].reset_index(drop=True)
    metadata_test = metadata[
        metadata["partition"] == "test"
    ].reset_index(drop=True)
    if metadata_ft.empty or metadata_test.empty:
        raise ValueError(
            "Fine-tuning or test partition is empty."
        )
    if metadata_ft["patient"].isna().any():
        raise ValueError(
            "Fine-tuning metadata contains missing patient IDs."
        )
    if metadata_test["patient"].isna().any():
        raise ValueError(
            "Test metadata contains missing patient IDs."
        )
    if metadata_ft["sampleID"].duplicated().any():
        raise ValueError(
            "Duplicate sample IDs in fine-tuning metadata."
        )
    if metadata_test["sampleID"].duplicated().any():
        raise ValueError(
            "Duplicate sample IDs in test metadata."
        )
    x_ft = stack_dataset_inputs(
        datasets["finetune"],
        metadata_ft,
        "finetune",
    )
    x_test = stack_dataset_inputs(
        datasets["test"],
        metadata_test,
        "test",
    )
    if len(x_ft) != len(metadata_ft):
        raise RuntimeError(
            "Fine-tuning feature/metadata length mismatch."
        )
    if len(x_test) != len(metadata_test):
        raise RuntimeError(
            "Test feature/metadata length mismatch."
        )
    if x_ft.shape[1] != x_test.shape[1]:
        raise RuntimeError(
            "Fine-tuning and test input dimensions differ."
        )

    # CLASS ORDERING
    if metadata_ft["cancer_type"].isna().any():
        raise ValueError(
            "Missing cancer_type in fine-tuning metadata."
        )
    class_names = sorted(
        metadata_ft["cancer_type"].astype(str).unique()
    )
    class_to_idx = {
        name: idx
        for idx, name in enumerate(class_names)
    }
    test_class_names = set(
        metadata_test["cancer_type"].astype(str).unique()
    )
    unknown_test_classes = (
        test_class_names - set(class_names)
    )
    if unknown_test_classes:
        raise ValueError(
            "Test contains classes absent from fine-tuning data: "
            "{}".format(sorted(unknown_test_classes))
        )
    y_ft = np.asarray([
        class_to_idx[name]
        for name in metadata_ft["cancer_type"].astype(str)
    ], dtype=np.int64)
    y_test = np.asarray([
        class_to_idx[name]
        for name in metadata_test["cancer_type"].astype(str)
    ], dtype=np.int64)
    if len(class_names) != N_CLASSES:
        raise ValueError(
            "Expected {} classes, found {}.".format(
                N_CLASSES,
                len(class_names),
            )
        )
    print("\nFine-tuning samples:", len(x_ft))
    print("Test samples:", len(x_test))
    print("Classes:", len(class_names))
    print("\nClass ordering:")
    for idx, name in enumerate(class_names):
        print(idx, name)

    # PATIENT-LEVEL SPLIT
    groups = metadata_ft["patient"].astype(str).to_numpy()
    train_indices, val_indices = create_patient_split(
        groups,
        y_ft,
        n_classes=len(class_names),
        seed=args.seed,
    )
    train_dataset = TensorDataset(
        x_ft[train_indices],
        torch.tensor(
            y_ft[train_indices],
            dtype=torch.long,
        ),
    )
    val_dataset = TensorDataset(
        x_ft[val_indices],
        torch.tensor(
            y_ft[val_indices],
            dtype=torch.long,
        ),
    )
    test_dataset = TensorDataset(
        x_test,
        torch.tensor(
            y_test,
            dtype=torch.long,
        ),
    )
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        generator=train_generator,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    # RESTORE PRETRAINED VAE
    model, checkpoint, model_config = load_pretrained_model(
        checkpoint_path=checkpoint_path,
        model_type=args.model,
        input_dim=x_ft.shape[1],
        device=device,
    )
    latent_dim = model_config["latent_dim"]
    n_classes = len(class_names)
    classifier = nn.Linear(
        latent_dim,
        n_classes,
    ).to(device)

    # LATENT NORMALIZATION
    latent_mean, latent_std = calculate_latent_statistics(
        model,
        train_eval_loader,
        device,
    )

    # CLASS WEIGHTS
    counts = np.bincount(
        y_ft[train_indices],
        minlength=n_classes,
    )
    if np.any(counts == 0):
        raise ValueError(
            "At least one class is missing from supervised "
            "training data."
        )
    class_weights = (
        len(train_indices)
        / (n_classes * counts)
    )
    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    # SAVE PATIENT-LEVEL SPLIT
    np.savez_compressed(
        output_dir / "supervised_split.npz",
        train_sample_ids=(
            metadata_ft.iloc[train_indices]["sampleID"]
            .astype(str)
            .to_numpy()
        ),
        validation_sample_ids=(
            metadata_ft.iloc[val_indices]["sampleID"]
            .astype(str)
            .to_numpy()
        ),
        train_patient_ids=(
            metadata_ft.iloc[train_indices]["patient"]
            .astype(str)
            .to_numpy()
        ),
        validation_patient_ids=(
            metadata_ft.iloc[val_indices]["patient"]
            .astype(str)
            .to_numpy()
        ),
    )

    # PHASE 1: FROZEN ENCODER
    head_checkpoint_path = (
        output_dir / "frozen_encoder_best.pt"
    )
    head_val_metrics = train_one_stage(
        model=model,
        classifier=classifier,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        latent_mean=latent_mean,
        latent_std=latent_std,
        class_weights=class_weights,
        n_classes=n_classes,
        epochs=HEAD_EPOCHS,
        patience=PATIENCE,
        train_encoder=False,
        output_path=head_checkpoint_path,
        model_config=model_config,
    )

    # PHASE 2: SUPERVISED ENCODER FINE-TUNING
    finetune_checkpoint_path = (
        output_dir / "finetuned_encoder_best.pt"
    )
    finetune_val_metrics = train_one_stage(
        model=model,
        classifier=classifier,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        latent_mean=latent_mean,
        latent_std=latent_std,
        class_weights=class_weights,
        n_classes=n_classes,
        epochs=FINETUNE_EPOCHS,
        patience=PATIENCE,
        train_encoder=True,
        output_path=finetune_checkpoint_path,
        model_config=model_config,
    )
    if (
        finetune_val_metrics["balanced_accuracy"],
        finetune_val_metrics["macro_f1"],
    ) > (
        head_val_metrics["balanced_accuracy"],
        head_val_metrics["macro_f1"],
    ):

        selected_path = finetune_checkpoint_path
        selected_stage = "encoder_finetuning"
    else:

        selected_path = head_checkpoint_path
        selected_stage = "frozen_encoder"
    selected_checkpoint = torch_load_checkpoint(
        selected_path,
        map_location="cpu",
    )
    load_clean_model_state(
        model,
        selected_checkpoint["model_state_dict"],
    )
    classifier.load_state_dict(
        selected_checkpoint["classifier_state_dict"]
    )
    print("\nSelected model:", selected_stage)

    # FINAL TEST EVALUATION
    test_metrics, y_true, y_pred = evaluate(
        model,
        classifier,
        test_loader,
        device,
        latent_mean,
        latent_std,
        n_classes,
    )
    print("\n" + "=" * 65)
    print("FINAL TEST RESULTS")
    print("=" * 65)
    print_metrics(
        test_metrics,
        class_names,
    )
    print("\nConfusion matrix:")
    print(test_metrics["confusion_matrix"])

    # SAVE FINAL ARTIFACTS
    final_checkpoint = {
        "model_state_dict": get_model_state_for_saving(model),
        "classifier_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in classifier.state_dict().items()
        },
        "latent_mean": latent_mean.cpu(),
        "latent_std": latent_std.cpu(),
        "class_names": class_names,
        "model_config": model_config,
        "selected_stage": selected_stage,
        "validation_metrics": {
            "frozen_encoder": head_val_metrics,
            "encoder_finetuning": finetune_val_metrics,
        },
        "test_metrics": compact_metrics(test_metrics),
    }
    torch.save(
        final_checkpoint,
        output_dir / "final_model.pt",
    )
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        class_names=np.asarray(class_names),
        confusion_matrix=test_metrics["confusion_matrix"],
        patient_ids=(
            metadata_test["patient"]
            .astype(str)
            .to_numpy()
        ),
        sample_ids=(
            metadata_test["sampleID"]
            .astype(str)
            .to_numpy()
        ),
    )
    summary = {
        "model_config": model_config,
        "seed": int(args.seed),
        "selected_stage": selected_stage,
        "frozen_encoder_validation": head_val_metrics,
        "encoder_finetuning_validation": finetune_val_metrics,
        "test": compact_metrics(test_metrics),
        "class_names": class_names,
        "n_train_samples": len(train_indices),
        "n_validation_samples": len(val_indices),
        "n_test_samples": len(y_test),
        "n_train_patients": len(
            set(groups[train_indices])
        ),
        "n_validation_patients": len(
            set(groups[val_indices])
        ),
    }
    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=4,
        )
    print("\nSaved final results to:", output_dir)

if __name__ == "__main__":
    main()