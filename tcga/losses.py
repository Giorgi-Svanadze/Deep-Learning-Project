import math
import torch
import torch.nn.functional as F

def gaussian_reconstruction_loss(x_recon, x):
    """
    Element-wise negative log-likelihood under a Gaussian
    decoder with fixed unit variance.
    """
    return 0.5 * (
        (x_recon - x).pow(2)
        + math.log(2.0 * math.pi)
    )

def negative_elbo(model, x):
    """
    Negative Evidence Lower Bound.
    Reconstruction loss is summed over features.
    KL divergence is calculated per sample.
    Batch loss is averaged for stable optimization.
    """
    x_reconstructed, kl = model(x)
    if x_reconstructed.shape != x.shape:
        raise ValueError(
            "Reconstruction shape mismatch: "
            "{} != {}".format(
                x_reconstructed.shape,
                x.shape
            )
        )
    reconstruction = model.recon_loss(
        x_reconstructed, x
    ).sum(dim=-1)
    kl = kl.reshape(x.shape[0], -1).sum(dim=-1)
    loss_per_sample = reconstruction + model.beta * kl
    loss = loss_per_sample.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite ELBO loss")
    return loss, {
        "loss": loss.detach().item(),
        "reconstruction": reconstruction.mean().detach().item(),
        "kl": kl.mean().detach().item(),
    }

def classification_loss(logits, targets):
    """
    Binary classification loss.
    Normal = 0, Tumour = 1.
    """
    return F.binary_cross_entropy_with_logits(
        logits.reshape(-1),
        targets.float().reshape(-1),
    )

def multiclass_classification_loss(
    logits,
    targets,
    class_weights=None,
):
    """
    Multi-class cross-entropy loss.
    targets: integer class indices, shape (batch,)
    logits: shape (batch, number_of_classes)
    """
    return F.cross_entropy(
        logits,
        targets.long(),
        weight=class_weights,
    )