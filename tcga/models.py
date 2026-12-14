from models.euclidean_vae import FeedForwardVAE
from models.hyperbolic_vae import FeedForwardHyperboloidVAE

from tcga.losses import gaussian_reconstruction_loss
from tcga.config import (
    HIDDEN_DIM,
    LATENT_DIM,
    BETA,
    FLOW_BLOCKS,
    FLOW_HIDDEN_SIZE,
    FLOW_INTERNAL_LAYERS,
    FIXED_HYPERBOLIC_RADIUS,
)

def build_vae(
    model_type,
    input_dim,
    device,
    hidden_dim=HIDDEN_DIM,
    latent_dim=LATENT_DIM,
    beta=BETA,
    flow_model=None,
    n_blocks=FLOW_BLOCKS,
    flow_hidden_size=FLOW_HIDDEN_SIZE,
    n_hidden=FLOW_INTERNAL_LAYERS,
    flow_layer_type="Linear",
    radius=FIXED_HYPERBOLIC_RADIUS,
    fixed_curvature=True,
):
    """
    Construct an original HyperbolicNF VAE.
    Supported geometries:
        euclidean
        hyperbolic
    Optional flows:
        Euclidean: RealNVP, MAFRealNVP
        Hyperbolic: TangentRealNVP, AllTangentRealNVP,
                    WrappedRealNVP
    """
    model_type = model_type.lower()
    flow_args = [
        n_blocks,
        flow_hidden_size,
        n_hidden,
        flow_model,
        flow_layer_type,
    ]
    common_args = dict(
        beta=beta,
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        z_dim=latent_dim,
        recon_loss=gaussian_reconstruction_loss,
        ll_estimate="mc",
        K=1,
        flow_args=flow_args,
        dev=device,
        fixed_curvature=fixed_curvature,
        radius=radius,
    )
    if model_type == "euclidean":
        model = FeedForwardVAE(**common_args)
    elif model_type == "hyperbolic":
        model = FeedForwardHyperboloidVAE(**common_args)
    else:
        raise ValueError(
            "model_type must be 'euclidean' or 'hyperbolic'"
        )
    return model.to(device)