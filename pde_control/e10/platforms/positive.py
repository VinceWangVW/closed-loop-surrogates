"""Standard-data positive-control fit, endpoint and disposition workers."""

from pde_control.e10.models import Recipe

ARCHITECTURES = ("deeponet", "fno", "unet")

def recipe_for(platform, architecture, attempt):
    """E5/E9 starting recipes and a single standard-data-only capacity revision."""
    if architecture not in ARCHITECTURES or platform not in ("P1", "P2", "P3", "P4") or attempt not in (1, 2):
        raise ValueError("Unknown recipe cell")
    epochs = 2000 if architecture == "deeponet" and platform == "P2" else 500
    width = {"deeponet": 128, "fno": 64, "unet": 32}[architecture]
    if attempt == 2:
        epochs *= 2
    return Recipe(architecture, epochs=epochs, width=width, batch_size=256)
