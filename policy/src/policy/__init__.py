"""Video-action policy with causal init/recent visual memory."""

__version__ = "1.0.0"

# These packages use the PyTorch backend exclusively.
import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
