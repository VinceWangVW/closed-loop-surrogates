"""E5 exploratory LOG, STD and LAD data on the base and locked strong plants."""

import os
from pathlib import Path
import tempfile

import numpy as np

def _save_dataset(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        staged = Path(handle.name)
        try:
            np.savez(handle, q=data.q, a=data.a, y=data.y, y_clean=data.y_clean)
            handle.flush()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
