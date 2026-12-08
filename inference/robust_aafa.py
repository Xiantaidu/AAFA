"""Command line entry point for standalone paired-clip inference."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
from aafa.inference_cli import main  # noqa: E402

if __name__ == "__main__":
    main()
