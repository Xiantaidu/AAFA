"""Legacy entry point for AAFA's paired-audio adapter training recipe."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
from aafa.paired_train import main  # noqa: E402

if __name__ == "__main__":
    main()
