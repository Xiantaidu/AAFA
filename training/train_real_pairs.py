"""Fine-tune AAFA on paired vocal recordings."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
from aafa.real_pair_finetune import main  # noqa: E402

if __name__ == "__main__":
    main()
