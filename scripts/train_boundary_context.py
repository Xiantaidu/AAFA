"""Run the controlled projection versus contextual boundary experiment."""

# Support both direct CLI use and imports from the scripts package.
if __package__:
    from ._bootstrap import ROOT
else:
    from _bootstrap import ROOT

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

from aafa.context_boundary_experiment import main  # noqa: E402

if __name__ == "__main__":
    main()
