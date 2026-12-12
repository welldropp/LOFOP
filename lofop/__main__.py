"""``python -m lofop``: the LOFOP command line (same as the ``lofop`` script).

Also what ``torchrun ... -m lofop train --config ...`` runs for multi-GPU
training.
"""

import sys

from lofop.cli import main

if __name__ == "__main__":
    sys.exit(main())
