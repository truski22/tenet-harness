"""``python -m tenet_harness`` runs the ``tenet`` command."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
