"""Allow ``python -m reconciler`` as a short production command."""

import sys

from .cli import main

sys.exit(main())
