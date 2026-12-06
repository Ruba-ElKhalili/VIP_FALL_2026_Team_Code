"""Make the repository root importable so scripts run without installation.

Importing this module (``import _bootstrap``) inserts the project root on
``sys.path`` so ``import mbce`` works when a script is launched directly, e.g.
``python scripts/pretrain.py`` from the repository root.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
