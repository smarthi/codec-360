"""Make ``codec360`` importable regardless of how pytest is invoked.

``python -m pytest`` puts the working directory on ``sys.path`` and so happens to
work without this; a bare ``pytest`` does not. Since the project is a prototype
run from a checkout rather than an installed package, the repository root is added
explicitly so both invocations behave the same.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
