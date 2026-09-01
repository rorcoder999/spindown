"""Put the repository root on sys.path so packages import by their bare names.

The layering rules in tests/test_import_boundary.py are written against the
top-level names truth, flight, hardware and common, matching the architecture
in CLAUDE.md. Keeping the repo root importable means the names in the source
are the names in the rules.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
