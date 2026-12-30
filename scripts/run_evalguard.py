#!/usr/bin/env python3
"""Run eval-guard from anywhere: python3 run_evalguard.py audit path/to/project"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evalguard.__main__ import main  # noqa: E402

sys.exit(main())
