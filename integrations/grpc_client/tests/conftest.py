"""Pytest configuration for the distllm-grpc-client test suite.

Makes ``distllm_grpc`` importable from this checkout's ``src/`` directory
without an editable install, and makes an editable install from a *different*
checkout lose to this worktree's source (site-packages precedes PYTHONPATH).
"""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC in sys.path:
    sys.path.remove(_SRC)
sys.path.insert(0, _SRC)
