"""Make `Pi_05` importable as a RoboTwin policy module.

RoboTwin's script/eval_policy.py adds <accenture_vla_framework>/Policy to sys.path and
does `importlib.import_module(policy_name)` then reads `.get_model / .eval /
.reset_model`. With policy_name="Pi_05", this package re-exports those from the
lane-driven eval bridge so RoboTwin drives the in-repo π0.5 policy directly.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEPLOY_DIR = os.path.join(_ROOT, "inference", "simualation_inference")
for _p in (_ROOT, os.path.join(_ROOT, "src"), _DEPLOY_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from deploy_policy import eval, get_model, reset_model  # noqa: E402,F401

__all__ = ["get_model", "eval", "reset_model"]
