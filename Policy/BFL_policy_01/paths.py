"""
Central path resolver for the BFL policy (Qwen Action Expert) project.

Set these environment variables once per machine (e.g. in paths.env or ~/.bashrc).
No source file needs editing when the codebase is moved to a new system.

Required (no built-in fallback — training will fail if these are empty):
  QWEN_BASE_MODEL      Directory containing Qwen3-VL-2B-Instruct base weights
  QWEN_PRETRAIN_DATA   Pre-training dataset root
                         (expected subdirs: Dataset_Subtask/, Dataset_Action/, Dataset_web/)
  QWEN_ACTION_DATA     Action-expert dataset root — one sub-folder per embodiment
                         (e.g. Dataset_Robotwin_Subtask/). Used by action training and
                         the KI subtask/action streams.

Optional:
  QWEN_OUTPUT_DIR      Checkpoint output base  (default: <project_root>/checkpoints)

Usage in config files:
    import paths as _paths
    _BASE_MODEL   = _paths.BASE_MODEL
    _OUTPUT_BASE  = _paths.OUTPUT_BASE
"""

import os as _os

# Absolute path to the project root (the directory containing this file).
PROJECT_ROOT = _os.path.dirname(_os.path.abspath(__file__))

BASE_MODEL    = _os.environ.get("QWEN_BASE_MODEL",    "")
PRETRAIN_DATA = _os.environ.get("QWEN_PRETRAIN_DATA", "")
ACTION_DATA   = _os.environ.get("QWEN_ACTION_DATA",   "")
OUTPUT_BASE   = _os.environ.get("QWEN_OUTPUT_DIR",
                                _os.path.join(PROJECT_ROOT, "checkpoints"))
