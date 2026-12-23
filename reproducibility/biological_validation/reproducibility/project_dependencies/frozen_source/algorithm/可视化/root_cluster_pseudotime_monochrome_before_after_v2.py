"""Compatibility re-export of the exact CB pseudotime v2 implementation."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path

_path = Path(r"D:\桌面\BASE_CASCAT\algorithms\__pycache__\root_cluster_pseudotime_monochrome_before_after_v2.cpython-313.pyc")
if str(_path.parent) not in sys.path:
    sys.path.insert(0, str(_path.parent))
_spec = importlib.util.spec_from_file_location("_cb_root_pseudotime_v2", _path)
if _spec is None or _spec.loader is None:
    raise ImportError(_path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

# Route the original pseudotime implementation through the modern fixed-k and
# display-pruned refinement compatibility layer in this directory.
_base_path = Path(__file__).resolve().parent / "tree_refinement_before_after_v6_1.py"
_base_spec = importlib.util.spec_from_file_location("_cb_refinement_compat_local", _base_path)
if _base_spec is None or _base_spec.loader is None:
    raise ImportError(_base_path)
_base_module = importlib.util.module_from_spec(_base_spec)
_base_spec.loader.exec_module(_base_module)
_module.base = _base_module
for _name, _value in vars(_module).items():
    if not _name.startswith("__"):
        globals()[_name] = _value
