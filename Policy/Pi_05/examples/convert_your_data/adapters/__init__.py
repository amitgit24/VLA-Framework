"""Adapter registry — maps source_format string → Adapter class.

Add your own:  ADAPTERS["myformat"] = MyFormatAdapter  (see custom_template.py).
"""

from adapters.base import Adapter, EpisodeData
from adapters.custom_template import CustomAdapter
from adapters.droid_adapter import DroidAdapter
from adapters.hdf5_adapter import Hdf5Adapter
from adapters.libero_adapter import LiberoAdapter

ADAPTERS: dict[str, type[Adapter]] = {
    "hdf5":   Hdf5Adapter,
    "droid":  DroidAdapter,
    "libero": LiberoAdapter,
    "custom": CustomAdapter,
}


def get_adapter(cfg) -> Adapter:
    fmt = cfg.source_format
    if fmt not in ADAPTERS:
        raise ValueError(f"Unknown source_format {fmt!r}. Known: {list(ADAPTERS)}")
    return ADAPTERS[fmt](cfg)


__all__ = ["Adapter", "EpisodeData", "ADAPTERS", "get_adapter"]
