"""Minimal BaseModel stub for the vendored Magritte runtime.

The full ``raidium.rd.hub.utils.base_model.BaseModel`` includes hub upload/download
helpers (Azure/GCS/registry). The LP extraction docker only needs the basic
nn.Module + config storage pattern.
"""

from __future__ import annotations

from raidium.rd.hub.utils.config import Config
from torch import nn


class BaseModel(nn.Module):
    """Minimal base: stores the config and forwards to ``nn.Module``."""

    config_class: type = None  # type: ignore[assignment]
    _keys_to_ignore_on_save = None

    def __init__(self, config: Config) -> None:
        super().__init__()
        if not isinstance(config, Config):
            raise ValueError(
                f"Parameter config in `{type(self).__name__}(config)` should be an instance of class `Config`"
            )
        self.config = config
