"""Minimal Config stub for the vendored Magritte runtime.

The full ``raidium.rd.hub.utils.config.Config`` is a pydantic.BaseModel with
hub/upload metadata that the LP-extraction docker doesn't need. This stub keeps
the inheritance pattern ``class FooConfig(Config):`` working with arbitrary
keyword args, without pulling in pydantic / azure / gcs.
"""

from __future__ import annotations


class Config:
    """Permissive config base: subclasses declare typed class-level defaults
    (e.g. ``embed_dim: int = 384``); instances override per-keyword via __init__.
    """

    def __init__(self, **kwargs: object) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __repr__(self) -> str:
        attrs = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in attrs.items())})"
