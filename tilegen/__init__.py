"""Procedural tileset generator: seamless blob (47) and corner (16) tilesets as PNG."""

from .render import Renderer, Style
from .layouts import blob47, wang16

__all__ = ["Renderer", "Style", "blob47", "wang16"]
__version__ = "0.1.0"
