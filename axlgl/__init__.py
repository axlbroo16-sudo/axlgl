"""axlgl — Fast, cross-platform ModernGL PBR cinema renderer (Windows, macOS, Linux, Colab)."""

__version__ = "5.6.0"

from .renderer import create_context, render_bake, render_glb, main
from .gltf_skin import GLBScene

__all__ = ["__version__", "create_context", "render_bake", "render_glb", "main", "GLBScene"]
