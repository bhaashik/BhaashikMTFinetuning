"""Bhaashik research tools. Model dependencies are loaded only when needed."""
__version__ = "0.1.1"

# Coexist with sibling PyAlign and EmbedAlign source checkouts in either order.
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
