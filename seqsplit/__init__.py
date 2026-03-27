from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("seq-splitter")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"

from .api import split_fna

__all__ = ["split_fna", "__version__"]
