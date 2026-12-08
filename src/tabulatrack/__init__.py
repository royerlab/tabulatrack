from importlib.metadata import PackageNotFoundError, version

from tabulatrack.tracker import TrackerConfig, track

try:
    __version__ = version("tabulatrack")
except PackageNotFoundError:
    __version__ = "uninstalled"

__all__ = ["TrackerConfig", "__version__", "track"]
