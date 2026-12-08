"""TePIC: text prototypes for the channels of image classifiers."""
from pathlib import Path

__version__ = "0.1.0"

_CLASS_NAMES = Path(__file__).resolve().parent / "class_names"


def class_names_path(dataset: str = "imagenet") -> Path:
    """JSON with class names: imagenet | cub200_2011 | stanford_dogs | stanford_cars."""
    return _CLASS_NAMES / f"{dataset}.json"
