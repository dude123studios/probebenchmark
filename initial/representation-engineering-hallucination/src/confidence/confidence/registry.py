from typing import Callable, Dict
from confidence.confidence.base import ConfidenceBase

_REGISTRY : Dict[str, Callable[..., ConfidenceBase]] = {}

def register_confidence():
    def decorator(dataset_class: Callable[..., ConfidenceBase]) -> Callable[..., ConfidenceBase]:
        _REGISTRY[dataset_class.id] = dataset_class
        return dataset_class
    return decorator

def get(dataset_id):
    return _REGISTRY[dataset_id]

def list_confidences():
    return sorted(_REGISTRY.keys())
