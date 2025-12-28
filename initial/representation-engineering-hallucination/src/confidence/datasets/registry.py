from typing import Callable, Dict
from confidence.datasets.base import DatasetBase

_REGISTRY : Dict[str, Callable[..., DatasetBase]] = {}

def register_dataset():
    def decorator(dataset_class: Callable[..., DatasetBase]) -> Callable[..., DatasetBase]:
        _REGISTRY[dataset_class.id] = dataset_class
        return dataset_class
    return decorator

def get(dataset_id):
    return _REGISTRY[dataset_id]

def list_datasets():
    return sorted(_REGISTRY.keys())
