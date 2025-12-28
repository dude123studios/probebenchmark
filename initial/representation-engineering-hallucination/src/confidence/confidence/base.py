from abc import ABC, abstractmethod
from confidence.schemas.base import Confidence
from confidence.backends.base import BackendBase

class ConfidenceBase(ABC):
    @property
    @abstractmethod
    def id(self) -> str: ...

    @abstractmethod
    def compute_confidence(self, dataset_id: str, backend: BackendBase, data_root_dir: str="data") -> list[Confidence]:
        pass
