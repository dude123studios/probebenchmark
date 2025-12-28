from abc import ABC, abstractmethod
from confidence.schemas.base import Conversation, Generation, Evaluation
from confidence.backends.base import BackendBase

class EvaluationBase(ABC):
    @abstractmethod
    def evaluate(self, dataset_id: str, backend: BackendBase, data_root_dir: str="data") -> list[Evaluation]:
        pass
