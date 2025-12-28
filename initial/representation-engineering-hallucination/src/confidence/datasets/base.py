from abc import ABC, abstractmethod
from confidence.schemas.base import Conversation
from confidence.summary.base import SummaryBase
from confidence.evaluation.base import EvaluationBase

class DatasetBase(ABC):
    @property
    @abstractmethod
    def id(self) -> str: ...

    @property
    @abstractmethod
    def summary(self) -> SummaryBase: ...

    @property
    @abstractmethod
    def evaluation(self) -> EvaluationBase: ...

    @abstractmethod
    def load(self, *, n, cache_dir) -> list[Conversation]: ...
