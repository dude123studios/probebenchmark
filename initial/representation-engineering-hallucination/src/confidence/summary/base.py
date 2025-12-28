from abc import ABC, abstractmethod
from confidence.schemas.base import Conversation, Generation, Summary
from confidence.backends.base import BackendBase

class SummaryBase(ABC):
    @abstractmethod
    def summarize(self, conversations: list[Conversation], generations: list[list[Generation]], backend: BackendBase) -> list[Summary]:
        pass
