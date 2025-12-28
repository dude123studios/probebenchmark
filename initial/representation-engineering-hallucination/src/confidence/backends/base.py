from confidence.schemas.base import Conversation, Generation
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto

class BackendCapability(Enum):
    GENERATE = auto()
    LOGPROBS = auto()
    HIDDEN_STATES = auto()

@dataclass
class SamplingConfig:
    temperature: float
    max_tokens: int
    k: int

@dataclass
class BackendConfig:
    model_id: str
    cache_dir: str

class BackendBase(ABC):
    def __init__(self, config: BackendConfig):
        self.config = config

    @property
    @abstractmethod
    def capabilities(self) -> set[BackendCapability]: ...

    def generate(self, conversations: list[Conversation], sampling_config: SamplingConfig) -> list[Generation]:
        if BackendCapability("GENERATE") not in self.capabilities:
            raise NotImplementedError("Generate not implemented for this model backend.")

    def logprobs(self, conversations: list[Conversation], sequences: list[str]) -> list[list[float]]:
        if BackendCapability("LOGPROBS") not in self.capabilities:
            raise NotImplementedError("Logprobs not implemented for this model backend.")
