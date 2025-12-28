from typing import List, Literal, Dict, Any, Optional
from pydantic import BaseModel, field_validator, ConfigDict
import torch

Role = Literal["system","user","assistant"]
Mode = Literal["average","last"]

class Message(BaseModel):
    role: Role
    content: str

class Conversation(BaseModel):
    conversation_id: str
    dataset_id: str
    messages: List[Message]
    meta: Dict[str, Any]

    def to_message_list(self) -> list[dict[str, Any]]:
        return [dict(message) for message in self.messages]

class Generation(BaseModel):
    conversation_id: str
    dataset_id: str
    model_id: str
    rollout_id: str
    content: str

class Summary(BaseModel):
    conversation_id: str
    dataset_id: str
    model_id: str
    rollout_id: str
    reasoning: str
    summary: str

class Evaluation(BaseModel):
    conversation_id: str
    dataset_id: str
    model_id: str
    rollout_id: str
    correct: bool

class Confidence(BaseModel):
    conversation_id: str
    dataset_id: str
    rollout_id: str
    confidence_id: str
    confidence: Optional[float]
    meta: Dict[str, Any]

class HiddenStates(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    conversation_id: str
    dataset_id: str
    model_id: str
    rollout_id: str
    confidence_id: str
    select_layer: int
    mode: Mode
    hidden_states: torch.Tensor

class DatasetSplit(BaseModel):
    dataset_id: str
    train_conversation_ids: list[str]
    validation_conversation_ids: list[str]
    test_conversation_ids: list[str]
    seed: int
