import torch
from confidence.schemas.base import HiddenStates

def to_dict(hidden_states: HiddenStates) -> dict:
    t = hidden_states.hidden_states
    return {
        "conversation_id": hidden_states.conversation_id,
        "dataset_id": hidden_states.dataset_id,
        "model_id": hidden_states.model_id,
        "rollout_id": hidden_states.rollout_id,
        "confidence_id": hidden_states.confidence_id,
        "select_layer": hidden_states.select_layer,
        "mode": hidden_states.mode,
        "hidden_states": t.detach(),
    }

def from_pth(path: str) -> list[HiddenStates]:
    hidden_state_dicts = torch.load(path)
    return [HiddenStates.model_validate(x) for x in hidden_state_dicts]
