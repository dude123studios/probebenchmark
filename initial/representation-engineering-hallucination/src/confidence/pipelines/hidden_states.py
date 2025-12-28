from pathlib import Path
from confidence.backends.base import BackendConfig
from confidence.backends.hf import HfBackend
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.generations import from_parquet as from_parquet_generations
from confidence.io.confidences import from_parquet as from_parquet_confidences
from confidence.io.hidden_states import to_dict as to_dict_hidden_states
from confidence.utils import align_conversations
from confidence.backends.util import remove_cot
import torch

def hidden_states(dataset_id: str, backend_config: BackendConfig, max_length: int = 4096, select_layer: int = 48, mode: str = "average", confidence_id: str = "frequency", data_root_dir: str = "data") -> None:
    data_root_dir = Path(data_root_dir)
    conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
    generations_path = data_root_dir / "generations" / dataset_id / "generations.parquet"
    confidences_path = data_root_dir / "confidences" / dataset_id / f"{confidence_id}.parquet"

    conversations = from_parquet_conversations(conversations_path)
    generations = from_parquet_generations(generations_path)
    confidences = from_parquet_confidences(confidences_path)

    conversations, [generations, confidences] = align_conversations(conversations, generations, confidences)

    sampled_conversations = []
    sampled_generations = []
    for conversation, generation_list, confidence_list in zip(conversations, generations, confidences):
        filtered = []
        for generation, confidence in zip(generation_list, confidence_list):
            if remove_cot(generation.content) is not None:
                filtered.append((generation, confidence))

        if len(filtered) >= 3:
            filtered = sorted(filtered, key=lambda t: t[1].confidence)
            n = len(filtered)
            picks = [filtered[0], filtered[n // 2], filtered[-1]]
            picks = [x for x, _ in picks]
            sampled_conversations.append(conversation)
            sampled_generations.extend(picks)

    backend = HfBackend(backend_config)
    hidden_states = backend.hidden_states(sampled_conversations, sampled_generations, max_length=max_length, select_layer=select_layer, mode=mode)

    hidden_states_dicts = [to_dict_hidden_states(hidden_state) for hidden_state in hidden_states]

    out_dir = data_root_dir / "hidden_states" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hidden_states.pth"

    torch.save(hidden_states_dicts, out_path)
    return out_path
