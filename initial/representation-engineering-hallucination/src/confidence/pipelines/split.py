from pathlib import Path
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.hidden_states import from_pth
from confidence.utils import align_conversations
from sklearn.model_selection import train_test_split
from confidence.schemas.base import DatasetSplit

def split(dataset_id: str, train_size: float = 0.7, seed: int = 42, data_root_dir: str = "data") -> None:
    data_root_dir = Path(data_root_dir)

    conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
    hidden_states_path = data_root_dir / "hidden_states" / dataset_id / f"hidden_states.pth"

    conversations = from_parquet_conversations(conversations_path)
    hidden_states = from_pth(hidden_states_path)

    conversations, [hidden_states] = align_conversations(conversations, hidden_states)
    idx = [i for i, hidden_state_list in enumerate(hidden_states) if len(hidden_state_list)]
    conversations = [conversations[i] for i in idx]

    train_conversations, test_val_conversations = train_test_split(conversations, random_state=seed, train_size=train_size)
    test_conversations, val_conversations = train_test_split(test_val_conversations, random_state=seed, train_size=0.5)
    train_conversation_ids, val_conversation_ids, test_conversation_ids = ([x.conversation_id for x in y] for y in [train_conversations, val_conversations, test_conversations])

    dataset_split = DatasetSplit(dataset_id=dataset_id,
                                 train_conversation_ids=train_conversation_ids,
                                 validation_conversation_ids=val_conversation_ids,
                                 test_conversation_ids=test_conversation_ids,
                                 seed=seed)

    out_dir = data_root_dir / "splits" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "split.json"
    out_path.write_text(dataset_split.model_dump_json())
