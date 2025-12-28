import pyarrow as pa
import pyarrow.parquet as pq
import json
from typing import List
from confidence.schemas.base import Conversation, Message
from confidence.schemas.arrow import CONVERSATION_ARROW_SCHEMA

def to_table(conversations: List[Conversation]) -> pa.Table:
    rows = []
    for conversation in conversations:
        conversation_dict = dict(conversation)

        conversation_dict["meta_json"] = json.dumps(conversation_dict["meta"])
        del conversation_dict["meta"]
        conversation_dict["messages"] = [dict(message) for message in conversation_dict["messages"]]

        rows.append(conversation_dict)
    return pa.Table.from_pylist(rows, schema=CONVERSATION_ARROW_SCHEMA).sort_by("conversation_id")

def from_parquet(path: str) -> List[Conversation]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    conversations = []
    for row in rows:
        meta = json.loads(row["meta_json"])
        conversation_dict = {
            "conversation_id": row["conversation_id"],
            "dataset_id": row["dataset_id"],
            "messages": [Message(**m) for m in row["messages"]],
            "meta": meta
        }
        conversations.append(Conversation(**conversation_dict))
    return conversations
