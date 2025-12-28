from collections import defaultdict
from pydantic import BaseModel
from confidence.schemas.base import Conversation

def align_conversations(
    conversations: list[Conversation],
    *collections: list[BaseModel],
) -> tuple[list[Conversation], list[list[list[BaseModel]]]]:
    indexed = []
    for coll in collections:
        buckets = defaultdict(list)
        for g in coll:
            buckets[g.conversation_id].append(g)
        for items in buckets.values():
            items.sort(key=lambda x: x.rollout_id)
        indexed.append(buckets)

    aligned_conversations: List[Conversation] = list(conversations)
    aligned_collections: List[List[List[Generation]]] = [[] for _ in collections]

    for conv in conversations:
        cid = conv.conversation_id
        for i, buckets in enumerate(indexed):
            aligned_collections[i].append(buckets.get(cid, []))

    return aligned_conversations, aligned_collections
