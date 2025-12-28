import pyarrow as pa
import pyarrow.parquet as pq
import json
from confidence.schemas.base import Confidence
from confidence.schemas.arrow import CONFIDENCE_ARROW_SCHEMA

def to_table(confidences: list[Confidence]) -> pa.Table:
    rows = []
    for confidence in confidences:
        confidence_dict = confidence.model_dump()
        confidence_dict["meta_json"] = json.dumps(confidence_dict["meta"])
        del confidence_dict["meta"]
        rows.append(confidence_dict)
    return pa.Table.from_pylist(rows, schema=CONFIDENCE_ARROW_SCHEMA)

def from_parquet(path: str) -> list[Confidence]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    confidences = []
    for row in rows:
        meta = json.loads(row["meta_json"])
        confidence_dict = {
            "conversation_id": row["conversation_id"],
            "dataset_id": row["dataset_id"],
            "rollout_id": row["rollout_id"],
            "confidence_id": row["confidence_id"],
            "confidence": row["confidence"],
            "meta": meta
        }
        confidences.append(Confidence(**confidence_dict))
    return confidences
