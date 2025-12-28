import pyarrow as pa
import pyarrow.parquet as pq
from confidence.schemas.base import Summary
from confidence.schemas.arrow import SUMMARY_ARROW_SCHEMA

def to_table(summaries: list[Summary]) -> pa.Table:
    rows = [dict(summary) for summary in summaries]
    return pa.Table.from_pylist(rows, schema=SUMMARY_ARROW_SCHEMA).sort_by("conversation_id")

def from_parquet(path: str) -> list[Summary]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    summaries = []
    for row in rows:
        summaries.append(Summary.model_validate(row))
    return summaries
