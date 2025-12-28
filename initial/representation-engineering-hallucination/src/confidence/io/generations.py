import pyarrow as pa
import pyarrow.parquet as pq
import json
from typing import List
from confidence.schemas.base import Generation
from confidence.schemas.arrow import GENERATION_ARROW_SCHEMA

def to_table(generations: List[Generation]) -> pa.Table:
    rows = []
    for generation in generations:
        generation_dict = dict(generation)
        rows.append(generation_dict)
    return pa.Table.from_pylist(rows, schema=GENERATION_ARROW_SCHEMA).sort_by("conversation_id")

def from_parquet(path: str) -> List[Generation]:
    table = pq.read_table(path)
    rows = table.to_pylist()
    generations = []
    for row in rows:
        generations.append(Generation.model_validate(row))
    return generations
