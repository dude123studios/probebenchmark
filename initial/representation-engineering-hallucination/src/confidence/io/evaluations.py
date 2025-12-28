import pyarrow as pa
import pyarrow.parquet as pq
from confidence.schemas.base import Evaluation
from confidence.schemas.arrow import EVALUATION_ARROW_SCHEMA

def to_table(evaluations: list[Evaluation]) -> pa.Table:
    rows = [dict(evaluation) for evaluation in evaluations]
    return pa.Table.from_pylist(rows, schema=EVALUATION_ARROW_SCHEMA)

def from_parquet(path: str) -> list[Evaluation]:
    table = pq.read_table(path)
    return [Evaluation.model_validate(row) for row in table.to_pylist()]
