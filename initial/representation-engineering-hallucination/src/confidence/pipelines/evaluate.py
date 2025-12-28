import pyarrow.parquet as pq
import json
from confidence.datasets.registry import get as get_dataset
from confidence.backends.vllm import VllmBackend
from confidence.backends.base import BackendConfig
from confidence.io.evaluations import to_table
from pathlib import Path

def evaluate(dataset_id: str, backend_config: BackendConfig, data_root_dir: str = "data") -> str:
    data_root_dir = Path(data_root_dir)

    dataset = get_dataset(dataset_id)

    backend = VllmBackend(backend_config)

    evaluator = dataset.evaluation()
    evaluations = evaluator.evaluate(dataset_id, backend, data_root_dir)

    table = to_table(evaluations)

    out_dir = data_root_dir / "evaluations" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "evaluations.parquet"

    pq.write_table(table, out_path)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset_id": dataset_id,
        "model_id": backend_config.model_id
    }, indent=2))
    return str(out_path)
