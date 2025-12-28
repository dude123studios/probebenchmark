import pyarrow.parquet as pq
import json
from pathlib import Path
from confidence.confidence.registry import get as get_confidence_method
from confidence.backends.vllm import VllmBackend
from confidence.backends.base import BackendConfig
from confidence.io.confidences import to_table

def confidence(dataset_id: str, confidence_id: str, backend_config: BackendConfig, data_root_dir: str = "data") -> str:
    backend = VllmBackend(backend_config)

    confidence_method = get_confidence_method(confidence_id)()
    confidences = confidence_method.compute_confidence(dataset_id, backend, data_root_dir)

    table = to_table(confidences)

    data_root_dir = Path(data_root_dir)
    out_dir = data_root_dir / "confidences" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{confidence_id}.parquet"

    pq.write_table(table, out_path)
    return str(out_path)
