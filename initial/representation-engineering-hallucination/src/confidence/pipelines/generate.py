from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.backends.vllm import VllmBackend
from confidence.io.conversations import from_parquet
from confidence.io.generations import to_table
from pathlib import Path
import pyarrow.parquet as pq
import json

def generate(dataset_id: str, backend_config: BackendConfig, data_root_dir: str = "data") -> None:
    data_root_dir = Path(data_root_dir)
    conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"

    conversations = from_parquet(str(conversations_path))
    sampling_config = SamplingConfig(temperature=0.5, max_tokens=4096, k=16)
    backend = VllmBackend(backend_config)
    generations = backend.generate(conversations, sampling_config)

    table = to_table(generations)
    out_dir = data_root_dir / "generations" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "generations.parquet"

    pq.write_table(table, out_path)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset_id": dataset_id,
        "model_id": backend_config.model_id
    }, indent=2))
    return out_path
