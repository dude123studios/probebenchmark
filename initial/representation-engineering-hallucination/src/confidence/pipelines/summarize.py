import pyarrow.parquet as pq
import json
from pathlib import Path
from confidence.backends.base import BackendConfig
from confidence.backends.vllm import VllmBackend
from confidence.datasets.registry import get as get_dataset
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.generations import from_parquet as from_parquet_generations
from confidence.io.summaries import to_table
from confidence.utils import align_conversations

def summarize(dataset_id: str, backend_config: BackendConfig, data_root_dir: str = "data") -> str:
    data_root_dir = Path(data_root_dir)
    conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
    generations_path = data_root_dir / "generations" / dataset_id / "generations.parquet"

    conversations = from_parquet_conversations(str(conversations_path))
    generations = from_parquet_generations(str(generations_path))

    conversations, [generations] = align_conversations(conversations, generations)

    dataset = get_dataset(dataset_id)

    backend = VllmBackend(backend_config)

    summarizer = dataset.summary()
    summaries = summarizer.summarize(conversations, generations, backend)

    table = to_table(summaries)

    out_dir = data_root_dir / "summaries" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summaries.parquet"

    pq.write_table(table, out_path)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset_id": dataset_id,
        "model_id": backend_config.model_id
    }, indent=2))
    return str(out_path)
