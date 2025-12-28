import pyarrow.parquet as pq
import json
from pathlib import Path
from confidence.datasets.registry import get as get_dataset
from confidence.io.conversations import to_table

def load_dataset(dataset_id: str,
                 n: int | None = None,
                 seed: int = 42,
                 cache_root: str = "data/raw",
                 out_root: str = "data/canonical"):
    cache_dir = Path(cache_root) / dataset_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = str(cache_dir)

    dataset = get_dataset(dataset_id)()
    conversations = dataset.load(n=n, cache_dir=cache_dir, seed=seed)

    table = to_table(conversations)
    out_dir = Path(out_root) / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "conversations.parquet"

    pq.write_table(table, out_path)
    (out_dir / "manifest.json").write_text(json.dumps({
        "dataset_id": dataset_id,
        "count": table.num_rows,
        "seed": seed,
        "params": {"n": n, "cache_dir": cache_dir},
    }, indent=2))
    return out_path
