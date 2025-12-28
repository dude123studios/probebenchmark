from pathlib import Path
from confidence.schemas.base import DatasetSplit
import json

def from_json(path: str):
    data = json.loads(Path(path).read_text())
    return DatasetSplit(**data)
