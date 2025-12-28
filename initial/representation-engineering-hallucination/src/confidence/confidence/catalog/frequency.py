from collections import defaultdict
from confidence.confidence.base import ConfidenceBase
from confidence.confidence.registry import register_confidence
from confidence.schemas.base import Confidence, Summary
from confidence.backends.base import BackendBase
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.summaries import from_parquet as from_parquet_summaries
from confidence.utils import align_conversations
from pathlib import Path

@register_confidence()
class Frequency(ConfidenceBase):
    id: str = "frequency"

    def _compute_frequency(self, summary_list: list[Summary]) -> list[Confidence]:
        freq = defaultdict(lambda: 0)
        for summary in summary_list:
            freq[summary.summary] += 1

        ret = []
        for summary in summary_list:
            ret.append(Confidence(conversation_id=summary.conversation_id,
                                  dataset_id=summary.dataset_id,
                                  rollout_id=summary.rollout_id,
                                  confidence_id=self.id,
                                  confidence=(freq[summary.summary] / len(summary_list)) if summary.summary != "Unknown" else 0.0,
                                  meta={},))
        return ret

    def compute_confidence(self, dataset_id: str, backend: BackendBase, data_root_dir: str="data") -> list[Confidence]:
        data_root_dir = Path(data_root_dir)
        conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
        summaries_path = data_root_dir / "summaries" / dataset_id / "summaries.parquet"

        conversations = from_parquet_conversations(str(conversations_path)) # Only load conversations for alignment
        summaries = from_parquet_summaries(str(summaries_path))

        conversations, [summaries] = align_conversations(conversations, summaries)

        confidences = [self._compute_frequency(summary_list) for summary_list in summaries]
        return list(sum(confidences, start=[]))
