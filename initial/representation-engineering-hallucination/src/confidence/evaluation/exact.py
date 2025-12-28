from confidence.evaluation.base import EvaluationBase
from confidence.backends.base import BackendBase
from confidence.schemas.base import Conversation, Generation, Evaluation, Message
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.summaries import from_parquet as from_parquet_summaries
from confidence.utils import align_conversations
from confidence.backends.util import remove_cot
from pathlib import Path

class Exact(EvaluationBase):
    def evaluate(self, dataset_id: str, backend: BackendBase, data_root_dir: str="data") -> list[Evaluation]:
        data_root_dir = Path(data_root_dir)
        conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
        summaries_path = data_root_dir / "summaries" / dataset_id / "summaries.parquet"

        conversations = from_parquet_conversations(str(conversations_path))
        summaries = from_parquet_summaries(str(summaries_path))

        conversations, [summaries] = align_conversations(conversations, summaries)

        evaluations = []
        for conversation, summary_list in zip(conversations, summaries):
            for summary in summary_list:
                evaluations.append(Evaluation(
                    conversation_id=summary.conversation_id,
                    dataset_id=summary.dataset_id,
                    model_id=summary.model_id, # TODO: this doesnt make sense here
                    rollout_id=summary.rollout_id,
                    correct=(summary.summary == conversation.meta["answer"])
                ))
        return evaluations
