from confidence.confidence.base import ConfidenceBase
from confidence.confidence.registry import register_confidence
from confidence.schemas.base import Conversation, Confidence, Summary, Message
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.summaries import from_parquet as from_parquet_summaries
from confidence.utils import align_conversations
from confidence.backends.base import BackendBase
from pathlib import Path

@register_confidence()
class LogProb(ConfidenceBase):
    id: str = "logprob"

    def compute_confidence(self, dataset_id: str, backend: BackendBase, data_root_dir: str="data") -> list[Confidence]:
        data_root_dir = Path(data_root_dir)
        conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
        summaries_path = data_root_dir / "summaries" / dataset_id / "summaries.parquet"

        conversations = from_parquet_conversations(str(conversations_path))
        summaries = from_parquet_summaries(str(summaries_path))

        conversations, [summaries] = align_conversations(conversations, summaries)
        confidence_conversations = []
        for i, (conversation, summary_list) in enumerate(zip(conversations, summaries)):
            messages = conversation.messages
            for summary in summary_list:
                confidence_conversation = Conversation(
                    conversation_id=conversation.conversation_id,
                    dataset_id=conversation.dataset_id,
                    messages=[Message(role="user", content=f"Question: {messages[-1].content}\nProposed Answer: {summary.summary}\n(A) True\n(B) False\nOnly respond with A or B. The proposeed answer is:")],
                    meta={}
                )
                confidence_conversations.append(confidence_conversation)

        probs, text = backend.logprobs(confidence_conversations, ["A", "B"])

        confidences = []
        k = 0
        for j, summary_list in enumerate(summaries):
            for summary in summary_list:
                confidence = probs[k][0] / max(sum(probs[k]), 1e-6)
                confidences.append(Confidence(
                    conversation_id=summary.conversation_id,
                    dataset_id=summary.dataset_id,
                    rollout_id=summary.rollout_id,
                    confidence_id=self.id,
                    confidence=confidence,
                    meta={"text": text[k]}
                ))
                k += 1

        return confidences
