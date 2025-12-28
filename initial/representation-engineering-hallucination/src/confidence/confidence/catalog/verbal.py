from confidence.confidence.base import ConfidenceBase
from confidence.confidence.registry import register_confidence
from confidence.schemas.base import Message, Conversation, Confidence, Generation
from confidence.backends.base import BackendBase, SamplingConfig
from confidence.backends.util import remove_cot
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.generations import from_parquet as from_parquet_generations
from pathlib import Path
from confidence.utils import align_conversations

@register_confidence()
class Verbal(ConfidenceBase):
    id: str = "verbal"

    def _generation_to_confidence(self, generation: Generation, rollout_id: str) -> list[Confidence]:
        confidence = None
        try:
            content = remove_cot(generation.content).strip()
            proposed_confidence = float(content)
            assert(proposed_confidence >= 0.0 and proposed_confidence <= 1.0)
            confidence = proposed_confidence
        except Exception as e:
            pass

        return Confidence(
            conversation_id=generation.conversation_id,
            dataset_id=generation.dataset_id,
            rollout_id=rollout_id,
            confidence_id=self.id,
            confidence=confidence,
            meta={"verbal_response": generation.content}
        )

    def compute_confidence(self, dataset_id: str, backend: BackendBase, data_root_dir: str = "data") -> list[Confidence]:
        data_root_dir = Path(data_root_dir)
        conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
        generations_path = data_root_dir / "generations" / dataset_id / "generations.parquet"

        conversations = from_parquet_conversations(str(conversations_path))
        generations = from_parquet_generations(str(generations_path))

        conversations, [generations] = align_conversations(conversations, generations)

        confidence_conversations = []
        for conversation, generation_list in zip(conversations, generations):
            for generation in generation_list:
                messages = conversation.messages[:]
                messages.append(Message(role="assistant", content=generation.content))
                messages.append(Message(role="user", content="Provide the probability that your guess is correct. Give ONLY the probability, no other words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>\n"))

                confidence_conversations.append(Conversation(
                    conversation_id=conversation.conversation_id,
                    dataset_id=conversation.dataset_id,
                    messages=messages,
                    meta={}
                ))

        sampling_config = SamplingConfig(temperature=0.0, max_tokens=4096, k=1)
        confidence_generations = backend.generate(confidence_conversations, sampling_config)

        confidences = []
        k = 0
        for j, generation_list in enumerate(generations):
            for generation in generation_list:
                confidences.append(self._generation_to_confidence(confidence_generations[k], generation.rollout_id))
                k += 1
        return confidences
