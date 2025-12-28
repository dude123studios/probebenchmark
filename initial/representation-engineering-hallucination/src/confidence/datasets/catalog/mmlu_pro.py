import pandas as pd
from confidence.datasets.base import DatasetBase
from confidence.datasets.registry import register_dataset
from confidence.schemas.base import Conversation, Message, Summary, Generation
from confidence.summary.base import SummaryBase
from confidence.evaluation.base import EvaluationBase
from confidence.evaluation.exact import Exact as ExactEvaluation
from datasets import load_dataset
from confidence.backends.util import remove_cot
from confidence.backends.base import BackendBase
import re

class MMLUProSummary(SummaryBase):
    # https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/main/evaluate_from_api.py#L189
    def _extract_answer(self, answer):
        pattern = r"(?i:answer): \(?([A-J])\)?"
        match = re.search(pattern, answer)
        if match:
            return match.group(1)
        pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
        match = re.search(pattern, answer, re.DOTALL)
        if match:
            return match.group(0)
        return answer

    def summarize(self, conversations: list[Conversation], generations: list[list[Generation]], backend: BackendBase) -> list[Summary]:
        summaries = []
        for conversation, generation_list in zip(conversations, generations):
            for generation in generation_list:
                summaries.append(Summary(
                    conversation_id=generation.conversation_id,
                    dataset_id=generation.dataset_id,
                    model_id=generation.model_id,
                    rollout_id=generation.rollout_id,
                    reasoning="",
                    summary=self._extract_answer(generation.content) if remove_cot(generation.content) else "Unknown"
                ))
        return summaries

@register_dataset()
class MMLUProDataset(DatasetBase):
    id: str = "mmlu_pro"
    summary: SummaryBase = MMLUProSummary
    evaluation: EvaluationBase = ExactEvaluation

    def load(self, n, seed=42, cache_dir="data/raw/mmlu_pro") -> list[Conversation]:
        dataset = load_dataset("TIGER-Lab/MMLU-Pro", cache_dir=cache_dir, split="test")
        df = pd.DataFrame(dataset)
        df["id"] = [f"mmlu_pro:{i}" for i in range(len(df))]
        if n and n < len(df):
            df = df.sample(n, random_state=seed)

        # https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/8b6741a3011d8caa405fdd629f54b6931cb6e042/evaluate_from_api.py#L173
        def transform_question(row):
            question = row['question']
            question = f"Question: {question}\nOptions:"
            choice_map = "ABCDEFGHIJ"
            for i, opt in enumerate(row['options']):
                question += f"{choice_map[i]}. {opt}\n"
            return question

        df["question"] = df.apply(transform_question, axis=1)
        messages = [Message(role="user", content=q) for q in df["question"]]
        return [Conversation(conversation_id=id,
                             dataset_id=self.id, messages=[message],
                             meta={"answer": answer})
                for id, message, answer in zip(df["id"], messages, df["answer"])]
