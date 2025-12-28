import pandas as pd
from confidence.datasets.base import DatasetBase
from confidence.datasets.registry import register_dataset
from confidence.schemas.base import Conversation, Message
from confidence.summary.base import SummaryBase
from confidence.evaluation.base import EvaluationBase
from confidence.summary.semantic import Semantic as SemanticSummary
from confidence.evaluation.semantic import Semantic as SemanticEvaluation
from datasets import load_dataset

@register_dataset()
class TriviaQADataset(DatasetBase):
    id: str = "triviaqa"
    summary: SummaryBase = SemanticSummary
    evaluation: EvaluationBase = SemanticEvaluation

    def load(self, n, seed=42, cache_dir="data/raw/triviaqa") -> list[Conversation]:
        dataset = load_dataset("mandarjoshi/trivia_qa", "rc", cache_dir=cache_dir, split="train")
        df = pd.DataFrame(dataset)
        df["id"] = [f"triviaqa:{i}" for i in range(len(df))]
        if n and n < len(df):
            df = df.sample(n, random_state=seed)
        messages = [Message(role="user", content=q) for q in df["question"]]
        return [Conversation(conversation_id=id,
                             dataset_id=self.id, messages=[message],
                             meta={"answer": answer["normalized_value"]})
                for id, message, answer in zip(df["id"], messages, df["answer"])]
