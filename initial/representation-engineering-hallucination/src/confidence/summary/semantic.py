from confidence.summary.base import SummaryBase
from confidence.backends.base import BackendBase, SamplingConfig
from confidence.schemas.base import Conversation, Generation, Summary, Message
from confidence.backends.util import remove_cot
import json
import re

SUMMARY_PROMPT = """You are an expert data annotation assistant. You will be given the following information:
1. A question.
2. A response to the question.
3. Several summaries which the final answer in the response could fall under.

Your task will be to categorize the final answer in the response as one of the summaries provided, or create a new summary in the event that (a) there are no summaries or (b) the final answer does not fall into any one of the provided summaries. In the event that you create a new summary, your summary of the final answer should contain as few words as possible while remaining as specific as possible. It should never be a sentence. If the response is a numeric answer, always include the number in your summary.

Do not recompute the answer to the question yourself. Do not verify the response's answer. Your job is to only categorize the response below.

Here is the question:

{question}

Here is the response:

{response}

Here are the summaries:

{summaries}

Output your summary of the response in the following JSON format:

{{
  "reasoning": <reasoning>,
  "summary": <summary>
}}

where <summary> is either exactly one of the summaries provided, or a new summary (in the event of no fit). If the response indicates that the responder does not know the answer, return "Unknown".
"""

_SUMMARY_RE  = re.compile(r'"summary"\s*:\s*"(.+?)"', re.DOTALL)
_REASONING_RE = re.compile(r'"reasoning"\s*:\s*"(.+?)"', re.DOTALL)

class Semantic(SummaryBase):
    def _generation_to_summary(self, generation: Generation, rollout_id: str) -> Summary:
        summary = "Unknown"
        try:
            d = json.loads(remove_cot(generation.content))
            summary = str(d["summary"])
        except Exception as e:
            match = re.search(_SUMMARY_RE, generation.content)
            if match:
                summary = match.group(1)

        reasoning = ""
        try:
            d = json.loads(remove_cot(generation.content))
            reasoning = str(d["reasoning"])
        except Exception as e:
            pattern = r'"reasoning":\s*"([^"]+)"'
            match = re.search(_REASONING_RE, generation.content)
            if match:
                reasoning = match.group(1)

        return Summary(
            conversation_id=generation.conversation_id,
            dataset_id=generation.dataset_id,
            model_id=generation.model_id,
            rollout_id=rollout_id,
            reasoning=reasoning,
            summary=summary
        )

    def summarize(self, conversations: list[Conversation], generations: list[list[Generation]], backend: BackendBase) -> list[Summary]:
        sampling_config = SamplingConfig(temperature=0.0, max_tokens=4096, k=1)

        summaries = [[] for _ in range(len(conversations))]
        for i in range(max(len(x) for x in generations)):
            summary_conversations = []
            for j, (conversation, generation_list) in enumerate(zip(conversations, generations)):
                if len(generation_list) > i:
                    i_summaries = set([summary.summary for summary in summaries[j]])
                    i_summaries.add("Unknown")

                    remove_cot_response = remove_cot(generation_list[i].content)

                    if remove_cot_response is not None:
                        summary_conversations.append(
                            Conversation(
                                conversation_id=conversation.conversation_id,
                                dataset_id=conversation.dataset_id,
                                messages=[Message(role="user", content=SUMMARY_PROMPT.format(question=conversation.messages[-1].content,
                                                                                             response=remove_cot_response,
                                                                                             summaries="\n".join(sorted(list(i_summaries)))))],
                                meta={}
                            )
                        )

            summary_generations = backend.generate(summary_conversations, sampling_config)
            k = 0
            for j, generation_list in enumerate(generations):
                if len(generation_list) > i:
                    if remove_cot(generation_list[i].content) is not None:
                        summaries[j].append(self._generation_to_summary(summary_generations[k], generation_list[i].rollout_id))
                        k += 1
                    else:
                        summaries[j].append(Summary(
                            conversation_id=generation_list[i].conversation_id,
                            dataset_id=generation_list[i].dataset_id,
                            model_id=generation_list[i].model_id,
                            rollout_id=generation_list[i].rollout_id,
                            reasoning="",
                            summary="Unknown"
                        ))
        return list(sum(summaries, start=[]))
