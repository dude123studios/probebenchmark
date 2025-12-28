from confidence.backends.base import BackendCapability, SamplingConfig, BackendConfig, BackendBase
from confidence.schemas.base import Conversation, Generation
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from typing import Any, Optional
import numpy as np

class VllmBackend(BackendBase):
    capabilities = set([BackendCapability.GENERATE, BackendCapability.LOGPROBS])
    think_end_token = "</think>"

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.llm = LLM(model=self.config.model_id, download_dir=self.config.cache_dir, tensor_parallel_size=4)
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, cache_dir=self.config.cache_dir)

    def _to_vllm_sampling(self, s: SamplingConfig) -> SamplingParams:
        return SamplingParams(temperature=s.temperature, n=s.k, max_tokens=s.max_tokens)

    def _last_index(self, l: list[Any], sl: list[Any]) -> Optional[int]:
        for i in range(len(l) - len(sl) + 1):
            if l[i:i+len(sl)] == sl:
                return i + len(sl)
        return None

    def generate(self, conversations: list[Conversation], sampling_config: SamplingConfig) -> list[Generation]:
        conversation_tokens = [self.tokenizer.apply_chat_template(conversation.to_message_list(), add_generation_prompt=True) for conversation in conversations]
        sampling_params = self._to_vllm_sampling(sampling_config)
        responses = self.llm.generate(prompt_token_ids=conversation_tokens, sampling_params=sampling_params)
        responses_content = [[output.text for output in response.outputs] for response in responses]
        generations = []
        for conversation, response in zip(conversations, responses):
            generations.extend([Generation(conversation_id=conversation.conversation_id, dataset_id=conversation.dataset_id, model_id=self.config.model_id, rollout_id=str(i), content=output.text) for i, output in enumerate(response.outputs)])
        return generations

    def logprobs(self, conversations: list[Conversation], sequences: list[str]) -> tuple[list[list[float]], list[str]]:
        conversation_tokens = [self.tokenizer.apply_chat_template(conversation.to_message_list(), add_generation_prompt=True) for conversation in conversations]
        sequence_tokens = [self.tokenizer.encode(sequence) for sequence in sequences]
        sampling_params = SamplingParams(temperature=0.0, max_tokens=4096, logprobs=10)

        think_end_token = self.think_end_token + "\n\n"
        think_end_token = self.tokenizer.encode(think_end_token)

        responses = self.llm.generate(prompt_token_ids=conversation_tokens, sampling_params=sampling_params)

        prob_ret = []
        text_ret = []
        for response in responses:
            prob_ret.append([])

            output = response.outputs[0]
            text_ret.append(output.text)
            last_index = self._last_index(output.token_ids, think_end_token)
            if last_index is None:
                for _ in range(len(sequence_tokens)):
                    prob_ret[-1].append(0.0)
                continue

            response_logprobs = output.logprobs[last_index:]
            for sequence_token_list in sequence_tokens:
                logprob_sum = 0.0
                for i, token in enumerate(sequence_token_list):
                    if i >= len(response_logprobs):
                        logprob_sum = float("-inf")
                        break
                    curr_logprob = response_logprobs[i].get(token, None)
                    if curr_logprob is None:
                        logprob_sum = float("-inf")
                        break
                    logprob_sum += curr_logprob.logprob

                prob_ret[-1].append(float(np.exp(logprob_sum)))

        return prob_ret, text_ret
