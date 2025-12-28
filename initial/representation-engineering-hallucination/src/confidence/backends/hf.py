from confidence.backends.base import BackendCapability, SamplingConfig, BackendConfig, BackendBase
from transformers import AutoTokenizer, AutoModelForCausalLM
from confidence.schemas.base import Conversation, Generation, HiddenStates
from confidence.utils import align_conversations
from confidence.backends.util import remove_cot
from tqdm import tqdm
import torch

class HfBackend(BackendBase):
    capabilities = set([BackendCapability.HIDDEN_STATES, BackendCapability.GENERATE])

    def __init__(self, config: BackendConfig):
        super().__init__(config)
        self.model = AutoModelForCausalLM.from_pretrained(config.model_id, torch_dtype=torch.float16, device_map="auto", cache_dir=config.cache_dir).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_id, use_fast=False, cache_dir=config.cache_dir)
        # Ensure model stays in eval mode for deterministic inference
        self.model.eval()

    def generate(self, conversations: list[Conversation], sampling_config: SamplingConfig) -> list[Generation]:
        """Generate responses from conversations."""
        from transformers import GenerationConfig
        
        messages = [conversation.to_message_list() for conversation in conversations]
        
        # Apply chat template
        formatted_inputs = []
        for message in messages:
            formatted = self.tokenizer.apply_chat_template(
                message, 
                tokenize=False, 
                add_generation_prompt=True
            )
            formatted_inputs.append(formatted)
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_inputs, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=4096
        ).to(self.model.device)
        
        # Generation config
        generation_config = GenerationConfig(
            temperature=sampling_config.temperature,
            max_new_tokens=sampling_config.max_tokens,
            do_sample=sampling_config.temperature > 0,
            pad_token_id=self.tokenizer.eos_token_id if self.tokenizer.pad_token_id is None else self.tokenizer.pad_token_id
        )
        
        # Generate
        self.model.eval()
        with torch.no_grad():
            # Generate for each conversation separately to handle k > 1 correctly
            generations = []
            for conversation in conversations:
                # Get the input for this conversation
                conv_idx = conversations.index(conversation)
                conv_input_ids = inputs['input_ids'][conv_idx:conv_idx+1]
                conv_attention_mask = inputs['attention_mask'][conv_idx:conv_idx+1] if 'attention_mask' in inputs else None
                
                # Generate k sequences for this conversation
                gen_kwargs = {'input_ids': conv_input_ids}
                if conv_attention_mask is not None:
                    gen_kwargs['attention_mask'] = conv_attention_mask
                
                outputs = self.model.generate(
                    **gen_kwargs,
                    generation_config=generation_config,
                    num_return_sequences=sampling_config.k
                )
                
                # Extract generated tokens (skip input tokens)
                input_length = conv_input_ids.shape[1]
                for k_idx in range(sampling_config.k):
                    output_ids = outputs[k_idx][input_length:]
                    generated_text = self.tokenizer.decode(output_ids, skip_special_tokens=False)
                    
                    generations.append(Generation(
                        conversation_id=conversation.conversation_id,
                        dataset_id=conversation.dataset_id,
                        model_id=self.config.model_id,
                        rollout_id=str(k_idx),
                        content=generated_text
                    ))
        
        return generations

    # TODO: Need to support bos_token
    # TODO: Make tokenizer agnostic. Currently assuming that messages are concatenated, due to odd Qwen tokenization
    def hidden_states(self, conversations: list[Conversation], generations: list[Generation], confidence_id: str, max_length=4096, select_layer=48, mode="average", batch_size=4) -> list[HiddenStates]:
        # We need to check for end token in content due to Qwen tokenization behavior
        for generation in generations:
            if remove_cot(generation.content) is None:
                raise ValueError("</think> not found in generation.")

        conversations, [generations] = align_conversations(conversations, generations)
        messages = [conversation.to_message_list() for conversation in conversations]

        inputs = []
        for message, generation_list in zip(messages, generations):
            for generation in generation_list:
                inputs.append(self.tokenizer.apply_chat_template(message + [{"role": "assistant", "content": f"<SEP>{generation.content}"}], tokenize=False, add_generation_prompt=False))
        prompts, responses = zip(*[s.split("<SEP>") for s in inputs])

        padding_side = self.tokenizer.padding_side

        self.tokenizer.padding_side = "left"
        prompts_tokens = self.tokenizer(list(prompts), truncation=False, padding="longest", return_tensors="pt")
        self.tokenizer.padding_side = "right"
        responses_tokens = self.tokenizer(list(responses), truncation=True, padding="max_length", max_length=max_length, return_tensors="pt", add_special_tokens=False)

        self.tokenizer.padding_side = padding_side

        generations = [generation for generation_list in generations for generation in generation_list]

        ret = []
        for i in tqdm(range(0, len(generations), batch_size), desc="Hidden states batch", total=(len(generations) + batch_size - 1) // batch_size):
            input_ids = torch.cat([prompts_tokens['input_ids'][i:i+batch_size], responses_tokens['input_ids'][i:i+batch_size]], dim=1).to(self.model.device)
            attention_mask = torch.cat([prompts_tokens['attention_mask'][i:i+batch_size], responses_tokens['attention_mask'][i:i+batch_size]], dim=1).to(self.model.device)

            # Ensure model is in eval mode for deterministic inference
            self.model.eval()
            with torch.no_grad():
                hs = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)["hidden_states"]
            hs = list(hs[select_layer])
            for _hs, _attention_mask, _generation in zip(hs, list(attention_mask), generations[i:i+batch_size]):
                _hs = _hs[-max_length:, :]
                _mask = _attention_mask[-max_length:].bool()
                _hs = _hs[_mask]
                if mode == "average":
                    _hs = torch.mean(_hs, dim=0)
                elif mode == "last":
                    _hs = _hs[-1]
                else:
                    raise ValueError("Invalid mode.")

                ret.append(HiddenStates(
                    conversation_id=_generation.conversation_id,
                    dataset_id=_generation.dataset_id,
                    model_id=self.config.model_id,
                    rollout_id=_generation.rollout_id,
                    confidence_id=confidence_id,
                    select_layer=select_layer,
                    mode=mode,
                    hidden_states=_hs.cpu()
                ))
        return ret
