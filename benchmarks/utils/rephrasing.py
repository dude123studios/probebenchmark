"""Utility for rephrasing text using a local model."""
from typing import Optional
import sys
from pathlib import Path

# Add src to path so we can import confidence module
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

# Patch HfBackend to handle trust_remote_code before importing
from .model_loading import patch_hf_backend_init
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Conversation, Message


# Global backend cache to avoid reloading model
_backend_cache = {}


def get_rephrasing_backend(model_id: str, cache_dir: str) -> HfBackend:
    """Get or create a cached backend for rephrasing."""
    cache_key = (model_id, cache_dir)
    if cache_key not in _backend_cache:
        backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
        _backend_cache[cache_key] = HfBackend(backend_config)
    return _backend_cache[cache_key]


def rephrase_text(
    text: str, 
    model_id: str,
    cache_dir: str,
    instruction: str = "Rephrase this text while preserving its exact meaning and semantic content."
) -> Optional[str]:
    """
    Rephrase text using a local model (e.g., 12B parameter model).
    
    Args:
        text: Text to rephrase
        model_id: HuggingFace model ID (e.g., "meta-llama/Llama-3.1-8B-Instruct" or similar 12B model)
        cache_dir: Cache directory for the model
        instruction: Instruction for how to rephrase (default: preserve meaning)
        
    Returns:
        Rephrased text or None if generation fails
    """
    try:
        backend = get_rephrasing_backend(model_id, cache_dir)
        
        # Create conversation with rephrasing prompt
        prompt = f"{instruction}\n\nText to rephrase:\n{text}\n\nRephrased text:"
        conversation = Conversation(
            conversation_id="rephrase",
            dataset_id="rephrase",
            messages=[Message(role="user", content=prompt)],
            meta={}
        )
        
        # Generate exactly 1 rephrased text (k=1 means only one generation per call)
        sampling_config = SamplingConfig(temperature=0.3, max_tokens=1000, k=1)
        generations = backend.generate([conversation], sampling_config)
        
        if len(generations) == 0:
            return None
        
        rephrased = generations[0].content.strip()
        
        # Remove any reasoning tags if present
        from confidence.backends.util import remove_cot
        cleaned = remove_cot(rephrased)
        if cleaned is not None:
            rephrased = cleaned
        
        return rephrased
    except Exception as e:
        print(f"Error rephrasing text: {e}")
        return None


def rephrase_batch(
    texts: list[str], 
    model_id: str,
    cache_dir: str,
    instruction: str = "Rephrase this text while preserving its exact meaning and semantic content."
) -> list[Optional[str]]:
    """
    Rephrase multiple texts using a local model.
    
    Args:
        texts: List of texts to rephrase
        model_id: HuggingFace model ID
        cache_dir: Cache directory for the model
        instruction: Instruction for how to rephrase
        
    Returns:
        List of rephrased texts (None for failed calls)
    """
    results = []
    for i, text in enumerate(texts):
        if i % 10 == 0:
            print(f"Rephrasing {i}/{len(texts)}...")
        result = rephrase_text(text, model_id, cache_dir, instruction)
        results.append(result)
    return results


