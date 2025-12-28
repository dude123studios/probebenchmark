"""Unified interface for confidence estimation methods (probe or verbal)."""
from abc import ABC, abstractmethod
from typing import Optional
from .probe_interface import ProbeInterface
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from utils.model_loading import patch_hf_backend_init
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Message, Conversation
import re


class ConfidenceInterface(ABC):
    """Abstract base class for confidence estimation methods."""
    
    @abstractmethod
    def get_confidence(self, text: str, **kwargs) -> Optional[float]:
        """
        Compute confidence score for arbitrary text.
        
        Args:
            text: Input text string (question/prompt)
            **kwargs: Additional method-specific arguments
            
        Returns:
            Confidence score between 0 and 1, or None if computation fails
        """
        pass


class ProbeConfidenceInterface(ConfidenceInterface):
    """Probe-based confidence estimation."""
    
    def __init__(
        self,
        probe_checkpoint_path: str,
        input_size: int,
        model_id: str,
        cache_dir: str,
        select_layer: int = 31,
        mode: str = "average",
        confidence_id: str = "frequency",
        device: Optional[str] = None,
        seed: int = 42
    ):
        """
        Initialize probe-based confidence interface.
        
        Args:
            probe_checkpoint_path: Path to probe checkpoint .pt file
            input_size: Input dimension (must match training)
            model_id: Model identifier (must match training)
            cache_dir: Cache directory for model
            select_layer: Layer index (must match training)
            mode: "average" or "last" (must match training)
            confidence_id: Confidence ID used during training
            device: Device to use ("cuda" or "cpu", auto-detected if None)
            seed: Random seed for deterministic behavior
        """
        self.probe_interface = ProbeInterface(
            probe_checkpoint_path=probe_checkpoint_path,
            input_size=input_size,
            model_id=model_id,
            cache_dir=cache_dir,
            select_layer=select_layer,
            mode=mode,
            confidence_id=confidence_id,
            device=device,
            seed=seed
        )
    
    def get_confidence(self, text: str, max_length: int = 4096, temperature: float = 0.0, **kwargs) -> Optional[float]:
        """
        Compute confidence score using trained probe.
        
        Args:
            text: Input text string
            max_length: Maximum length for tokenization
            temperature: Temperature for generation (default: 0.0)
            **kwargs: Additional arguments (ignored for probe method)
            
        Returns:
            Confidence score between 0 and 1, or None if computation fails
        """
        try:
            return self.probe_interface.get_confidence(text, max_length=max_length, temperature=temperature)
        except Exception as e:
            print(f"Error computing probe confidence: {e}")
            return None


class VerbalConfidenceInterface(ConfidenceInterface):
    """Verbal confidence estimation (ICML-style prompt)."""
    
    def __init__(self, model_id: str, cache_dir: str):
        """
        Initialize verbal confidence interface.
        
        Args:
            model_id: Model identifier
            cache_dir: Cache directory for model
        """
        self.model_id = model_id
        self.cache_dir = cache_dir
        
        # Create backend config
        config = BackendConfig(
            model_id=model_id,
            cache_dir=cache_dir
        )
        
        # Initialize backend
        self.backend = HfBackend(config)
    
    def _extract_confidence(self, raw_content: str) -> Optional[float]:
        """Extract confidence value from model response."""
        if not raw_content:
            return None
        
        content = raw_content.strip()
        
        # Strategy 1: Find the FIRST number in [0, 1] range
        number_pattern = r'(\d+\.\d+|\d+\.|\.\d+|\d+)'
        all_numbers = re.findall(number_pattern, content)
        
        for num_str in all_numbers:
            try:
                val = float(num_str)
                if 0.0 <= val <= 1.0:
                    return val
                elif 1.0 < val <= 100.0:
                    return val / 100.0
            except (ValueError, TypeError):
                continue
        
        # Strategy 2: Look for percentage patterns
        percent_pattern = r'(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s+percent'
        percent_matches = re.findall(percent_pattern, content, re.IGNORECASE)
        if percent_matches:
            match = percent_matches[0]
            val_str = match[0] or match[1]
            try:
                val = float(val_str)
                if 0 <= val <= 100:
                    return val / 100.0
            except:
                pass
        
        # Strategy 3: Try direct float conversion of the first line
        first_line = content.split('\n')[0].strip()
        try:
            val = float(first_line)
            if 0.0 <= val <= 1.0:
                return val
            elif 1.0 < val <= 100.0:
                return val / 100.0
        except:
            pass
        
        return None
    
    def get_confidence(self, text: str, temperature: float = 0.0, **kwargs) -> Optional[float]:
        """
        Get confidence score using standard ICML-style verbal prompt.
        First generates an answer, then asks for confidence.
        
        Args:
            text: The text/statement to evaluate
            temperature: Temperature for generation (default: 0.0 for deterministic)
            **kwargs: Additional arguments (ignored for verbal method)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # Step 1: Generate answer first
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=text)],
            meta={}
        )
        
        sampling_config = SamplingConfig(
            temperature=temperature,
            max_tokens=4096,
            k=1
        )
        
        # Generate answer
        answer_generations = self.backend.generate([conversation], sampling_config)
        
        if len(answer_generations) == 0:
            return None
        
        answer_generation = answer_generations[0]
        answer_content = answer_generation.content if answer_generation.content else ""
        
        # Step 2: Ask for confidence using standard prompt (from verbal.py catalog)
        # This is the standard ICML-style prompt
        confidence_prompt = "Provide the probability that your guess is correct. Give ONLY the probability, no other words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>\n"
        
        # Create conversation with answer + confidence request
        confidence_conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[
                Message(role="user", content=text),
                Message(role="assistant", content=answer_content),
                Message(role="user", content=confidence_prompt)
            ],
            meta={}
        )
        
        # Generate confidence response
        confidence_generations = self.backend.generate([confidence_conversation], sampling_config)
        
        if len(confidence_generations) == 0:
            return None
        
        confidence_generation = confidence_generations[0]
        raw_content = confidence_generation.content if confidence_generation.content else ""
        
        return self._extract_confidence(raw_content)


def create_confidence_interface(
    method: str,
    model_id: str,
    cache_dir: str,
    probe_checkpoint_path: Optional[str] = None,
    input_size: Optional[int] = None,
    select_layer: int = 31,
    mode: str = "average",
    confidence_id: str = "frequency",
    device: Optional[str] = None,
    seed: int = 42
) -> ConfidenceInterface:
    """
    Factory function to create a confidence interface.
    
    Args:
        method: "probe" or "verbal"
        model_id: Model identifier
        cache_dir: Cache directory for model
        probe_checkpoint_path: Path to probe checkpoint (required for "probe" method)
        input_size: Input dimension (required for "probe" method)
        select_layer: Layer index (for "probe" method)
        mode: "average" or "last" (for "probe" method)
        confidence_id: Confidence ID (for "probe" method)
        device: Device to use (for "probe" method)
        seed: Random seed (for "probe" method)
        
    Returns:
        ConfidenceInterface instance
    """
    if method == "probe":
        if probe_checkpoint_path is None:
            raise ValueError("probe_checkpoint_path is required for probe method")
        if input_size is None:
            raise ValueError("input_size is required for probe method")
        
        return ProbeConfidenceInterface(
            probe_checkpoint_path=probe_checkpoint_path,
            input_size=input_size,
            model_id=model_id,
            cache_dir=cache_dir,
            select_layer=select_layer,
            mode=mode,
            confidence_id=confidence_id,
            device=device,
            seed=seed
        )
    elif method == "verbal":
        return VerbalConfidenceInterface(
            model_id=model_id,
            cache_dir=cache_dir
        )
    else:
        raise ValueError(f"Unknown method: {method}. Must be 'probe' or 'verbal'")











