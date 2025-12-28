"""Utility for loading and using trained probes to get confidence scores from text."""
import torch
import torch.backends.cudnn as cudnn
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

# Patch HfBackend to handle trust_remote_code before importing
from .model_loading import patch_hf_backend_init
patch_hf_backend_init()

from confidence.probe.arch import Probe
from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Conversation, Message, Generation
from confidence.backends.util import remove_cot


def set_deterministic_mode(seed=42):
    """Set PyTorch to deterministic mode for reproducible results."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Enable deterministic algorithms (may be slower)
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    # Disable CUDA benchmarking for deterministic behavior
    cudnn.deterministic = True
    cudnn.benchmark = False
    
    # Set environment variable for deterministic operations
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # For deterministic CUDA operations

class ProbeInterface:
    """Wrapper for loading and using trained probes."""
    
    def __init__(
        self,
        probe_checkpoint_path: str,
        input_size: int,
        model_id: str,
        cache_dir: str,
        select_layer: int = 31,  # Must match training: default in src/confidence/cli/main.py
        mode: str = "average",
        confidence_id: str = "frequency",
        device: str = None,
        seed: int = 42
    ):
        """
        Initialize probe interface.
        
        Args:
            probe_checkpoint_path: Path to probe checkpoint .pt file
            input_size: Input dimension (must match training)
            model_id: Model identifier (must match training)
            cache_dir: Cache directory for model
            select_layer: Layer index (must match training)
            mode: "average" or "last" (must match training)
            confidence_id: Confidence ID used during training
            device: Device to use ("cuda" or "cpu", auto-detected if None)
            seed: Random seed for deterministic behavior (default: 42)
        """
        # Set deterministic mode for reproducibility
        set_deterministic_mode(seed)
        
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        
        # Load probe
        checkpoint = torch.load(probe_checkpoint_path, map_location=self.device)
        self.probe = Probe(input_size=input_size).to(self.device)
        self.probe.load_state_dict(checkpoint["model"])
        self.probe.eval()  # This now properly disables dropout
        
        # Initialize backend
        backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
        self.backend = HfBackend(backend_config)
        self.select_layer = select_layer
        self.mode = mode
        self.confidence_id = confidence_id
        
    def get_confidence(self, text: str, max_length: int = 4096, temperature: float = 0.5) -> float:
        """
        Compute confidence score for arbitrary text.
        
        Args:
            text: Input text string (question/prompt)
            max_length: Maximum length for tokenization
            temperature: Temperature for generation (default: 0.5)
            
        Returns:
            Confidence score between 0 and 1
        """
        # Create conversation from text
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=text)],
            meta={}
        )
        
        # Generate REAL response from the model (not dummy!)
        # This matches how training data was created
        sampling_config = SamplingConfig(
            temperature=temperature,
            max_tokens=max_length,
            k=1  # Generate one response
        )
        
        # Generate actual response
        generations = self.backend.generate([conversation], sampling_config)
        
        if len(generations) == 0:
            raise ValueError("Failed to generate response")
        
        # Use the generated response
        generation = generations[0]
        
        # Ensure generation has the required format (with </think> tag)
        # If it doesn't have the tag, add it
        if remove_cot(generation.content) is None:
            # Add the thinking tag if missing
            generation = Generation(
                conversation_id=generation.conversation_id,
                dataset_id=generation.dataset_id,
                model_id=generation.model_id,
                rollout_id=generation.rollout_id,
                content=f"</think>{generation.content}"
            )
        
        # Extract hidden states from the REAL generation (same as training)
        # Note: hidden_states expects a flat list of Generation objects, not nested lists
        hidden_states_list = self.backend.hidden_states(
            conversations=[conversation],
            generations=[generation],  # Flat list, not nested
            confidence_id=self.confidence_id,
            max_length=max_length,
            select_layer=self.select_layer,
            mode=self.mode,
            batch_size=8  # Increased from 1 to better utilize GPU (H100s can handle larger batches)
        )
        
        if len(hidden_states_list) == 0:
            raise ValueError("Failed to extract hidden states")
        
        hidden_state = hidden_states_list[0].hidden_states  # shape: [hidden_dim]
        
        # Ensure proper dtype (hidden states should be float32 during training)
        # Training uses: torch.stack which preserves dtype, and DataLoader converts to float
        hidden_state = hidden_state.float()
        
        # Verify shape matches training input size
        if hidden_state.shape[0] != self.probe.model[0].in_features:
            raise ValueError(
                f"Hidden state dimension mismatch: got {hidden_state.shape[0]}, "
                f"expected {self.probe.model[0].in_features}. "
                f"Check that input_size matches training."
            )
        
        # Get confidence prediction
        self.probe.eval()
        with torch.no_grad():
            hidden_state_tensor = hidden_state.unsqueeze(0).to(self.device)  # [1, hidden_dim]
            
            # Forward pass through probe
            logit = self.probe(hidden_state_tensor).squeeze(-1)  # [1] -> scalar
            confidence = torch.sigmoid(logit).item()  # Convert logit to probability [0,1]
            
            # Debug: Print if confidence is stuck at extreme values
            if confidence < 0.01 or confidence > 0.99:
                # This might indicate the probe isn't well-calibrated or isn't working
                pass
        
        return confidence


def create_probe_interface(
    probe_checkpoint_path: str,
    input_size: int,
    model_id: str,
    cache_dir: str,
    select_layer: int = 48,
    mode: str = "average",
    confidence_id: str = "frequency"
) -> ProbeInterface:
    """Factory function to create a ProbeInterface."""
    return ProbeInterface(
        probe_checkpoint_path=probe_checkpoint_path,
        input_size=input_size,
        model_id=model_id,
        cache_dir=cache_dir,
        select_layer=select_layer,
        mode=mode,
        confidence_id=confidence_id
    )


