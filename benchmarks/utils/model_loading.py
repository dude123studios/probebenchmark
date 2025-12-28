"""Utility to handle model loading with trust_remote_code for models like DeepSeek-R1.

This module provides a wrapper around HfBackend that handles models requiring
trust_remote_code=True by bypassing transformers' name validation.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download
import json
import os
import torch


def load_model_with_trust_remote_code(model_id: str, cache_dir: str, token: str = None):
    """
    Load model and tokenizer with trust_remote_code support, bypassing name validation.
    
    This function handles models like DeepSeek-R1 that require trust_remote_code=True
    but may not be recognized by transformers' AutoConfig name validation.
    
    Args:
        model_id: HuggingFace model identifier
        cache_dir: Cache directory for model files
        token: Optional HuggingFace token for gated models
        
    Returns:
        Tuple of (model, tokenizer, config)
    """
    # Expand cache_dir to handle ~ and relative paths
    cache_dir = os.path.expanduser(cache_dir)
    
    token_kwargs = {"token": token} if token else {}
    
    # Try to load config by downloading it directly to bypass name validation
    try:
        # Download config.json directly to bypass transformers' name check
        config_path = hf_hub_download(
            repo_id=model_id,
            filename="config.json",
            cache_dir=cache_dir,
            token=token,
        )
        
        # Expand path in case it contains ~
        config_path = os.path.expanduser(config_path)
        
        # Load config from file
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # Create config object from dict, bypassing the name check
        model_config = AutoConfig.from_dict(config_dict, trust_remote_code=True)
    except Exception as e:
        # Fallback: try standard loading (for models that transformers recognizes)
        try:
            model_config = AutoConfig.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                trust_remote_code=True,
                **token_kwargs
            )
        except Exception as e2:
            # Last resort: try without trust_remote_code (for standard models)
            model_config = AutoConfig.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                **token_kwargs
            )
    
    # Check GPU availability
    if torch.cuda.is_available():
        print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        device_map = "auto"  # Let accelerate handle device placement
    else:
        print("⚠️  WARNING: No GPU detected! Using CPU (will be very slow)")
        device_map = "cpu"
    
    # Load model with trust_remote_code
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
        cache_dir=cache_dir,
        trust_remote_code=True,
        config=model_config,
        **token_kwargs
    ).eval()
    
    # Verify model is on GPU
    if torch.cuda.is_available():
        # Check where model parameters are located
        first_param_device = next(model.parameters()).device
        if first_param_device.type == 'cuda':
            print(f"✅ Model loaded on GPU: {first_param_device}")
        else:
            print(f"⚠️  WARNING: Model is on {first_param_device}, not GPU!")
    else:
        print("⚠️  Model loaded on CPU (no GPU available)")
    
    # Load tokenizer with trust_remote_code
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=False,
        cache_dir=cache_dir,
        trust_remote_code=True,
        **token_kwargs
    )
    
    return model, tokenizer, model_config


def patch_hf_backend_init():
    """
    Monkey-patch HfBackend.__init__ to use trust_remote_code loading.
    
    This should be called before any HfBackend instances are created.
    """
    from confidence.backends.hf import HfBackend
    import torch
    
    # Store original __init__
    original_init = HfBackend.__init__
    
    def patched_init(self, config):
        """Patched __init__ that handles trust_remote_code."""
        from confidence.backends.base import BackendBase
        BackendBase.__init__(self, config)
        
        # Get token from environment or config
        token = getattr(config, 'token', None) or os.environ.get("HF_TOKEN", None)
        
        # Use our helper function to load model with trust_remote_code
        self.model, self.tokenizer, _ = load_model_with_trust_remote_code(
            model_id=config.model_id,
            cache_dir=config.cache_dir,
            token=token
        )
        
        # Set pad token if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token
    
    # Replace the __init__ method
    HfBackend.__init__ = patched_init

