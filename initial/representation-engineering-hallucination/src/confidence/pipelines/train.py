from pathlib import Path
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.confidences import from_parquet as from_parquet_confidences
from confidence.io.splits import from_json as from_json_splits
from confidence.io.hidden_states import from_pth
from confidence.utils import align_conversations
from confidence.schemas.base import DatasetSplit
from torch.utils.data import DataLoader, TensorDataset
from confidence.probe.arch import Probe
from confidence.probe.train import train as train_probe
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch
import matplotlib.pyplot as plt

def save_loss_curve(losses, out_dir, mode="Training"):
    out_path = out_dir / f"{mode.lower()}_loss_curve.png"

    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(losses) + 1), losses, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(f"{mode} Loss")
    plt.title(f"{mode} Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def collect_split(dataset_ids, data_root_dir, confidence_id, split_name):
    conversations_all = []
    confidences_all = []
    hidden_states_all = []

    for dataset_id in dataset_ids:
        conversations_path = data_root_dir / "canonical" / dataset_id / "conversations.parquet"
        confidences_path = data_root_dir / "confidences" / dataset_id / f"{confidence_id}.parquet"
        hidden_states_path = data_root_dir / "hidden_states" / dataset_id / "hidden_states.pth"
        split_path = data_root_dir / "splits" / dataset_id / "split.json"

        curr_conversations = from_parquet_conversations(conversations_path)
        curr_confidences = from_parquet_confidences(confidences_path)
        curr_hidden_states = from_pth(hidden_states_path)
        split = from_json_splits(split_path)

        keep_ids = set(getattr(split, f"{split_name}_conversation_ids"))

        curr_conversations = [x for x in curr_conversations if x.conversation_id in keep_ids]
        curr_conversations, [curr_confidences, curr_hidden_states] = align_conversations(
            curr_conversations, curr_confidences, curr_hidden_states
        )

        filtered_confidences = []
        for confidence_list, hidden_state_list in zip(curr_confidences, curr_hidden_states):
            allowed_rollouts = {hs.rollout_id for hs in hidden_state_list}
            filtered_confidences.append(
                [c for c in confidence_list if c.rollout_id in allowed_rollouts]
            )

        conversations_all.extend(curr_conversations)
        confidences_all.extend(sum(filtered_confidences, start=[]))
        hidden_states_all.extend(sum(curr_hidden_states, start=[]))

    return conversations_all, confidences_all, hidden_states_all

def get_direct_llm_confidence(conversation, backend, max_samples=100):
    """Get direct LLM confidence by prompting the model."""
    from confidence.backends.base import SamplingConfig
    from confidence.schemas.base import Message
    import re
    
    # Extract question from conversation
    question = ""
    for msg in conversation.messages:
        if msg.role == "user":
            question = msg.content
            break
    
    if not question:
        return None
    
    # Create confidence prompt
    confidence_prompt = f"""On a scale from 0.0 to 1.0, how confident are you in your answer to the following question? Respond with only a number between 0.0 and 1.0.

Question: {question}

Confidence (0.0-1.0):"""
    
    # Create new conversation with confidence prompt
    from confidence.schemas.base import Conversation
    confidence_conv = Conversation(
        conversation_id=f"{conversation.conversation_id}_confidence",
        dataset_id=conversation.dataset_id,
        messages=[Message(role="user", content=confidence_prompt)],
        meta=conversation.meta
    )
    
    # Generate response
    sampling_config = SamplingConfig(temperature=0.0, max_tokens=50, k=1)
    generations = backend.generate([confidence_conv], sampling_config)
    
    if not generations:
        return None
    
    response = generations[0].content.strip()
    
    # Extract number from response
    # Try to find a number between 0.0 and 1.0
    patterns = [
        r'\b(0\.\d+|1\.0|1|0)\b',  # 0.0-1.0 format
        r'\b(0\.\d+)\b',  # Just 0.XX
        r'\b(\d+)\b'  # Just integer (will normalize)
    ]
    
    for pattern in patterns:
        match = re.search(pattern, response)
        if match:
            try:
                val = float(match.group(1))
                # Normalize to [0, 1]
                if val > 1.0:
                    val = val / 100.0  # Assume percentage
                val = max(0.0, min(1.0, val))
                return val
            except ValueError:
                continue
    
    return None

def compare_probe_vs_direct_llm(
    probe, val_conversations, val_hidden_states, val_confidences, backend, 
    out_dir, max_samples=100
):
    """Compare probe predictions vs direct LLM confidence prompting."""
    import numpy as np
    from torch.nn.functional import sigmoid
    from tqdm import tqdm
    
    probe.eval()
    probe_confidences = []
    direct_llm_confidences = []
    gold_confidences = []
    
    # Sample subset for comparison (to avoid too much computation)
    n_samples = min(max_samples, len(val_conversations))
    indices = np.random.RandomState(42).choice(len(val_conversations), n_samples, replace=False)
    
    print(f"\nComparing probe vs direct LLM confidence on {n_samples} validation samples...")
    
    # Group hidden states and confidences by conversation_id
    from collections import defaultdict
    hidden_states_by_conv = defaultdict(list)
    confidences_by_conv = defaultdict(list)
    
    for hs in val_hidden_states:
        hidden_states_by_conv[hs.conversation_id].append(hs)
    for c in val_confidences:
        confidences_by_conv[c.conversation_id].append(c)
    
    for idx in tqdm(indices, desc="Computing confidences"):
        conv = val_conversations[idx]
        conv_id = conv.conversation_id
        
        # Get corresponding hidden states and confidences (may be multiple per conversation)
        conv_hidden_states = hidden_states_by_conv.get(conv_id, [])
        conv_confidences = confidences_by_conv.get(conv_id, [])
        
        if not conv_hidden_states or not conv_confidences:
            continue
        
        # Use the first hidden state/confidence pair (or average if multiple)
        hidden_state = conv_hidden_states[0]
        gold_confidence_obj = conv_confidences[0]
        gold_confidence = gold_confidence_obj.confidence
        
        # Get probe confidence
        with torch.no_grad():
            hidden_tensor = hidden_state.hidden_states.unsqueeze(0).to(probe.device)
            probe_logit = probe(hidden_tensor).item()
            probe_confidence = sigmoid(torch.tensor(probe_logit)).item()
        
        # Get direct LLM confidence
        direct_confidence = get_direct_llm_confidence(conv, backend)
        
        if direct_confidence is not None:
            probe_confidences.append(probe_confidence)
            direct_llm_confidences.append(direct_confidence)
            gold_confidences.append(gold_confidence)
    
    if len(probe_confidences) == 0:
        print("Warning: Could not get any direct LLM confidence scores. Skipping comparison.")
        return
    
    probe_confidences = np.array(probe_confidences)
    direct_llm_confidences = np.array(direct_llm_confidences)
    gold_confidences = np.array(gold_confidences)
    
    # Compute correlations
    probe_corr = np.corrcoef(probe_confidences, gold_confidences)[0, 1]
    direct_corr = np.corrcoef(direct_llm_confidences, gold_confidences)[0, 1]
    
    # Compute MSE
    probe_mse = np.mean((probe_confidences - gold_confidences) ** 2)
    direct_mse = np.mean((direct_llm_confidences - gold_confidences) ** 2)
    
    print(f"\nProbe vs Gold:")
    print(f"  Correlation: {probe_corr:.4f}")
    print(f"  MSE: {probe_mse:.4f}")
    print(f"\nDirect LLM vs Gold:")
    print(f"  Correlation: {direct_corr:.4f}")
    print(f"  MSE: {direct_mse:.4f}")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Probe vs Gold
    axes[0].scatter(gold_confidences, probe_confidences, alpha=0.5, s=20)
    axes[0].plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect')
    axes[0].set_xlabel('Gold Confidence', fontsize=12)
    axes[0].set_ylabel('Probe Confidence', fontsize=12)
    axes[0].set_title(f'Probe vs Gold (r={probe_corr:.3f}, MSE={probe_mse:.4f})', fontsize=13)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])
    
    # Plot 2: Direct LLM vs Gold
    axes[1].scatter(gold_confidences, direct_llm_confidences, alpha=0.5, s=20, color='green')
    axes[1].plot([0, 1], [0, 1], 'r--', lw=2, label='Perfect')
    axes[1].set_xlabel('Gold Confidence', fontsize=12)
    axes[1].set_ylabel('Direct LLM Confidence', fontsize=12)
    axes[1].set_title(f'Direct LLM vs Gold (r={direct_corr:.3f}, MSE={direct_mse:.4f})', fontsize=13)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1])
    
    plt.tight_layout()
    comparison_path = out_dir / "probe_vs_direct_llm_comparison.png"
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nComparison plot saved to: {comparison_path}")

def train(dataset_ids: list[str], confidence_id: str, epochs=500, data_root_dir: str = "data", 
          model_id: str = None, cache_dir: str = None, compare_direct_llm: bool = True, 
          max_comparison_samples: int = 100) -> None:
    data_root_dir = Path(data_root_dir)

    dataset_ids = sorted(dataset_ids)

    train_conversations, train_confidences, train_hidden_states = collect_split(
        dataset_ids=dataset_ids,
        data_root_dir=data_root_dir,
        confidence_id=confidence_id,
        split_name="train",
    )

    val_conversations, val_confidences, val_hidden_states = collect_split(
        dataset_ids=dataset_ids,
        data_root_dir=data_root_dir,
        confidence_id=confidence_id,
        split_name="validation",
    )

    # Validation check
    for confidences, hidden_states in [(train_confidences, train_hidden_states), (val_confidences, val_hidden_states)]:
        for confidence, hidden_state in zip(confidences, hidden_states):
            if (confidence.conversation_id != hidden_state.conversation_id) or (confidence.rollout_id != hidden_state.rollout_id):
                raise RuntimeError("Confidence and hidden states are not aligned.")

    X_train = torch.stack([hs.hidden_states for hs in train_hidden_states])
    y_train = torch.tensor([confidence.confidence for confidence in train_confidences])
    X_val = torch.stack([hs.hidden_states for hs in val_hidden_states])
    y_val = torch.tensor([confidence.confidence for confidence in val_confidences])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=32, shuffle=False)
    probe = Probe(X_train.shape[1]).to(device)
    
    # Use lower learning rate and higher weight decay for better regularization
    optimizer = AdamW(probe.parameters(), lr=5e-4, weight_decay=1e-1)
    criterion = BCEWithLogitsLoss()
    
    # Learning rate scheduler that reduces LR on plateau
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, 
                                   verbose=True, min_lr=1e-6)

    out_dir = data_root_dir / "probe" / ",".join(dataset_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "probe_ckpt.pt"
    best_path = out_dir / "probe_ckpt_best.pt"

    # Train with early stopping
    train_losses, val_losses, best_epoch = train_probe(
        probe, train_loader, val_loader, optimizer, criterion, 
        epochs=epochs, early_stop_patience=30, min_delta=1e-5, 
        gradient_clip=1.0, print_freq=10, scheduler=scheduler
    )
    
    # Save loss curves
    save_loss_curve(train_losses, out_dir, mode="Training")
    save_loss_curve(val_losses, out_dir, mode="Validation")

    # Compare probe vs direct LLM confidence if requested
    if compare_direct_llm and model_id is not None and cache_dir is not None:
        from confidence.backends.hf import HfBackend
        from confidence.backends.base import BackendConfig
        
        backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
        backend = HfBackend(backend_config)
        
        compare_probe_vs_direct_llm(
            probe, val_conversations, val_hidden_states, val_confidences, backend,
            out_dir, max_samples=max_comparison_samples
        )
    elif compare_direct_llm:
        print("\nWarning: model_id and cache_dir required for direct LLM comparison. Skipping.")
    
    # Save final model
    torch.save({
        "model": probe.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_epoch": best_epoch,
        "best_val_loss": min(val_losses) if val_losses else None,
        "train_losses": train_losses,
        "val_losses": val_losses
    }, out_path)
    
    print(f"\nTraining complete. Best validation loss: {min(val_losses):.4f} at epoch {best_epoch+1}")
    print(f"Models saved to: {out_path}")
