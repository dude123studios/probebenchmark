from tqdm import tqdm
import torch

def train(probe, train_loader, val_loader, optimizer, criterion, epochs=500, 
          early_stop_patience=20, min_delta=1e-5, gradient_clip=1.0, 
          print_freq=10, scheduler=None):
    """
    Train probe with early stopping and regularization.
    
    Args:
        probe: The probe model
        train_loader: Training data loader
        val_loader: Validation data loader
        optimizer: Optimizer
        criterion: Loss function
        epochs: Maximum number of epochs
        early_stop_patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change to qualify as improvement
        gradient_clip: Maximum gradient norm for clipping
        print_freq: How often to print progress (in epochs)
        scheduler: Optional learning rate scheduler
    """
    device = next(probe.parameters()).device
    train_loss_history, val_loss_history = [], []
    
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_state = None
    
    for epoch in tqdm(range(epochs), desc="Epoch"):
        # Train
        probe.train()
        total_loss = 0.0
        num_batches = 0

        for x, y in train_loader:
            x, y = x.to(device).float(), y.to(device).float()

            optimizer.zero_grad()
            outputs = probe(x).squeeze(-1)
            loss = criterion(outputs, y)
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(probe.parameters(), gradient_clip)
            
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            
        avg_train = total_loss / num_batches if num_batches > 0 else 0.0
        train_loss_history.append(avg_train)

        # Validate
        probe.eval()
        v_total = 0.0
        num_val_batches = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device).float(), y.to(device).float()
                outputs = probe(x).squeeze(-1)
                v_total += criterion(outputs, y).item()
                num_val_batches += 1
                
        avg_val = v_total / num_val_batches if num_val_batches > 0 else 0.0
        val_loss_history.append(avg_val)
        
        # Learning rate scheduling
        if scheduler is not None:
            scheduler.step(avg_val)

        # Early stopping and best model tracking
        if avg_val < best_val_loss - min_delta:
            best_val_loss = avg_val
            best_epoch = epoch
            patience_counter = 0
            # Save best model state
            best_state = {
                'epoch': epoch,
                'model_state_dict': probe.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': avg_val,
                'train_loss': avg_train
            }
        else:
            patience_counter += 1

        # Print progress
        if (epoch + 1) % print_freq == 0 or epoch == 0:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch+1}/{epochs}] train={avg_train:.4f}  val={avg_val:.4f}  lr={lr:.6f}  best_epoch={best_epoch+1}")

        # Early stopping
        if patience_counter >= early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch+1}. Best validation loss: {best_val_loss:.4f} at epoch {best_epoch+1}")
            break
    
    # Load best model if we found one
    if best_state is not None:
        probe.load_state_dict(best_state['model_state_dict'])
        print(f"Loaded best model from epoch {best_epoch+1} with validation loss {best_val_loss:.4f}")

    return train_loss_history, val_loss_history, best_epoch
