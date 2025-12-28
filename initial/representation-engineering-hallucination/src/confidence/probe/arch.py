import torch.nn as nn

class Probe(nn.Module):
    def __init__(self, input_size, output_size=1, hidden_sizes=(512, 256), dropout_p=0.5):
        super(Probe, self).__init__()
        sizes = [input_size] + list(hidden_sizes) + [output_size]
        layers = []
        for i in range(1, len(sizes)):
            layers.append(nn.Linear(sizes[i-1], sizes[i]))
            if i < len(sizes) - 1:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(p=dropout_p))
        self.model = nn.Sequential(*layers)
        
        # Initialize weights for better training stability
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Xavier uniform for better training stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        # Ensure deterministic behavior during inference
        # Dropout is automatically disabled when model is in eval mode,
        # but we explicitly ensure eval mode is maintained
        return self.model(x)
    
    def eval(self):
        """Override eval to ensure dropout is disabled."""
        super().eval()
        # Explicitly disable dropout layers during evaluation
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.eval()
        return self
