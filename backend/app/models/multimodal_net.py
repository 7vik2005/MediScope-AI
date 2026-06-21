import torch
import torch.nn as nn

class MultimodalClinicalClassifier(nn.Module):
    """
    Multimodal PyTorch Neural Network for Healthcare Classification.
    Combines:
    - Tabular clinical data (Age, Gender, BMI, vitals, lab results)
    - Unstructured text embeddings (Sentence-transformers/BioBERT embeddings)
    Outputs:
    - Multilabel probabilities for Diabetes, Hypertension, Heart Disease, Stroke Risk, Kidney Disease.
    """
    def __init__(self, tabular_dim: int = 10, text_dim: int = 384, num_classes: int = 5):
        super(MultimodalClinicalClassifier, self).__init__()
        
        # Tabular Feature Extractor
        self.tabular_net = nn.Sequential(
            nn.Linear(tabular_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Text Embedding Feature Extractor
        self.text_net = nn.Sequential(
            nn.Linear(text_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Combined Classification Head
        # Concat size: 32 (tabular) + 64 (text) = 96
        self.classifier = nn.Sequential(
            nn.Linear(32 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes) # Logits for each class
        )
        
    def forward(self, tabular_inputs: torch.Tensor, text_inputs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            tabular_inputs: (batch_size, tabular_dim)
            text_inputs: (batch_size, text_dim)
        Returns:
            logits: (batch_size, num_classes)
        """
        tab_features = self.tabular_net(tabular_inputs)
        text_features = self.text_net(text_inputs)
        
        # Concatenate features
        combined_features = torch.cat((tab_features, text_features), dim=1)
        
        # Predict multi-label logits
        logits = self.classifier(combined_features)
        return logits
