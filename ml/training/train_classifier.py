import os
import argparse
from typing import Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, roc_auc_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier
import mlflow
import mlflow.pytorch
import mlflow.xgboost

# Import local modules
from ml.utils.data_loader import generate_synthetic_clinical_data
from backend.app.models.multimodal_net import MultimodalClinicalClassifier
from backend.app.core.config import settings

# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Multimodal PyTorch Dataset
class MultimodalDataset(Dataset):
    def __init__(self, tabular_data: np.ndarray, text_embeddings: np.ndarray, labels: np.ndarray):
        self.tabular = torch.tensor(tabular_data, dtype=torch.float32)
        self.text = torch.tensor(text_embeddings, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.tabular[idx], self.text[idx], self.labels[idx]

def extract_text_features(notes: list, dimension: int = 384) -> np.ndarray:
    """
    Generates text embeddings.
    Tries to load sentence-transformers first, falls back to TF-IDF with PCA if offline.
    """
    print("Generating note representations...")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(notes, show_progress_bar=True)
        return np.array(embeddings)
    except Exception as e:
        print(f"Could not load SentenceTransformer: {e}. Falling back to TF-IDF vectorization.")
        # TF-IDF fallback
        vectorizer = TfidfVectorizer(max_features=dimension, stop_words='english')
        tfidf_features = vectorizer.fit_transform(notes).toarray()
        # Pad with zeros if less than target dimension
        if tfidf_features.shape[1] < dimension:
            pad = np.zeros((tfidf_features.shape[0], dimension - tfidf_features.shape[1]))
            tfidf_features = np.hstack([tfidf_features, pad])
        return tfidf_features

def evaluate_predictions(y_true: np.ndarray, y_pred_prob: np.ndarray, class_names: list) -> dict:
    """
    Computes standard classification metrics: F1, Precision, Recall, ROC-AUC.
    """
    y_pred = (y_pred_prob >= 0.5).astype(int)
    metrics = {}
    
    for i, class_name in enumerate(class_names):
        try:
            auc = roc_auc_score(y_true[:, i], y_pred_prob[:, i])
        except ValueError:
            auc = 0.5 # Handlers cases where all samples are of a single class
        f1 = f1_score(y_true[:, i], y_pred[:, i], zero_division=0)
        precision = precision_score(y_true[:, i], y_pred[:, i], zero_division=0)
        recall = recall_score(y_true[:, i], y_pred[:, i], zero_division=0)
        
        metrics[f"{class_name}_auc"] = float(auc)
        metrics[f"{class_name}_f1"] = float(f1)
        metrics[f"{class_name}_precision"] = float(precision)
        metrics[f"{class_name}_recall"] = float(recall)
        
    # Micro/Macro averages
    try:
        metrics["macro_auc"] = float(roc_auc_score(y_true, y_pred_prob, average="macro"))
    except ValueError:
        metrics["macro_auc"] = 0.5
    metrics["macro_f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["macro_precision"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    metrics["macro_recall"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    
    return metrics

def train_pytorch_model(
    train_loader: DataLoader, 
    val_loader: DataLoader, 
    val_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
    class_names: list,
    epochs: int = 15,
    lr: float = 0.001
) -> Tuple[nn.Module, dict]:
    """
    Trains the Multimodal PyTorch neural network.
    """
    model = MultimodalClinicalClassifier(tabular_dim=10, text_dim=384, num_classes=5).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    best_loss = float('inf')
    best_model_state = None
    
    print("\nTraining PyTorch Multimodal Classifier...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for tab, txt, labels in train_loader:
            tab, txt, labels = tab.to(device), txt.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(tab, txt)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * tab.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for tab, txt, labels in val_loader:
                tab, txt, labels = tab.to(device), txt.to(device), labels.to(device)
                outputs = model(tab, txt)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * tab.size(0)
        val_loss /= len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_loss:
            best_loss = val_loss
            best_model_state = model.state_dict().copy()
            
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Evaluate
    model.eval()
    val_tab, val_txt, val_labels = val_data
    with torch.no_grad():
        logits = model(torch.tensor(val_tab, dtype=torch.float32).to(device), 
                       torch.tensor(val_txt, dtype=torch.float32).to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
        
    metrics = evaluate_predictions(val_labels, probs, class_names)
    return model, metrics

def run_experiment(num_samples: int = 1200, epochs: int = 15, track_mlflow: bool = True):
    class_names = ["diabetes", "hypertension", "heart_disease", "stroke_risk", "kidney_disease"]
    
    # 1. Generate & preprocess data
    df, notes = generate_synthetic_clinical_data(num_samples=num_samples)
    
    # Text vectors
    text_features = extract_text_features(notes)
    
    # Tabular features and labels
    tabular_features = df[["age", "gender", "bmi", "systolic_bp", "diastolic_bp", "heart_rate", "cholesterol", "glucose", "creatinine", "hba1c"]].values
    labels = df[class_names].values
    
    # Split
    X_tab_train, X_tab_test, X_txt_train, X_txt_test, y_train, y_test = train_test_split(
        tabular_features, text_features, labels, test_size=0.2, random_state=42
    )
    
    # Standardize tabular features
    scaler = StandardScaler()
    X_tab_train = scaler.fit_transform(X_tab_train)
    X_tab_test = scaler.transform(X_tab_test)
    
    # Save standardizer parameters for inference pipeline
    scaler_params = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    
    # Initialize MLflow tracking if requested
    if track_mlflow:
        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        
        # Start MLflow run
        mlflow.start_run(run_name="MediScope_MultiModel_Training")
        mlflow.log_params({
            "num_samples": num_samples,
            "epochs": epochs,
            "device": str(device)
        })
        
    # --- 2. Train Baselines ---
    # Prepare combined data for scikit-learn/XGBoost (concatenate tabular and text representations)
    X_combined_train = np.hstack([X_tab_train, X_txt_train])
    X_combined_test = np.hstack([X_tab_test, X_txt_test])
    
    print("\n--- Training Baseline 1: Random Forest ---")
    rf_base = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
    rf_base.fit(X_combined_train, y_train)
    rf_preds_prob = np.array(rf_base.predict_proba(X_combined_test))
    # format of predict_proba output is (num_classes, num_samples, 2), extract probability of class 1
    rf_preds_prob = rf_preds_prob[:, :, 1].T
    rf_metrics = evaluate_predictions(y_test, rf_preds_prob, class_names)
    print("Random Forest Macro F1:", rf_metrics["macro_f1"])
    
    print("\n--- Training Baseline 2: XGBoost ---")
    xgb_base = MultiOutputClassifier(XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42))
    xgb_base.fit(X_combined_train, y_train)
    xgb_preds_prob = np.array(xgb_base.predict_proba(X_combined_test))
    xgb_preds_prob = xgb_preds_prob[:, :, 1].T
    xgb_metrics = evaluate_predictions(y_test, xgb_preds_prob, class_names)
    print("XGBoost Macro F1:", xgb_metrics["macro_f1"])
    
    print("\n--- Training Baseline 3: MLP Classifier (Sklearn) ---")
    mlp_base = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=100, random_state=42)
    mlp_base.fit(X_combined_train, y_train)
    # Sklearn MLP predict_proba returns class probabilities for multi-label directly if trained properly
    mlp_preds_prob = mlp_base.predict_proba(X_combined_test)
    mlp_metrics = evaluate_predictions(y_test, mlp_preds_prob, class_names)
    print("MLP Baseline Macro F1:", mlp_metrics["macro_f1"])
    
    # --- 3. Train PyTorch Multimodal Classifier ---
    train_dataset = MultimodalDataset(X_tab_train, X_txt_train, y_train)
    val_dataset = MultimodalDataset(X_tab_test, X_txt_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    pytorch_model, pytorch_metrics = train_pytorch_model(
        train_loader, val_loader, (X_tab_test, X_txt_test, y_test), class_names, epochs=epochs
    )
    print("PyTorch Multimodal Net Macro F1:", pytorch_metrics["macro_f1"])
    
    # --- 4. Ablation Studies (PyTorch) ---
    print("\n--- Running Ablation Study: Tabular Features Only ---")
    # Using 10 tabular dims and 384 text dims (padded with zero) to compare impact
    zero_text_train = np.zeros_like(X_txt_train)
    zero_text_test = np.zeros_like(X_txt_test)
    
    ablation_tab_train = DataLoader(MultimodalDataset(X_tab_train, zero_text_train, y_train), batch_size=32, shuffle=True)
    ablation_tab_val = DataLoader(MultimodalDataset(X_tab_test, zero_text_test, y_test), batch_size=32, shuffle=False)
    
    _, tab_metrics = train_pytorch_model(
        ablation_tab_train, ablation_tab_val, (X_tab_test, zero_text_test, y_test), class_names, epochs=epochs
    )
    
    print("\n--- Running Ablation Study: Text Features Only ---")
    zero_tab_train = np.zeros_like(X_tab_train)
    zero_tab_test = np.zeros_like(X_tab_test)
    
    ablation_txt_train = DataLoader(MultimodalDataset(zero_tab_train, X_txt_train, y_train), batch_size=32, shuffle=True)
    ablation_txt_val = DataLoader(MultimodalDataset(zero_tab_test, X_txt_test, y_test), batch_size=32, shuffle=False)
    
    _, txt_metrics = train_pytorch_model(
        ablation_txt_train, ablation_txt_val, (zero_tab_test, X_txt_test, y_test), class_names, epochs=epochs
    )
    
    # Log everything to MLflow
    if track_mlflow:
        # Log metrics
        for name, score in rf_metrics.items():
            mlflow.log_metric(f"RF_{name}", score)
        for name, score in xgb_metrics.items():
            mlflow.log_metric(f"XGB_{name}", score)
        for name, score in mlp_metrics.items():
            mlflow.log_metric(f"MLP_{name}", score)
        for name, score in pytorch_metrics.items():
            mlflow.log_metric(f"Multimodal_{name}", score)
        for name, score in tab_metrics.items():
            mlflow.log_metric(f"Ablation_Tabular_{name}", score)
        for name, score in txt_metrics.items():
            mlflow.log_metric(f"Ablation_Text_{name}", score)
            
        # Log models & parameters
        mlflow.log_dict(scaler_params, "scaler_params.json")
        mlflow.pytorch.log_model(pytorch_model, "multimodal_model")
        mlflow.xgboost.log_model(xgb_base, "xgb_baseline_model")
        
        mlflow.end_run()
        print("\nAll metrics logged to MLflow tracking database.")
        
    # Save the trained pytorch model locally for FastAPI consumption
    model_dir = os.path.join("backend", "app", "data", "models")
    os.makedirs(model_dir, exist_ok=True)
    
    torch.save(pytorch_model.state_dict(), os.path.join(model_dir, "multimodal_net.pth"))
    
    # Save representative background sample tensor (size 100x10) for SHAP DeepExplainer
    background_samples = X_tab_train[:100]
    np.save(os.path.join(model_dir, "background_data.npy"), background_samples)
    print("Background training samples exported for SHAP explainability.")
    
    # Save scaler params as numpy arrays or JSON for loading in FastAPI
    import json
    with open(os.path.join(model_dir, "scaler_params.json"), "w") as f:
        json.dump(scaler_params, f)
        
    print(f"Model saved successfully to {model_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MediScope AI Disease Predictor Models")
    parser.add_argument("--samples", type=int, default=1200, help="Number of synthetic samples")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking logging")
    args = parser.parse_args()
    
    run_experiment(num_samples=args.samples, epochs=args.epochs, track_mlflow=not args.no_mlflow)
