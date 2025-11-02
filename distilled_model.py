"""
SyGMa Distilled Model Pipeline
Uses SyGMa-generated metabolites as features for toxicity prediction
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
import json
from tqdm import tqdm

# Chemistry imports
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski
    import sygma
    CHEMISTRY_AVAILABLE = True
except ImportError:
    CHEMISTRY_AVAILABLE = False
    print("Warning: Chemistry libraries not available. Install rdkit and sygma.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetaboliteFeatureGenerator:
    """Generate metabolite-based features using SyGMa"""
    
    def __init__(self, max_metabolites: int = 10, phase1_cycles: int = 1, phase2_cycles: int = 1):
        self.max_metabolites = max_metabolites
        self.phase1_cycles = phase1_cycles  
        self.phase2_cycles = phase2_cycles
        
        # Properties to calculate for each metabolite
        self.properties = [
            'MolWt', 'LogP', 'NumHDonors', 'NumHAcceptors', 'TPSA', 
            'NumRotatableBonds', 'NumAromaticRings', 'NumSaturatedRings',
            'NumAliphaticRings', 'RingCount', 'FractionCsp3', 'NumHeteroatoms'
        ]
        
    def get_molecular_properties(self, smiles: str) -> Dict[str, float]:
        """Calculate molecular properties for a SMILES string"""
        if not CHEMISTRY_AVAILABLE:
            # Return dummy properties for testing
            return {prop: np.random.random() for prop in self.properties}
            
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {prop: 0.0 for prop in self.properties}
            
        props = {}
        try:
            props['MolWt'] = Descriptors.MolWt(mol)
            props['LogP'] = Crippen.MolLogP(mol)
            props['NumHDonors'] = Lipinski.NumHDonors(mol)
            props['NumHAcceptors'] = Lipinski.NumHAcceptors(mol)
            props['TPSA'] = Descriptors.TPSA(mol)
            props['NumRotatableBonds'] = Descriptors.NumRotatableBonds(mol)
            props['NumAromaticRings'] = Descriptors.NumAromaticRings(mol)
            props['NumSaturatedRings'] = Descriptors.NumSaturatedRings(mol)
            props['NumAliphaticRings'] = Descriptors.NumAliphaticRings(mol)
            props['RingCount'] = Descriptors.RingCount(mol)
            props['FractionCsp3'] = Descriptors.FractionCsp3(mol)
            props['NumHeteroatoms'] = Descriptors.NumHeteroatoms(mol)
        except:
            props = {prop: 0.0 for prop in self.properties}
            
        return props
    
    def generate_metabolites(self, parent_smiles: str) -> List[Tuple[str, float]]:
        """Generate metabolites using SyGMa"""
        if not CHEMISTRY_AVAILABLE:
            # Return dummy metabolites for testing
            dummy_metabolites = [
                (parent_smiles, 1.0),  # Parent always included
                (f"C{parent_smiles[1:]}", 0.8),  # Dummy metabolite 1
                (f"O{parent_smiles}", 0.6),      # Dummy metabolite 2
            ]
            return dummy_metabolites[:self.max_metabolites]
            
        try:
            # Create SyGMa scenario
            scenario = sygma.Scenario([
                [sygma.ruleset['phase1'], self.phase1_cycles],
                [sygma.ruleset['phase2'], self.phase2_cycles]
            ])
            
            # Convert to molecule
            parent_mol = Chem.MolFromSmiles(parent_smiles)
            if parent_mol is None:
                return [(parent_smiles, 1.0)]
                
            # Run prediction
            metabolic_tree = scenario.run(parent_mol)
            metabolic_tree.calc_scores()
            metabolites = metabolic_tree.to_smiles()
            
            # Limit to max_metabolites
            return metabolites[:self.max_metabolites]
            
        except Exception as e:
            logger.warning(f"SyGMa failed for {parent_smiles}: {e}")
            return [(parent_smiles, 1.0)]
    
    def create_metabolite_tensor(self, parent_smiles: str) -> np.ndarray:
        """Create M×P tensor for a compound"""
        metabolites = self.generate_metabolites(parent_smiles)
        
        # Initialize tensor: M metabolites × P properties
        tensor = np.zeros((self.max_metabolites, len(self.properties)))
        
        for i, (met_smiles, probability) in enumerate(metabolites):
            if i >= self.max_metabolites:
                break
                
            props = self.get_molecular_properties(met_smiles)
            
            # Fill tensor row with properties, weighted by probability
            for j, prop_name in enumerate(self.properties):
                tensor[i, j] = props.get(prop_name, 0.0) * probability
        
        return tensor
    
    def process_dataset(self, smiles_list: List[str]) -> np.ndarray:
        """Process a list of SMILES into metabolite tensors"""
        tensors = []
        
        for smiles in tqdm(smiles_list, desc="Generating metabolite features"):
            tensor = self.create_metabolite_tensor(smiles)
            tensors.append(tensor)
            
        return np.array(tensors)


class MetaboliteDataset(Dataset):
    """PyTorch dataset for metabolite tensors"""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        
    def __len__(self):
        return len(self.features)
        
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class MetaboliteTransformer(nn.Module):
    """Transformer-based model for metabolite feature classification"""
    
    def __init__(self, max_metabolites: int, num_properties: int, 
                 hidden_dim: int = 128, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        
        self.max_metabolites = max_metabolites
        self.num_properties = num_properties
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_projection = nn.Linear(num_properties, hidden_dim)
        
        # Positional encoding for metabolites
        self.pos_encoding = nn.Parameter(torch.randn(max_metabolites, hidden_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x shape: (batch_size, max_metabolites, num_properties)
        batch_size = x.size(0)
        
        # Project to hidden dimension
        x = self.input_projection(x)  # (batch_size, max_metabolites, hidden_dim)
        
        # Add positional encoding
        x = x + self.pos_encoding.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Transformer encoding
        x = self.transformer(x)  # (batch_size, max_metabolites, hidden_dim)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch_size, hidden_dim)
        
        # Classification
        out = self.classifier(x)  # (batch_size, 1)
        
        return out.squeeze(-1)


class DistilledModelPipeline:
    """Main pipeline for training SyGMa distilled models"""
    
    def __init__(self, max_metabolites: int = 10, phase1_cycles: int = 1, 
                 phase2_cycles: int = 1, device: str = 'cpu'):
        self.device = device
        self.feature_generator = MetaboliteFeatureGenerator(
            max_metabolites, phase1_cycles, phase2_cycles
        )
        self.scaler = StandardScaler()
        self.model = None
        
    def load_sample_dataset(self) -> Tuple[List[str], List[int]]:
        """Load or create a sample dataset for testing"""
        # Sample SMILES with toxicity labels (1=toxic, 0=non-toxic)
        sample_data = [
            ('CCO', 0),  # Ethanol - relatively non-toxic
            ('CC(=O)O', 0),  # Acetic acid - generally safe
            ('c1ccccc1', 1),  # Benzene - toxic
            ('CCO[N+](=O)[O-]', 1),  # Ethyl nitrate - toxic
            ('CC(C)O', 0),  # Isopropanol - moderate toxicity
            ('c1ccc2c(c1)ccc3c2ccc4c3cccc4', 1),  # Anthracene - toxic
            ('COCCOCCOC', 0),  # Triethylene glycol dimethyl ether
            ('c1ccc(cc1)N', 1),  # Aniline - toxic
            ('CC(C)(C)O', 0),  # tert-Butanol
            ('c1ccc(cc1)O', 1),  # Phenol - toxic
        ]
        
        smiles_list = [smiles for smiles, _ in sample_data]
        labels = [label for _, label in sample_data]
        
        return smiles_list, labels
    
    def train(self, smiles_list: List[str], labels: List[int], 
              test_size: float = 0.2, epochs: int = 50, batch_size: int = 32):
        """Train the distilled model"""
        logger.info("Generating metabolite features...")
        
        # Generate features
        features = self.feature_generator.process_dataset(smiles_list)
        logger.info(f"Generated features shape: {features.shape}")
        
        # Normalize features
        original_shape = features.shape
        features_flat = features.reshape(-1, features.shape[-1])
        features_flat = self.scaler.fit_transform(features_flat)
        features = features_flat.reshape(original_shape)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        # Create datasets
        train_dataset = MetaboliteDataset(X_train, np.array(y_train))
        test_dataset = MetaboliteDataset(X_test, np.array(y_test))
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize model
        self.model = MetaboliteTransformer(
            max_metabolites=self.feature_generator.max_metabolites,
            num_properties=len(self.feature_generator.properties)
        ).to(self.device)
        
        # Training setup
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        train_losses = []
        test_losses = []
        
        logger.info("Starting training...")
        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0
            for batch_features, batch_labels in train_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_features)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            self.model.eval()
            test_loss = 0
            with torch.no_grad():
                for batch_features, batch_labels in test_loader:
                    batch_features = batch_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = self.model(batch_features)
                    loss = criterion(outputs, batch_labels)
                    test_loss += loss.item()
            
            train_losses.append(train_loss / len(train_loader))
            test_losses.append(test_loss / len(test_loader))
            
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Train Loss = {train_losses[-1]:.4f}, "
                           f"Test Loss = {test_losses[-1]:.4f}")
        
        # Final evaluation
        self.evaluate(X_test, y_test)
        
        return train_losses, test_losses
    
    def evaluate(self, X_test: np.ndarray, y_test: List[int]):
        """Evaluate the trained model"""
        if self.model is None:
            raise ValueError("Model not trained yet")
            
        self.model.eval()
        with torch.no_grad():
            test_features = torch.FloatTensor(X_test).to(self.device)
            predictions = self.model(test_features).cpu().numpy()
            
        # Calculate metrics
        y_pred_binary = (predictions > 0.5).astype(int)
        
        accuracy = accuracy_score(y_test, y_pred_binary)
        auc = roc_auc_score(y_test, predictions) if len(set(y_test)) > 1 else 0.0
        
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        logger.info(f"Test AUC: {auc:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_binary))
        
        return accuracy, auc


def main():
    """Main function to run the distilled model pipeline"""
    logger.info("Starting SyGMa Distilled Model Pipeline")
    
    # Initialize pipeline
    pipeline = DistilledModelPipeline(
        max_metabolites=5,  # Start small for testing
        phase1_cycles=1,
        phase2_cycles=1,
        device='cpu'
    )
    
    # Load sample dataset
    smiles_list, labels = pipeline.load_sample_dataset()
    logger.info(f"Loaded {len(smiles_list)} compounds")
    
    # Train model
    train_losses, test_losses = pipeline.train(
        smiles_list, labels, 
        epochs=30, 
        batch_size=4  # Small batch for sample data
    )
    
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    main()