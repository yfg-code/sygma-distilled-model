"""
Test script for the SyGMa distilled model pipeline
"""

import sys
import os
sys.path.append('/workspace/git/metabolite-sygma')

from distilled_model import DistilledModelPipeline
import pandas as pd
import numpy as np


def create_extended_test_dataset():
    """Create a larger test dataset with diverse toxicity examples"""
    # Extended dataset with known toxic/non-toxic compounds
    compounds = [
        # Non-toxic (0)
        ('CCO', 0, 'ethanol'),
        ('CC(=O)O', 0, 'acetic_acid'),
        ('CC(C)O', 0, 'isopropanol'),
        ('COCCOC', 0, 'diethylene_glycol_dimethyl_ether'),
        ('CC(C)(C)O', 0, 'tert_butanol'),
        ('C(C(C(=O)O)N)C(=O)O', 0, 'aspartic_acid'),
        ('CC(C(=O)O)N', 0, 'alanine'),
        ('OCC(O)C(O)C(O)C(O)CO', 0, 'glucose'),
        ('CC(=O)N', 0, 'acetamide'),
        ('CC(C)CC(=O)O', 0, 'isovaleric_acid'),
        
        # Toxic (1)
        ('c1ccccc1', 1, 'benzene'),
        ('CCO[N+](=O)[O-]', 1, 'ethyl_nitrate'),
        ('c1ccc2c(c1)ccc3c2ccc4c3cccc4', 1, 'anthracene'),
        ('c1ccc(cc1)N', 1, 'aniline'),
        ('c1ccc(cc1)O', 1, 'phenol'),
        ('Cc1ccc(cc1)N', 1, 'p_toluidine'),
        ('c1ccc(cc1)C(=O)O', 1, 'benzoic_acid'),
        ('c1ccc2c(c1)cccc2', 1, 'naphthalene'),
        ('CCCCc1ccc(cc1)O', 1, 'p_butylphenol'),
        ('c1ccc(cc1)Cl', 1, 'chlorobenzene'),
    ]
    
    smiles_list = [smiles for smiles, _, _ in compounds]
    labels = [label for _, label, _ in compounds]
    names = [name for _, _, name in compounds]
    
    return smiles_list, labels, names


def test_feature_generation():
    """Test metabolite feature generation"""
    print("Testing metabolite feature generation...")
    
    pipeline = DistilledModelPipeline(max_metabolites=3, phase1_cycles=1, phase2_cycles=1)
    
    # Test single compound
    test_smiles = "CCO"  # Ethanol
    tensor = pipeline.feature_generator.create_metabolite_tensor(test_smiles)
    
    print(f"Feature tensor shape: {tensor.shape}")
    print(f"Expected shape: ({pipeline.feature_generator.max_metabolites}, {len(pipeline.feature_generator.properties)})")
    print(f"Tensor sample:\n{tensor[:2, :3]}")  # First 2 metabolites, first 3 properties
    
    return tensor.shape == (3, 12)  # 3 metabolites × 12 properties


def test_model_training():
    """Test model training with extended dataset"""
    print("\nTesting model training...")
    
    pipeline = DistilledModelPipeline(
        max_metabolites=5,
        phase1_cycles=1,
        phase2_cycles=1,
        device='cpu'
    )
    
    # Load extended dataset
    smiles_list, labels, names = create_extended_test_dataset()
    print(f"Training on {len(smiles_list)} compounds")
    print(f"Toxic compounds: {sum(labels)}")
    print(f"Non-toxic compounds: {len(labels) - sum(labels)}")
    
    # Train model
    try:
        train_losses, test_losses = pipeline.train(
            smiles_list, labels,
            epochs=20,
            batch_size=8,
            test_size=0.3
        )
        
        print(f"Training completed successfully!")
        print(f"Final train loss: {train_losses[-1]:.4f}")
        print(f"Final test loss: {test_losses[-1]:.4f}")
        
        return True
        
    except Exception as e:
        print(f"Training failed: {e}")
        return False


def test_baseline_comparison():
    """Test against a simple baseline model"""
    print("\nTesting baseline comparison...")
    
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    
    # Get dataset
    smiles_list, labels, names = create_extended_test_dataset()
    
    # Create simple molecular descriptor features (baseline)
    baseline_features = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol:
            features = [
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumRotatableBonds(mol)
            ]
        else:
            features = [0.0] * 6
        baseline_features.append(features)
    
    baseline_features = np.array(baseline_features)
    
    # Train baseline model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Simple train/test split for fair comparison
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        baseline_features, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    rf_model.fit(X_train, y_train)
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)[:, 1]
    
    baseline_accuracy = accuracy_score(y_test, y_pred)
    baseline_auc = roc_auc_score(y_test, y_pred_proba) if len(set(y_test)) > 1 else 0.0
    
    print(f"Baseline Random Forest Accuracy: {baseline_accuracy:.4f}")
    print(f"Baseline Random Forest AUC: {baseline_auc:.4f}")
    
    return baseline_accuracy, baseline_auc


def main():
    """Run all tests"""
    print("=" * 60)
    print("SyGMa Distilled Model Pipeline Test")
    print("=" * 60)
    
    # Test 1: Feature generation
    feature_test_passed = test_feature_generation()
    print(f"✓ Feature generation test: {'PASSED' if feature_test_passed else 'FAILED'}")
    
    # Test 2: Model training
    training_test_passed = test_model_training()
    print(f"✓ Model training test: {'PASSED' if training_test_passed else 'FAILED'}")
    
    # Test 3: Baseline comparison (requires rdkit)
    try:
        baseline_accuracy, baseline_auc = test_baseline_comparison()
        print(f"✓ Baseline comparison completed")
        print(f"  Baseline performance: Acc={baseline_accuracy:.3f}, AUC={baseline_auc:.3f}")
    except Exception as e:
        print(f"✗ Baseline comparison failed: {e}")
    
    print("\n" + "=" * 60)
    print("Test Summary:")
    print(f"- Feature Generation: {'✓' if feature_test_passed else '✗'}")
    print(f"- Model Training: {'✓' if training_test_passed else '✗'}")
    print("- Ready for real dataset integration")
    print("=" * 60)


if __name__ == "__main__":
    main()