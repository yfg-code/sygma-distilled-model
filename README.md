# SyGMa Distilled Model

A distilled machine learning model that uses SyGMa-generated metabolites as features for toxicity prediction.

## Concept

Instead of training on molecular descriptors alone, this approach:
1. Generates metabolites for each compound using SyGMa
2. Computes molecular properties for each metabolite 
3. Creates an M×P tensor (M metabolites × P properties)
4. Trains a classifier (transformer/neural net) on these metabolite features
5. Evaluates on hepatotoxicity/clinical toxicity datasets

## Pipeline

```
Chemical SMILES → SyGMa → Metabolites → Properties → M×P Tensor → Classifier → Toxicity
```

## Dependencies

- sygma: Metabolite generation
- rdkit: Molecular property calculation
- torch: Neural network training
- pandas/numpy: Data handling
- scikit-learn: Evaluation metrics