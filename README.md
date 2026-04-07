# TP MLOPS — Pipeline ML Fiable et Testable

## Description

Ce projet implémente un pipeline de classification (diabète) avec tests unitaires, qualité de code automatisée et détection de bugs ML silencieux.

## Structure

```
├── src/
│   ├── data_loader.py      # Chargement et preprocessing des données
│   ├── evaluate.py         # Calcul des métriques
│   ├── train.py            # Entraînement et sauvegarde du modèle
│   ├── data_validator.py   # Validation des données d'entrée
│   └── logger.py           # Configuration du logging
├── tests/
│   ├── conftest.py         # Fixtures partagées
│   ├── test_data_loader.py # Tests du preprocessing
│   ├── test_evaluate.py    # Tests des métriques
│   ├── test_pipeline.py    # Tests d'intégration
│   ├── test_data_validator.py
│   ├── test_logger.py
│   ├── test_regression.py
│   └── baseline.json       # Métriques de référence
├── config.py               # Configuration globale
├── pytest.ini              # Configuration pytest
├── .pre-commit-config.yaml # Hooks de qualité
└── requirements.txt        # Dépendances
```

## Installation

```bash
pip install -r requirements.txt
```

## Commandes

```bash
# Lancer tous les tests
pytest -v

# Tests avec couverture
pytest --cov=src --cov-report=term-missing

# Vérification qualité du code
pre-commit run --all-files

# Démonstration des bugs silencieux
python run_buggy.py
```

## Bugs détectés

| Bug | Test | Description |
|-----|------|-------------|
| Split non stratifié | `test_stratified_split_class_balance` | Ratio de classes faussé |
| Data leakage | `test_scaler_fitted_only_on_train` | Scaler fitté sur tout le dataset |
| Mauvaise cible | `test_target_is_binary` | Colonne cible incorrecte |
| ROC-AUC incorrect | `test_roc_auc_uses_probabilities_not_classes` | y_pred au lieu de y_proba |
| Pipeline incomplet | `test_pipeline_saved_includes_preprocessor` | Scaler non sauvegardé |
