"""
Module d'entrainement du modele RandomForest.

Construit un Pipeline complet (preprocessing + classifieur), l'entraine
et sauvegarde le pipeline entier (pas seulement le classifieur).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, RANDOM_STATE
from src.data_loader import build_preprocessor


def train_model(
    X_train,
    y_train,
    feature_names,
    run_name="model",
):
    """Entraîne un pipeline complet et sauvegarde le modele.

    Args:
        X_train: Features d'entrainement (numpy array).
        y_train: Cibles d'entrainement.
        feature_names: Liste des noms de features.
        run_name: Nom du fichier de modele sauvegarde.

    Returns:
        Le Pipeline sklearn entraine.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    preprocessor = build_preprocessor(feature_names)

    pipeline = Pipeline(
        [
            ("preprocessing", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    model_path = os.path.join(MODELS_DIR, f"{run_name}.pkl")
    joblib.dump(pipeline, model_path)

    print(f"Modele sauvegarde : {model_path}")
    return pipeline
