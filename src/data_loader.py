"""
Module de chargement et pretraitement des donnees pour le dataset Pima Indians Diabetes.

Fonctionnalites :
- Chargement depuis OpenML
- Remplacement des zeros medicalement impossibles par la mediane
- Split train/test stratifie
- Construction d'un preprocesseur scikit-learn
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


def load_diabetes_data() -> pd.DataFrame:
    """Charge le dataset Pima Indians Diabetes depuis OpenML.

    Returns:
        DataFrame avec les features et la colonne 'Outcome' (0/1).
    """
    dataset = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = dataset.frame.copy()
    df["Outcome"] = (df["class"] == "tested_positive").astype(int)
    df = df.drop(columns=["class"])
    return df


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Prepare les donnees pour l'entrainement : nettoyage + split stratifie.

    Remplace les zeros medicalement impossibles par la mediane, puis realise
    un split train/test stratifie pour preserver le ratio de classes.

    Args:
        df: DataFrame brut contenant les features et la colonne 'Outcome'.
        test_size: Proportion du dataset pour le test. Defaut: 0.2.
        random_state: Graine aleatoire pour la reproductibilite. Defaut: 42.

    Returns:
        Tuple (X_train, X_test, y_train, y_test, feature_names) :
            - X_train : shape [n_train, n_features], dtype float64
            - X_test  : shape [n_test, n_features], dtype float64
            - y_train : shape [n_train], valeurs {0, 1}
            - y_test  : shape [n_test], valeurs {0, 1}
            - feature_names : liste de n_features noms de colonnes

    Raises:
        KeyError: Si la colonne TARGET_COLUMN est absente du DataFrame.
    """
    zero_invalid = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_invalid:
        if col in df.columns:
            df[col] = df[col].replace(0, np.nan).fillna(df[col].median())

    feature_names = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_names].values.astype(np.float64)
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, feature_names


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    """Construit un preprocesseur ColumnTransformer pour les features numeriques.

    Le preprocesseur applique un imputation par la mediane puis un
    StandardScaler sur toutes les colonnes numeriques.

    Args:
        feature_names: Liste des noms de colonnes a pretraiter.

    Returns:
        ColumnTransformer pret a etre utilise dans un Pipeline.
    """
    numeric_features = list(range(len(feature_names)))
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, numeric_features)]
    )
    return preprocessor
