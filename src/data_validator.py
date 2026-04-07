"""
Validateur de donnees d'entree pour l'inférence.

Verifie l'integrite des donnees avant de les passer au modele.
"""

import pandas as pd

REQUIRED_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Valide un DataFrame d'entree et leve ValueError en cas de probleme.

    Regles de validation :
    - Toutes les colonnes requises doivent etre presentes
    - Glucose ne peut pas etre negatif
    - BMI doit etre entre 0 et 100
    - Outcome (si present) doit etre binaire (0 ou 1)

    Args:
        df: DataFrame a valider.

    Returns:
        Le meme DataFrame si la validation passe.

    Raises:
        ValueError: Si une regle de validation est violee.
    """
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    if (df["Glucose"] < 0).any():
        raise ValueError("Glucose ne peut pas etre negatif")

    if ((df["BMI"] < 0) | (df["BMI"] > 100)).any():
        raise ValueError("BMI doit etre entre 0 et 100")

    if "Outcome" in df.columns:
        unique = set(df["Outcome"].unique())
        if not unique.issubset({0, 1}):
            raise ValueError(f"Outcome non binaire, valeurs trouvees : {unique}")

    return df
