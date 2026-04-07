import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath("."))

from src.data_validator import validate_input


class TestDataValidator:
    def test_valid_dataframe(self):
        df = pd.DataFrame(
            {
                "Pregnancies": [1, 2],
                "Glucose": [120, 140],
                "BloodPressure": [70, 80],
                "SkinThickness": [20, 25],
                "Insulin": [80, 100],
                "BMI": [25.0, 30.0],
                "DiabetesPedigreeFunction": [0.5, 0.6],
                "Age": [30, 40],
                "Outcome": [0, 1],
            }
        )
        result = validate_input(df)
        assert isinstance(result, pd.DataFrame)

    def test_missing_columns_raises(self):
        df = pd.DataFrame({"Glucose": [120], "BMI": [25.0]})
        with pytest.raises(ValueError, match="Colonnes manquantes"):
            validate_input(df)

    def test_negative_glucose_raises(self):
        df = pd.DataFrame(
            {
                "Pregnancies": [1],
                "Glucose": [-10],
                "BloodPressure": [70],
                "SkinThickness": [20],
                "Insulin": [80],
                "BMI": [25.0],
                "DiabetesPedigreeFunction": [0.5],
                "Age": [30],
            }
        )
        with pytest.raises(ValueError, match="Glucose"):
            validate_input(df)

    def test_bmi_out_of_range_raises(self):
        df = pd.DataFrame(
            {
                "Pregnancies": [1],
                "Glucose": [120],
                "BloodPressure": [70],
                "SkinThickness": [20],
                "Insulin": [80],
                "BMI": [150.0],
                "DiabetesPedigreeFunction": [0.5],
                "Age": [30],
            }
        )
        with pytest.raises(ValueError, match="BMI"):
            validate_input(df)

    def test_non_binary_outcome_raises(self):
        df = pd.DataFrame(
            {
                "Pregnancies": [1],
                "Glucose": [120],
                "BloodPressure": [70],
                "SkinThickness": [20],
                "Insulin": [80],
                "BMI": [25.0],
                "DiabetesPedigreeFunction": [0.5],
                "Age": [30],
                "Outcome": [5],
            }
        )
        with pytest.raises(ValueError, match="Outcome"):
            validate_input(df)

    def test_validation_passes_without_outcome(self):
        df = pd.DataFrame(
            {
                "Pregnancies": [1],
                "Glucose": [120],
                "BloodPressure": [70],
                "SkinThickness": [20],
                "Insulin": [80],
                "BMI": [25.0],
                "DiabetesPedigreeFunction": [0.5],
                "Age": [30],
            }
        )
        result = validate_input(df)
        assert isinstance(result, pd.DataFrame)
