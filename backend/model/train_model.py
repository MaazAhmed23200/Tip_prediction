import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

def train_model(df):
    """Train a machine  Learning model on the provided DataFrame"""

    x = df.drop("tip", axis = 1)
    y = df["tip"]

    # Indentify categorical and numerical columns

    categorical_cols = x.select_dtypes(include = ["category"]).columns
    numerical_cols = x.select_dtypes(exclude = ["category"]).columns

    # One hot encoding for categorical variables

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_cols),
            ("cat", OneHotEncoder(), categorical_cols)
        ]
    )

    # Create a pipline that first transforms the data then fits the model

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
        ]
    )

    # Split data into trainign and testing in 80 and 20
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    model.fit(x_train, y_train)
    return model
