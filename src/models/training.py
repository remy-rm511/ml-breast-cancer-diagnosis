from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

from src.models.model import get_models
from src.pipeline.preprocessing import create_preprocessing_pipeline


def get_param_grids():
    """
    Hyperparameter grids for each model
    """

    return {
        "logistic_regression": {
            "model__C": [0.1, 1, 10]
        },

        "random_forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20]
        },

        "gradient_boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5]
        },

        "hist_gradient_boosting": {
            "model__max_iter": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [None, 5],
        }
    }


def train_models(X_train, y_train):
    """
    Train all models with GridSearchCV
    """

    models = get_models()
    param_grids = get_param_grids()

    best_models = {}

    for name, model in models.items():

        print(f"\n🔍 Training: {name}")

        pipeline = Pipeline([
            ("preprocessing", create_preprocessing_pipeline()),
            ("model", model)
        ])

        grid = GridSearchCV(
            pipeline,
            param_grid=param_grids[name],
            cv=5,
            scoring="accuracy",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        print("Best params:", grid.best_params_)
        print("Best CV score:", grid.best_score_)

        best_models[name] = grid.best_estimator_

    return best_models