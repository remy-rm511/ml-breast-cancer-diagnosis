from src.pipeline.data_ingestion import load_data
from src.pipeline.preprocessing import split_data
from src.models.training import train_models
from src.models.evaluation import evaluate_models, get_best_model

# 1. Load
df = load_data()

# 2. Split
X_train, X_test, y_train, y_test = split_data(df)

# 3. Train
best_models = train_models(X_train, y_train)

# 4. Evaluate
results = evaluate_models(best_models, X_test, y_test)

# 5. Best model
best_model = get_best_model(results)

import joblib

joblib.dump(best_models[best_model], "best_model.pkl") # Pour sauvegarder le meilleur modèle entraîné dans un fichier best_model.pkl, afin de pouvoir le recharger et l’utiliser plus tard sans le réentraîner.