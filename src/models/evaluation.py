from sklearn.metrics import accuracy_score, classification_report


def evaluate_models(models, X_test, y_test):
    """
    Evaluate trained models on test set
    """

    results = {}

    for name, model in models.items():

        print(f"\n📊 Evaluating: {name}")

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        print("Accuracy:", acc)
        print(classification_report(y_test, y_pred))

        results[name] = acc

    return results


def get_best_model(results):
    """
    Return best model name
    """

    best_model = max(results, key=results.get)

    print(f"\n🏆 Best model: {best_model} (Accuracy: {results[best_model]})")

    return best_model