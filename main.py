from data_loader import load_data, prepare_data
from modeling import train_models
from evaluation import evaluate
from visualization import correlation_heatmap, feature_importance

def main():
    # Load data
    df = load_data("Advertising.csv")

    # EDA
    correlation_heatmap(df)

    # Prepare data
    X, y = prepare_data(df)

    # Train models
    models, X_test, y_test = train_models(X, y)

    # Evaluate
    results = evaluate(models, X_test, y_test)
    print("\n📊 Model Comparison:\n")
    print(results.sort_values("R2 Score", ascending=False))

    # Best model
    best_model_name = results.sort_values(
        "R2 Score", ascending=False
    ).iloc[0]["Model"]

    best_model = models[best_model_name]
    print(f"\n🏆 Best Model: {best_model_name}")

    # Feature importance
    feature_importance(best_model, X.columns, best_model_name)

if __name__ == "__main__":
    main()
