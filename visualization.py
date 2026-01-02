import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def correlation_heatmap(df):
    plt.figure(figsize=(7, 5))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()

def feature_importance(model, feature_names, model_name):
    if hasattr(model, "feature_importances_"):
        df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=False)

        plt.figure(figsize=(6, 4))
        sns.barplot(x="Importance", y="Feature", data=df)
        plt.title(f"Feature Importance - {model_name}")
        plt.show()
