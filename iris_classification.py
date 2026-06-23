import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


def load_data():
    iris = load_iris()

    df = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    species_mapping = {
        0: "Setosa",
        1: "Versicolor",
        2: "Virginica"
    }

    df["species"] = pd.Series(
        iris.target
    ).map(species_mapping)

    return df


def prepare_data(df):

    X = df.drop("species", axis=1)

    y = df["species"]

    return X, y


def split_data(X, y):

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


def scale_data(X_train, X_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled


def train_model(X_train_scaled, y_train):

    model = KNeighborsClassifier(
        n_neighbors=1
    )

    model.fit(
        X_train_scaled,
        y_train
    )

    return model


def evaluate_model(model, X_test_scaled, y_test):

    y_pred = model.predict(
        X_test_scaled
    )

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )

    report = classification_report(
        y_test,
        y_pred
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    return accuracy, f1, report, cm


def save_outputs(report, cm):

    with open(
        "outputs/classification_report.txt",
        "w"
    ) as file:

        file.write(report)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Setosa", "Versicolor", "Virginica"],
        yticklabels=["Setosa", "Versicolor", "Virginica"]
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.savefig(
        "outputs/confusion_matrix.png",
        bbox_inches="tight"
    )

    plt.close()


def main():

    print("=" * 60)
    print("IRIS FLOWER CLASSIFICATION USING KNN")
    print("=" * 60)

    df = load_data()

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train_scaled, X_test_scaled = scale_data(
        X_train,
        X_test
    )

    model = train_model(
        X_train_scaled,
        y_train
    )

    accuracy, f1, report, cm = evaluate_model(
        model,
        X_test_scaled,
        y_test
    )

    save_outputs(
        report,
        cm
    )

    print(f"\nAccuracy : {accuracy:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:\n")
    print(report)

    print("\nOutputs Saved Successfully")


if __name__ == "__main__":
    main()