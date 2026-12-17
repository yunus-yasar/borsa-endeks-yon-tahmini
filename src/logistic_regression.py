
from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Kullanilacak endeksler ve ozellikler
endeksler = ["BIST100", "SP500", "NASDAQ100"]

ozellikler = [
    "Price", "Open", "High", "Low", "Change",
    "MA5", "MA10", "MA20", "RSI",
    "MACD", "MACD_Signal", "MACD_Hist"
]

# Kayit klasorlerini olustur
Path("models/logistic_regression").mkdir(parents=True, exist_ok=True)
Path("reports/results").mkdir(parents=True, exist_ok=True)

sonuclar = []

for endeks in endeksler:

    # Egitim ve dogrulama verilerini oku
    train = pd.read_csv(f"data/scaled/{endeks}_train.csv")
    val = pd.read_csv(f"data/scaled/{endeks}_val.csv")

    X_train = train[ozellikler]
    y_train = train["Target"]

    X_val = val[ozellikler]
    y_val = val["Target"]

    # Klasik Logistic Regression modeli
    model = LogisticRegression(max_iter=2000)

    # Modeli egit
    model.fit(X_train, y_train)

    # Dogrulama verisiyle tahmin yap
    tahminler = model.predict(X_val)

    # Performans metriklerini hesapla
    accuracy = accuracy_score(y_val, tahminler)
    precision = precision_score(y_val, tahminler, zero_division=0)
    recall = recall_score(y_val, tahminler, zero_division=0)
    f1 = f1_score(y_val, tahminler, zero_division=0)

    cm = confusion_matrix(y_val, tahminler, labels=[0, 1])

    print(f"\n{endeks} - Logistic Regression")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Modeli kaydet
    joblib.dump(
        model,
        f"models/logistic_regression/{endeks}_model.joblib"
    )

    sonuclar.append({
        "Endeks": endeks,
        "Model": "Logistic Regression",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

# Sonuclari CSV'ye kaydet
pd.DataFrame(sonuclar).to_csv(
    "reports/results/logistic_regression_validation.csv",
    index=False
)

print("\nLogistic Regression egitimi tamamlandi.")
print("Modeller ve dogrulama sonuclari kaydedildi.")
