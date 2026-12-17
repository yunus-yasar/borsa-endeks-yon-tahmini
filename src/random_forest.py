
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Endeksler ve kullanilacak ozellikler
endeksler = ["BIST100", "SP500", "NASDAQ100"]

ozellikler = [
    "Price", "Open", "High", "Low", "Change",
    "MA5", "MA10", "MA20", "RSI",
    "MACD", "MACD_Signal", "MACD_Hist"
]

# Kayit klasorlerini olustur
Path("models/random_forest").mkdir(parents=True, exist_ok=True)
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

    # Random Forest modeli
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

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

    print(f"\n{endeks} - Random Forest")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Egitilen modeli kaydet
    joblib.dump(
        model,
        f"models/random_forest/{endeks}_model.joblib"
    )

    # Sonuclari kaydet
    sonuclar.append({
        "Endeks": endeks,
        "Model": "Random Forest",
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

# Sonuclari CSV dosyasina kaydet
pd.DataFrame(sonuclar).to_csv(
    "reports/results/random_forest_validation.csv",
    index=False
)

print("\nRandom Forest egitimi tamamlandi.")
print("Modeller ve dogrulama sonuclari kaydedildi.")
