
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
)

endeksler = ["BIST100", "SP500", "NASDAQ100"]

# Ozellik muhendisligi ile olusturulan 14 ozellik
ozellikler = [
    "Return_1", "Return_3", "Return_5", "Return_10",
    "Intraday_Return", "Daily_Range",
    "MA5_Distance", "MA10_Distance", "MA20_Distance",
    "RSI", "MACD_Relative", "MACD_Signal_Relative",
    "MACD_Hist_Relative", "Volatility_10"
]

Path("models/random_forest").mkdir(parents=True, exist_ok=True)
Path("reports/results").mkdir(parents=True, exist_ok=True)

sonuclar = []

for endeks in endeksler:
    # Yeni verileri oku
    train = pd.read_csv(f"data/features/{endeks}_train.csv")
    val = pd.read_csv(f"data/features/{endeks}_val.csv")

    X_train = train[ozellikler]
    y_train = train["Target"]
    X_val = val[ozellikler]
    y_val = val["Target"]

    # Standart Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    tahminler = model.predict(X_val)

    accuracy = accuracy_score(y_val, tahminler)
    balanced = balanced_accuracy_score(y_val, tahminler)
    precision = precision_score(y_val, tahminler, zero_division=0)
    recall = recall_score(y_val, tahminler, zero_division=0)
    f1 = f1_score(y_val, tahminler, zero_division=0)
    cm = confusion_matrix(y_val, tahminler, labels=[0, 1])

    print(f"\n{endeks} - Random Forest")
    print(f"Accuracy         : {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")
    print(f"Precision        : {precision:.4f}")
    print(f"Recall           : {recall:.4f}")
    print(f"F1-Score         : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Mevcut model dosyasinin uzerine yaz
    joblib.dump(
        model,
        f"models/random_forest/{endeks}_model.joblib"
    )

    sonuclar.append({
        "Endeks": endeks,
        "Model": "Random Forest",
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

# Mevcut sonuc dosyasinin uzerine yaz
pd.DataFrame(sonuclar).to_csv(
    "reports/results/random_forest_validation.csv",
    index=False
)

print("\nRandom Forest egitimi tamamlandi.")
