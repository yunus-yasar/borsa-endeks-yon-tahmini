
from pathlib import Path

import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Kullanilacak endeksler
endeksler = ["BIST100", "SP500", "NASDAQ100"]

# Ozellik muhendisligiyle olusturulan 14 ozellik
ozellikler = [
    "Return_1", "Return_3", "Return_5", "Return_10",
    "Intraday_Return", "Daily_Range",
    "MA5_Distance", "MA10_Distance", "MA20_Distance",
    "RSI", "MACD_Relative", "MACD_Signal_Relative",
    "MACD_Hist_Relative", "Volatility_10"
]

# Kayit klasorlerini olustur
Path("models/xgboost").mkdir(parents=True, exist_ok=True)
Path("reports/results").mkdir(parents=True, exist_ok=True)

sonuclar = []

for endeks in endeksler:

    # Egitim ve dogrulama verilerini oku
    train = pd.read_csv(f"data/features/{endeks}_train.csv")
    val = pd.read_csv(f"data/features/{endeks}_val.csv")

    X_train = train[ozellikler]
    y_train = train["Target"]

    X_val = val[ozellikler]
    y_val = val["Target"]

    # XGBoost modeli
    model = XGBClassifier(
        n_estimators=100,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    # Modeli egit
    model.fit(X_train, y_train)

    # Dogrulama verisiyle tahmin yap
    tahminler = model.predict(X_val)

    # Performans metriklerini hesapla
    accuracy = accuracy_score(y_val, tahminler)
    balanced = balanced_accuracy_score(y_val, tahminler)
    precision = precision_score(
        y_val, tahminler, zero_division=0
    )
    recall = recall_score(
        y_val, tahminler, zero_division=0
    )
    f1 = f1_score(
        y_val, tahminler, zero_division=0
    )

    cm = confusion_matrix(y_val, tahminler, labels=[0, 1])

    print(f"\n{endeks} - XGBoost")
    print(f"Accuracy         : {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced:.4f}")
    print(f"Precision        : {precision:.4f}")
    print(f"Recall           : {recall:.4f}")
    print(f"F1-Score         : {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)

    # Egitilen modeli kaydet
    joblib.dump(
        model,
        f"models/xgboost/{endeks}_model.joblib"
    )

    # Sonuclari kaydet
    sonuclar.append({
        "Endeks": endeks,
        "Model": "XGBoost",
        "Accuracy": accuracy,
        "Balanced_Accuracy": balanced,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

# Dogrulama sonuclarini CSV dosyasina kaydet
pd.DataFrame(sonuclar).to_csv(
    "reports/results/xgboost_validation.csv",
    index=False
)

print("\nXGBoost egitimi tamamlandi.")
print("Modeller ve dogrulama sonuclari kaydedildi.")
