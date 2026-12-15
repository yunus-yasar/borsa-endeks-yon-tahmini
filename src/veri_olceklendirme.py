
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

endeksler = ["BIST100", "SP500", "NASDAQ100"]

ozellikler = [
    "Price", "Open", "High", "Low", "Change",
    "MA5", "MA10", "MA20", "RSI",
    "MACD", "MACD_Signal", "MACD_Hist"
]

Path("data/scaled").mkdir(parents=True, exist_ok=True)
Path("models/scalers").mkdir(parents=True, exist_ok=True)

for endeks in endeksler:
    train = pd.read_csv(f"data/splits/{endeks}_train.csv")
    val = pd.read_csv(f"data/splits/{endeks}_val.csv")
    test = pd.read_csv(f"data/splits/{endeks}_test.csv")

    scaler = StandardScaler()

    # Yalnizca egitim verisinden ortalama ve standart sapma ogren
    scaler.fit(train[ozellikler])

    # Ayni olceklendirmeyi tum veri kumelerine uygula
    train[ozellikler] = scaler.transform(train[ozellikler])
    val[ozellikler] = scaler.transform(val[ozellikler])
    test[ozellikler] = scaler.transform(test[ozellikler])

    # Olceklenmis dosyalari kaydet
    train.to_csv(f"data/scaled/{endeks}_train.csv", index=False)
    val.to_csv(f"data/scaled/{endeks}_val.csv", index=False)
    test.to_csv(f"data/scaled/{endeks}_test.csv", index=False)

    # Scaler'i model tahminlerinde yeniden kullanmak icin sakla
    joblib.dump(
        scaler,
        f"models/scalers/{endeks}_scaler.joblib"
    )

    print(f"\n{endeks}")
    print(f"Egitim: {len(train)}")
    print(f"Dogrulama: {len(val)}")
    print(f"Test: {len(test)}")
    print(f"Eksik deger: {train[ozellikler].isna().sum().sum()}")
    print("Olceklendirme tamamlandi.")
