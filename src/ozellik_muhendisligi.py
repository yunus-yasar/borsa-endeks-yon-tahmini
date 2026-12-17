
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Uzerinde calisacagimiz uc endeks
endeksler = ["BIST100", "SP500", "NASDAQ100"]

# Yeni model ozellikleri
ozellikler = [
    "Return_1",
    "Return_3",
    "Return_5",
    "Return_10",
    "Intraday_Return",
    "Daily_Range",
    "MA5_Distance",
    "MA10_Distance",
    "MA20_Distance",
    "RSI",
    "MACD_Relative",
    "MACD_Signal_Relative",
    "MACD_Hist_Relative",
    "Volatility_10",
]

Path("data/features").mkdir(parents=True, exist_ok=True)
Path("models/feature_scalers").mkdir(parents=True, exist_ok=True)

for endeks in endeksler:

    # Temizlenmis veriyi oku
    df = pd.read_csv(f"data/processed/{endeks}.csv")

    # Tarihe gore sirala
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Fiyatlardan yuzdesel getiri hesapla
    df["Return_1"] = df["Price"].pct_change(1) * 100
    df["Return_3"] = df["Price"].pct_change(3) * 100
    df["Return_5"] = df["Price"].pct_change(5) * 100
    df["Return_10"] = df["Price"].pct_change(10) * 100

    # Gun ici fiyat hareketi
    df["Intraday_Return"] = (
        (df["Price"] - df["Open"]) / df["Open"]
    ) * 100

    # Gunluk fiyat araligi
    df["Daily_Range"] = (
        (df["High"] - df["Low"]) / df["Price"]
    ) * 100

    # Hareketli ortalamalara yuzdesel uzaklik
    df["MA5_Distance"] = (
        (df["Price"] - df["MA5"]) / df["MA5"]
    ) * 100

    df["MA10_Distance"] = (
        (df["Price"] - df["MA10"]) / df["MA10"]
    ) * 100

    df["MA20_Distance"] = (
        (df["Price"] - df["MA20"]) / df["MA20"]
    ) * 100

    # MACD degerlerini fiyat seviyesine oranla
    df["MACD_Relative"] = (
        df["MACD"] / df["Price"]
    ) * 100

    df["MACD_Signal_Relative"] = (
        df["MACD_Signal"] / df["Price"]
    ) * 100

    df["MACD_Hist_Relative"] = (
        df["MACD_Hist"] / df["Price"]
    ) * 100

    # Son 10 gunluk getiri oynakligi
    df["Volatility_10"] = (
        df["Return_1"].rolling(10).std()
    )

    # Eksik veya sonsuz degerleri temizle
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=ozellikler + ["Target"])

    # Sadece gerekli sutunlari tut
    df = df[["Date"] + ozellikler + ["Target"]].copy()

    # Onceden olusturdugumuz tarihsel veri
    # ayrimini aynen koru
    for bolum in ["train", "val", "test"]:

        eski = pd.read_csv(
            f"data/splits/{endeks}_{bolum}.csv"
        )

        eski["Date"] = pd.to_datetime(eski["Date"])

        # Mevcut bolumun tarihlerine ait satirlari sec
        yeni = eski[["Date"]].merge(
            df,
            on="Date",
            how="inner",
            validate="one_to_one"
        )

        yeni = yeni.sort_values("Date").reset_index(drop=True)

        if yeni.empty:
            raise ValueError(
                f"{endeks} {bolum}: Veri bulunamadi!"
            )

        # Veriyi gecici olarak sakla
        if bolum == "train":
            train = yeni
        elif bolum == "val":
            val = yeni
        else:
            test = yeni

    # Standartlastiriciyi yalnizca train ile egit
    scaler = StandardScaler()
    scaler.fit(train[ozellikler])

    # Ayni olceklendirmeyi uc bolume uygula
    for veri in [train, val, test]:
        veri[ozellikler] = scaler.transform(
            veri[ozellikler]
        )

    # Yeni veri setlerini kaydet
    train.to_csv(
        f"data/features/{endeks}_train.csv",
        index=False
    )

    val.to_csv(
        f"data/features/{endeks}_val.csv",
        index=False
    )

    test.to_csv(
        f"data/features/{endeks}_test.csv",
        index=False
    )

    # Scaler dosyasini kaydet
    joblib.dump(
        scaler,
        f"models/feature_scalers/{endeks}_scaler.joblib"
    )

    print(f"\n{endeks} - Ozellik Muhendisligi")
    print(f"Yeni ozellik sayisi : {len(ozellikler)}")
    print(f"Egitim              : {len(train)}")
    print(f"Dogrulama           : {len(val)}")
    print(f"Test                : {len(test)}")
    print(
        "Eksik deger         :",
        train[ozellikler].isna().sum().sum()
        + val[ozellikler].isna().sum().sum()
        + test[ozellikler].isna().sum().sum()
    )

print("\nOzellik muhendisligi tamamlandi.")
print("Yeni veriler data/features/ klasorune kaydedildi.")
