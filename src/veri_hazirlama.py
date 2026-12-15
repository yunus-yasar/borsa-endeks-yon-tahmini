
import os
import pandas as pd

dosyalar = {
    "BIST100": "data/processed/BIST100.csv",
    "SP500": "data/processed/SP500.csv",
    "NASDAQ100": "data/processed/NASDAQ100.csv"
}

os.makedirs("data/splits", exist_ok=True)

for endeks, dosya in dosyalar.items():
    df = pd.read_csv(dosya, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Veri kontrolü
    assert df["Date"].is_unique, "Tekrarlanan tarihler var!"
    assert df.isnull().sum().sum() == 0, "Eksik veri var!"
    assert set(df["Target"].unique()).issubset({0, 1})

    # Kronolojik veri bölme: %70 / %15 / %15
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    # Sonraki günün Target bilgisi, bir sonraki
    # veri kümesinden gelmesin diye sınır satırını çıkar.
    train = df.iloc[:train_end - 1].copy()
    val = df.iloc[train_end:val_end - 1].copy()
    test = df.iloc[val_end:].copy()

    # Kaydet
    train.to_csv(f"data/splits/{endeks}_train.csv", index=False)
    val.to_csv(f"data/splits/{endeks}_val.csv", index=False)
    test.to_csv(f"data/splits/{endeks}_test.csv", index=False)

    print(f"\n{endeks}")
    print(f"Egitim:    {len(train)} kayit")
    print(f"Dogrulama: {len(val)} kayit")
    print(f"Test:      {len(test)} kayit")
    print("Egitim tarihleri:", train["Date"].min().date(),
          "-", train["Date"].max().date())
    print("Test tarihleri:", test["Date"].min().date(),
          "-", test["Date"].max().date())
