
import warnings
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "Hasil_Analisis_RoKus_DATA78_FINAL.xlsx"
DATA_SHEET = "Data_Harian"
MODEL_DIR = BASE / "model_operasional_7fitur_final_data78_FIX2"

TARGET = "Total_Unit_Terjual"
RANDOM_STATE = 42

# Harus sama dengan metadata dan fungsi prediksi app.py.
FEATURES = [
    "Hari_Ke",
    "Bulan",
    "Tanggal_Ke",
    "Jarak_Hari",
    "Lag_1",
    "Lag_2",
    "Rolling_Mean_7"
]

# Parameter operasional dipertahankan dari konfigurasi eksperimen 7 fitur.
BEST_PARAMETERS = {
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    },
    "XGBoost": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.03,
        "subsample": 0.8
    },
    "CatBoost": {
        "iterations": 100,
        "depth": 6,
        "learning_rate": 0.03
    }
}


def load_daily_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Data historis tidak ditemukan: {DATA_FILE}"
        )

    xls = pd.ExcelFile(DATA_FILE)

    if DATA_SHEET not in xls.sheet_names:
        raise ValueError(
            f"Sheet '{DATA_SHEET}' tidak ditemukan. "
            f"Sheet tersedia: {xls.sheet_names}"
        )

    daily = pd.read_excel(DATA_FILE, sheet_name=DATA_SHEET)
    if len(daily) != 78:
        raise ValueError(f"Sumber data dasar harus berisi tepat 78 tanggal, ditemukan {len(daily)}.")

    required = ["Tanggal", TARGET]
    missing = [c for c in required if c not in daily.columns]

    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    daily = daily[required].copy()
    daily["Tanggal"] = pd.to_datetime(
        daily["Tanggal"], errors="coerce"
    )
    daily[TARGET] = pd.to_numeric(
        daily[TARGET], errors="coerce"
    )

    if daily["Tanggal"].isna().any():
        raise ValueError("Terdapat tanggal kosong/tidak valid.")

    if daily[TARGET].isna().any():
        raise ValueError("Terdapat target kosong/tidak numerik.")

    if (daily[TARGET] < 0).any():
        raise ValueError("Jumlah penjualan negatif ditemukan.")

    if (daily[TARGET] % 1 != 0).any():
        raise ValueError("Jumlah unit harus berupa bilangan bulat.")

    if daily["Tanggal"].duplicated().any():
        raise ValueError(
            "Data_Harian harus satu baris per tanggal. "
            "Periksa tanggal duplikat sebelum pelatihan."
        )

    daily["Tanggal"] = daily["Tanggal"].dt.normalize()

    daily = daily.sort_values("Tanggal").reset_index(drop=True)
    if int(daily[TARGET].sum()) != 2176:
        raise ValueError("Total data dasar harus 2.176 unit. Pelatihan dibatalkan.")
    if daily["Tanggal"].max().date().isoformat() != "2026-10-25":
        raise ValueError("Tanggal akhir data dasar harus 2026-10-25. Pelatihan dibatalkan.")
    return daily


def create_features(daily):
    data = daily.copy()

    # Senin=1 sampai Minggu=7, sama dengan app.py.
    data["Hari_Ke"] = data["Tanggal"].dt.dayofweek + 1
    data["Bulan"] = data["Tanggal"].dt.month
    data["Tanggal_Ke"] = data["Tanggal"].dt.day

    # Selisih kalender terhadap tanggal tercatat sebelumnya.
    data["Jarak_Hari"] = data["Tanggal"].diff().dt.days

    # Lag dihitung berdasarkan urutan catatan transaksi.
    data["Lag_1"] = data[TARGET].shift(1)
    data["Lag_2"] = data[TARGET].shift(2)

    # Rata-rata tujuh catatan penjualan sebelumnya.
    data["Rolling_Mean_7"] = (
        data[TARGET].shift(1).rolling(window=7).mean()
    )


    data = data.dropna(
        subset=FEATURES + [TARGET]
    ).reset_index(drop=True)

    if data.empty:
        raise ValueError("Data tidak cukup untuk membentuk fitur.")

    return data


def build_models():
    return {
        "Random Forest": RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **BEST_PARAMETERS["Random Forest"]
        ),

        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
            **BEST_PARAMETERS["XGBoost"]
        ),

        "CatBoost": CatBoostRegressor(
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            **BEST_PARAMETERS["CatBoost"]
        )
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Membaca data historis Outlet 1...")
    daily = load_daily_data()

    print("Membentuk fitur operasional...")
    data = create_features(daily)

    X = data[FEATURES]
    y = data[TARGET].astype(float)

    print("Jumlah tanggal tercatat:", len(daily))
    print("Jumlah observasi pelatihan:", len(data))
    print("Tanggal awal:", daily["Tanggal"].min().date())
    print("Tanggal akhir:", daily["Tanggal"].max().date())
    print("Jumlah fitur:", len(FEATURES))
    print("Fitur:", FEATURES)

    models = build_models()

    for name, model in models.items():
        print(f"\nMelatih {name} menggunakan seluruh data...")

        model.fit(X, y)

        filename = name.replace(" ", "_") + "_Operasional.pkl"
        joblib.dump(model, MODEL_DIR / filename)

        print("Model tersimpan:", filename)

    metadata = {
        "fitur": FEATURES,
        "target": TARGET,
        "jumlah_data_historis": int(len(daily)),
        "jumlah_data_latih": int(len(data)),
        "tanggal_awal": str(daily["Tanggal"].min().date()),
        "tanggal_akhir": str(daily["Tanggal"].max().date()),
        "sumber_data": DATA_FILE.name,
        "sheet_sumber": DATA_SHEET,
        "parameter": BEST_PARAMETERS,
        "versi_fitur": "operasional_7_fitur_final_data78_fix2"
    }

    joblib.dump(metadata, MODEL_DIR / "Metadata.pkl")

    joblib.dump(
        BEST_PARAMETERS,
        MODEL_DIR / "Parameter_Terbaik_Operasional.pkl"
    )

    print("\nPipeline operasional selesai.")
    print("Lokasi model:", MODEL_DIR)


if __name__ == "__main__":
    main()
