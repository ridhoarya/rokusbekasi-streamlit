# -*- coding: utf-8 -*-
"""
EKSPERIMEN 5 - ROLLING-ORIGIN RECURSIVE (KONFIGURASI FINAL 7 FITUR)
RoKus Outlet 1

Tujuan:
- Mengevaluasi Random Forest, XGBoost, dan CatBoost dengan 7 fitur final.
- Menggunakan pembagian kronologis 57 data latih dan 14 data uji.
- Menggunakan 12 titik awal rolling-origin dan horizon 1, 2, serta 3 observasi.
- Model di-fit satu kali pada data latih; riwayat diperbarui dengan aktual antar-origin.
- Dalam satu origin, prediksi dilakukan secara recursive (prediksi sebelumnya menjadi riwayat).
- Membandingkan hasil dengan baseline Last Value.

Input:
  Hasil_Eksperimen_5_Rolling_Origin_RoKus_Outlet1_7FITUR.xlsx

Output:
  Hasil_Eksperimen_5_Rolling_Origin_RoKus_Outlet1_7FITUR_FINAL.xlsx

Catatan:
- Kolom Perubahan_Lag_1 yang mungkin masih ada di workbook sumber sengaja
  tidak digunakan dan tidak disalin ke data latih/uji keluaran.
- Horizon adalah jumlah observasi berikutnya, bukan jumlah hari kalender.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "Hasil_Eksperimen_5_Rolling_Origin_RoKus_Outlet1_7FITUR.xlsx"
OUTPUT_FILE = BASE_DIR / "Hasil_Eksperimen_5_Rolling_Origin_RoKus_Outlet1_7FITUR_FINAL.xlsx"
TARGET = "Total_Unit_Terjual"
FEATURES = ["Hari_Ke", "Bulan", "Tanggal_Ke", "Jarak_Hari", "Lag_1", "Lag_2", "Rolling_Mean_7"]
MAX_HORIZON = 3


def build_model(name, params):
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=int(float(params["n_estimators"])),
            max_depth=None if pd.isna(params["max_depth"]) else int(float(params["max_depth"])),
            min_samples_split=int(float(params["min_samples_split"])),
            min_samples_leaf=int(float(params["min_samples_leaf"])),
            random_state=42, n_jobs=-1)
    if name == "XGBoost":
        return XGBRegressor(
            n_estimators=int(float(params["n_estimators"])),
            max_depth=int(float(params["max_depth"])),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            objective="reg:squarederror", random_state=42,
            n_jobs=-1, verbosity=0)
    if name == "CatBoost":
        return CatBoostRegressor(
            iterations=int(float(params["iterations"])),
            depth=int(float(params["depth"])),
            learning_rate=float(params["learning_rate"]),
            loss_function="RMSE", random_seed=42,
            verbose=False, allow_writing_files=False)
    raise ValueError(f"Algoritma tidak dikenal: {name}")


def make_features(target_date, previous_date, history_values):
    target_date = pd.Timestamp(target_date)
    previous_date = pd.Timestamp(previous_date)
    return {
        "Hari_Ke": int(target_date.dayofweek + 1),
        "Bulan": int(target_date.month),
        "Tanggal_Ke": int(target_date.day),
        "Jarak_Hari": int((target_date - previous_date).days),
        "Lag_1": float(history_values[-1]),
        "Lag_2": float(history_values[-2]) if len(history_values) >= 2 else float(history_values[-1]),
        "Rolling_Mean_7": float(np.mean(history_values[-7:])),
    }


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    denom = np.sum(np.abs(actual))
    wape = np.sum(np.abs(actual - predicted)) / denom * 100 if denom else np.nan
    return mae, rmse, wape


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input tidak ditemukan: {INPUT_FILE}")

    train_raw = pd.read_excel(INPUT_FILE, sheet_name="Data_Latih")
    test_raw = pd.read_excel(INPUT_FILE, sheet_name="Data_Uji")
    param_df = pd.read_excel(INPUT_FILE, sheet_name="Parameter_Terbaik")
    validation_df = pd.read_excel(INPUT_FILE, sheet_name="Validasi_Tuning")

    required = ["Tanggal", TARGET] + FEATURES
    for label, frame in [("Data_Latih", train_raw), ("Data_Uji", test_raw)]:
        missing = [c for c in required if c not in frame.columns]
        if missing:
            raise ValueError(f"Kolom wajib hilang pada {label}: {missing}")

    # Ambil hanya tanggal, target, dan tujuh fitur final.
    train = train_raw[required].copy()
    test = test_raw[required].copy()
    for frame in (train, test):
        frame["Tanggal"] = pd.to_datetime(frame["Tanggal"])
        frame.sort_values("Tanggal", inplace=True)
        frame.reset_index(drop=True, inplace=True)
        for col in [TARGET] + FEATURES:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
        if frame[required].isna().any().any():
            raise ValueError("Data latih/uji mengandung nilai kosong pada kolom yang digunakan.")

    if len(train) != 57 or len(test) != 14:
        raise ValueError(f"Pembagian data tidak sesuai acuan: train={len(train)}, test={len(test)}; diharapkan 57 dan 14.")
    if train["Tanggal"].max() >= test["Tanggal"].min():
        raise ValueError("Urutan kronologis train/test tidak valid.")

    params_by_model = {}
    for model_name, group in param_df.groupby("Algoritma"):
        params_by_model[model_name] = dict(zip(group["Parameter"], group["Nilai"]))
    model_names = ["Random Forest", "XGBoost", "CatBoost"]
    validation_lookup = dict(zip(validation_df["Algoritma"], validation_df["MAE_Validasi_Tuning"]))

    X_train = train[FEATURES].astype(float)
    y_train = train[TARGET].astype(float)
    models = {}
    for name in model_names:
        if name not in params_by_model:
            raise ValueError(f"Parameter terbaik untuk {name} tidak ditemukan.")
        model = build_model(name, params_by_model[name])
        model.fit(X_train, y_train)
        models[name] = model

    # 12 origin: origin pertama di akhir train; selanjutnya bergeser pada aktual test.
    origins = [{
        "origin_date": train.iloc[-1]["Tanggal"],
        "history_values": train[TARGET].astype(float).tolist(),
        "history_dates": train["Tanggal"].tolist(),
        "next_test_index": 0,
    }]
    for idx in range(0, len(test) - MAX_HORIZON):
        origins.append({
            "origin_date": test.loc[idx, "Tanggal"],
            "history_values": train[TARGET].astype(float).tolist() + test.loc[:idx, TARGET].astype(float).tolist(),
            "history_dates": train["Tanggal"].tolist() + test.loc[:idx, "Tanggal"].tolist(),
            "next_test_index": idx + 1,
        })
    expected_origins = len(test) - MAX_HORIZON + 1
    if len(origins) != expected_origins:
        raise AssertionError(f"Jumlah origin {len(origins)} tidak sama dengan {expected_origins}.")

    detail_rows = []
    for name, model in models.items():
        for origin in origins:
            history_values = list(origin["history_values"])
            history_dates = list(origin["history_dates"])
            start_idx = int(origin["next_test_index"])
            for step in range(1, MAX_HORIZON + 1):
                target_idx = start_idx + step - 1
                target_row = test.iloc[target_idx]
                target_date = pd.Timestamp(target_row["Tanggal"])
                feature_row = make_features(target_date, history_dates[-1], history_values)
                prediction = float(model.predict(pd.DataFrame([feature_row], columns=FEATURES))[0])
                detail_rows.append({
                    "Algoritma": name,
                    "Titik_Awal_Tanggal": pd.Timestamp(origin["origin_date"]),
                    "Tanggal_Target": target_date,
                    "Horizon": step,
                    "Aktual": float(target_row[TARGET]),
                    "Prediksi": prediction,
                    "Jarak_Hari": feature_row["Jarak_Hari"],
                    "Lag_1_Digunakan": feature_row["Lag_1"],
                    "Lag_2_Digunakan": feature_row["Lag_2"],
                    "Rolling_Mean_7_Digunakan": feature_row["Rolling_Mean_7"],
                })
                # Prediksi menjadi riwayat pada langkah berikutnya dalam origin yang sama.
                history_values.append(prediction)
                history_dates.append(target_date)

    detail = pd.DataFrame(detail_rows)
    baseline_rows = []
    for origin in origins:
        last_value = float(origin["history_values"][-1])
        start_idx = int(origin["next_test_index"])
        for step in range(1, MAX_HORIZON + 1):
            target_row = test.iloc[start_idx + step - 1]
            baseline_rows.append({
                "Algoritma": "Baseline Last Value",
                "Titik_Awal_Tanggal": pd.Timestamp(origin["origin_date"]),
                "Tanggal_Target": pd.Timestamp(target_row["Tanggal"]),
                "Horizon": step,
                "Aktual": float(target_row[TARGET]),
                "Prediksi": last_value,
                "Jarak_Hari": int((pd.Timestamp(target_row["Tanggal"]) - pd.Timestamp(origin["origin_date"])).days),
                "Lag_1_Digunakan": last_value,
                "Lag_2_Digunakan": np.nan,
                "Rolling_Mean_7_Digunakan": np.nan,
            })
    baseline = pd.DataFrame(baseline_rows)
    all_detail = pd.concat([detail, baseline], ignore_index=True)

    summary_rows = []
    for (name, horizon), group in all_detail.groupby(["Algoritma", "Horizon"]):
        mae, rmse, wape = metrics(group["Aktual"], group["Prediksi"])
        summary_rows.append({
            "Algoritma": name,
            "Horizon_Observasi": int(horizon),
            "Jumlah_Prediksi": int(len(group)),
            "MAE": mae,
            "RMSE": rmse,
            "WAPE (%)": wape,
        })
    summary = pd.DataFrame(summary_rows).sort_values(["Algoritma", "Horizon_Observasi"]).reset_index(drop=True)

    audit = pd.DataFrame([{
        "Urutan_Origin": i + 1,
        "Titik_Awal_Tanggal": pd.Timestamp(o["origin_date"]),
        "Indeks_Target_Pertama_di_Data_Uji": o["next_test_index"],
        "Tanggal_Target_H1": pd.Timestamp(test.iloc[o["next_test_index"]]["Tanggal"]),
        "Tanggal_Target_H2": pd.Timestamp(test.iloc[o["next_test_index"] + 1]["Tanggal"]),
        "Tanggal_Target_H3": pd.Timestamp(test.iloc[o["next_test_index"] + 2]["Tanggal"]),
        "Sumber_Riwayat": "Data latih" if i == 0 else "Data latih + aktual data uji sampai titik awal",
    } for i, o in enumerate(origins)])

    config = pd.DataFrame({
        "Keterangan": ["Metode evaluasi", "Jumlah data latih", "Jumlah data uji", "Jumlah titik awal", "Horizon", "Jumlah fitur", "Daftar fitur", "Strategi pembaruan model", "Strategi riwayat dalam horizon", "Catatan interpretasi waktu"],
        "Nilai": ["Rolling-origin recursive", len(train), len(test), len(origins), "1, 2, dan 3 observasi berikutnya", len(FEATURES), ", ".join(FEATURES), "Model di-fit satu kali pada data latih", "Prediksi sebelumnya dimasukkan ke riwayat", "Observasi tidak selalu berjarak satu hari kalender"],
    })

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Ringkasan_Horizon", index=False)
        all_detail.to_excel(writer, sheet_name="Detail_Rolling_Origin", index=False)
        param_df.to_excel(writer, sheet_name="Parameter_Terbaik", index=False)
        validation_df.to_excel(writer, sheet_name="Validasi_Tuning", index=False)
        train.to_excel(writer, sheet_name="Data_Latih", index=False)
        test.to_excel(writer, sheet_name="Data_Uji", index=False)
        audit.to_excel(writer, sheet_name="Audit_Titik_Awal", index=False)
        config.to_excel(writer, sheet_name="Konfigurasi", index=False)

    print("=== EKSPERIMEN 5: ROLLING-ORIGIN RECURSIVE - 7 FITUR ===")
    print(f"Fitur ({len(FEATURES)}): {', '.join(FEATURES)}")
    print(f"Data latih/uji: {len(train)}/{len(test)}")
    print(f"Jumlah titik awal: {len(origins)}; prediksi per model: {len(origins) * MAX_HORIZON}")
    print(summary.to_string(index=False))
    print(f"\nWorkbook hasil disimpan: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
