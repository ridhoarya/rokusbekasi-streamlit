import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from pathlib import Path
from io import BytesIO


st.set_page_config(
    page_title="Dashboard Prediksi Penjualan RoKus",
    page_icon="🍞",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1450px;
    }

    h1 {
        font-size: 2.25rem !important;
        line-height: 1.2 !important;
        color: #252b3b;
    }

    h2, h3 {
        color: #252b3b;
    }

    section[data-testid="stSidebar"] {
        min-width: 270px;
        max-width: 300px;
    }

    div[data-testid="stMetric"] {
        background-color: #f7f9fc;
        border: 1px solid #e8edf4;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.9rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE / "Hasil_Analisis_RoKus_DATA78_FINAL.xlsx"
EXPERIMENT_FILE = BASE / "Hasil_Eksperimen_5_Rolling_Origin_RoKus_Outlet1_7FITUR.xlsx"
MODEL_DIR = BASE / "model_operasional_7fitur_final_data78_FIX2"

MODEL_FILES = {
    "Random Forest": MODEL_DIR / "Random_Forest_Operasional.pkl",
    "XGBoost": MODEL_DIR / "XGBoost_Operasional.pkl",
    "CatBoost": MODEL_DIR / "CatBoost_Operasional.pkl",
}
METADATA_FILE = MODEL_DIR / "Metadata.pkl"

MODEL_ORDER = ["Random Forest", "XGBoost", "CatBoost"]
TARGET = "Total_Unit_Terjual"


@st.cache_data
def load_history():
    df = pd.read_excel(DATA_FILE, sheet_name="Data_Harian")
    if len(df) != 78 or int(pd.to_numeric(df["Total_Unit_Terjual"], errors="coerce").sum()) != 2176:
        raise ValueError("Sumber data dasar harus berisi 78 tanggal dan 2.176 unit. Periksa workbook sebelum digunakan.")
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["Tanggal", TARGET]).sort_values("Tanggal").reset_index(drop=True)
    return df


@st.cache_data
def load_experiment():
    summary = pd.read_excel(EXPERIMENT_FILE, sheet_name="Ringkasan_Horizon")
    detail = pd.read_excel(EXPERIMENT_FILE, sheet_name="Detail_Rolling_Origin")
    audit = pd.read_excel(EXPERIMENT_FILE, sheet_name="Audit_Titik_Awal")
    for col in ["Titik_Awal_Tanggal", "Tanggal_Target"]:
        if col in detail.columns:
            detail[col] = pd.to_datetime(detail[col], errors="coerce")
    if "Titik_Awal_Tanggal" in audit.columns:
        audit["Titik_Awal_Tanggal"] = pd.to_datetime(audit["Titik_Awal_Tanggal"], errors="coerce")
    return summary, detail, audit


@st.cache_resource
def load_models():
    missing = [str(p.name) for p in list(MODEL_FILES.values()) + [METADATA_FILE] if not p.exists()]
    if missing:
        raise FileNotFoundError("File model/metadata belum ditemukan: " + ", ".join(missing))
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
    metadata = joblib.load(METADATA_FILE)
    return models, metadata



def make_next_features(target_date, previous_date, history_values, feature_names):
    """Membentuk fitur prediksi sesuai urutan metadata model."""

    target_date = pd.Timestamp(target_date)
    previous_date = pd.Timestamp(previous_date)

    history_values = np.asarray(history_values, dtype=float)

    if len(history_values) < 7:
        raise ValueError(
            "Prediksi membutuhkan minimal 7 observasi historis."
        )

    if not np.isfinite(history_values).all():
        raise ValueError("Riwayat penjualan mengandung nilai tidak valid.")

    lag_1 = float(history_values[-1])
    lag_2 = float(history_values[-2])

    row = {
        "Hari_Ke": int(target_date.dayofweek + 1),
        "Bulan": int(target_date.month),
        "Tanggal_Ke": int(target_date.day),
        "Jarak_Hari": int((target_date - previous_date).days),
        "Lag_1": lag_1,
        "Lag_2": lag_2,
        "Rolling_Mean_7": float(np.mean(history_values[-7:])),
    }

    missing = [f for f in feature_names if f not in row]

    if missing:
        raise ValueError(
            f"Fitur metadata tidak dikenali: {missing}"
        )

    return pd.DataFrame(
        [[row[f] for f in feature_names]],
        columns=feature_names
    )


def forecast_calendar_days(history, models, metadata, horizon=3):
    """
    Prediksi 1–3 hari kalender secara recursive.
    Setiap model menggunakan riwayat prediksinya sendiri.
    """

    target = metadata["target"]
    features = metadata["fitur"]
    expected_features = [
        "Hari_Ke", "Bulan", "Tanggal_Ke", "Jarak_Hari",
        "Lag_1", "Lag_2", "Rolling_Mean_7"
    ]
    if features != expected_features:
        raise ValueError(
            "Metadata model tidak sesuai konfigurasi final 7 fitur. "
            f"Fitur metadata: {features}"
        )

    if target != TARGET:
        raise ValueError(
            f"Target metadata tidak sesuai: {target}"
        )

    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Horizon harus berupa bilangan bulat positif.")

    if len(history) < 7:
        raise ValueError(
            "Minimal diperlukan tujuh catatan penjualan."
        )

    required_columns = ["Tanggal", target]
    missing_columns = [
        col for col in required_columns
        if col not in history.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom riwayat tidak ditemukan: {missing_columns}"
        )

    if not set(MODEL_ORDER).issubset(models.keys()):
        raise ValueError(
            "Model Random Forest, XGBoost, dan CatBoost harus tersedia."
        )

    history = history.copy()
    history["Tanggal"] = pd.to_datetime(
        history["Tanggal"], errors="coerce"
    )
    history[target] = pd.to_numeric(
        history[target], errors="coerce"
    )

    history = (
        history.dropna(subset=["Tanggal", target])
        .sort_values("Tanggal")
        .reset_index(drop=True)
    )

    if len(history) < 7:
        raise ValueError(
            "Data valid kurang dari tujuh observasi."
        )

    if (history[target] < 0).any():
        raise ValueError(
            "Riwayat penjualan tidak boleh bernilai negatif."
        )

    last_date = pd.Timestamp(history["Tanggal"].iloc[-1])
    initial_values = history[target].astype(float).tolist()

    outputs = {}

    for name in MODEL_ORDER:
        values = initial_values.copy()
        prev_date = last_date
        model_rows = []

        for step in range(1, horizon + 1):
            target_date = last_date + pd.Timedelta(days=step)

            X_next = make_next_features(
                target_date,
                prev_date,
                values,
                features
            )

            pred_raw = float(models[name].predict(X_next)[0])

            if not np.isfinite(pred_raw):
                raise ValueError(
                    f"Prediksi {name} menghasilkan nilai tidak valid."
                )

            # Penjualan tidak mungkin negatif. Nilai operasional yang sudah
            # dibatasi digunakan untuk tampilan DAN sebagai input rekursif.
            pred_operasional = max(0.0, pred_raw)

            model_rows.append({
                "Tanggal": target_date,
                "Horizon_Hari_Kalender": step,
                "Algoritma": name,
                "Prediksi_Unit": pred_operasional,
                "Prediksi_Mentah": pred_raw,
                "Estimasi_Unit_Pembulatan": int(round(pred_operasional)),
            })

            # Penting: jangan masukkan prediksi mentah negatif ke riwayat.
            values.append(pred_operasional)
            prev_date = target_date

        outputs[name] = model_rows

    result = pd.concat(
        [
            pd.DataFrame(outputs[name])
            for name in MODEL_ORDER
        ],
        ignore_index=True
    )

    return result




def aggregate_daily_upload(file, sheet_name, date_col, qty_col):
    """Memvalidasi file yang sudah berbentuk data harian."""

    file.seek(0)
    df = pd.read_excel(file, sheet_name=sheet_name)

    if date_col not in df.columns or qty_col not in df.columns:
        raise ValueError(
            "Kolom Tanggal atau Total Unit Terjual tidak ditemukan."
        )

    df = df[[date_col, qty_col]].copy()
    df.columns = ["Tanggal", TARGET]

    if df.empty:
        raise ValueError("File tidak memiliki data penjualan.")

    df["Tanggal"] = pd.to_datetime(
        df["Tanggal"],
        errors="coerce",
        dayfirst=True
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    invalid_date = int(df["Tanggal"].isna().sum())
    invalid_qty = int(df[TARGET].isna().sum())
    negative_qty = int((df[TARGET] < 0).sum())

    non_integer_qty = int(
        (
            df[TARGET].notna()
            & (df[TARGET] % 1 != 0)
        ).sum()
    )

    if (
        invalid_date
        or invalid_qty
        or negative_qty
        or non_integer_qty
    ):
        raise ValueError(
            f"Data tidak valid: tanggal tidak terbaca={invalid_date}, "
            f"jumlah tidak numerik={invalid_qty}, "
            f"jumlah negatif={negative_qty}, "
            f"jumlah bukan bilangan bulat={non_integer_qty}."
        )

    df["Tanggal"] = df["Tanggal"].dt.normalize()

    daily = (
        df.groupby("Tanggal", as_index=False)[TARGET]
        .sum()
        .sort_values("Tanggal")
        .reset_index(drop=True)
    )

    return daily




def aggregate_upload(file, sheet_name, date_col, qty_col):
    """Memvalidasi transaksi mentah dan merekap unit per tanggal."""

    file.seek(0)

    if file.name.lower().endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(
            file,
            sheet_name=sheet_name
        )

    if date_col not in df.columns or qty_col not in df.columns:
        raise ValueError(
            "Kolom tanggal atau jumlah produk tidak ditemukan."
        )

    raw = df[[date_col, qty_col]].copy()
    raw.columns = ["Tanggal", "Jumlah_Produk"]

    if raw.empty:
        raise ValueError("File tidak memiliki data transaksi.")

    raw["Tanggal"] = pd.to_datetime(
        raw["Tanggal"],
        errors="coerce",
        dayfirst=True
    )

    raw["Jumlah_Produk"] = pd.to_numeric(
        raw["Jumlah_Produk"],
        errors="coerce"
    )

    invalid_date = int(raw["Tanggal"].isna().sum())
    invalid_qty = int(raw["Jumlah_Produk"].isna().sum())
    negative_qty = int(
        (raw["Jumlah_Produk"] < 0).sum()
    )
    non_integer_qty = int(
        (
            raw["Jumlah_Produk"].notna()
            & (raw["Jumlah_Produk"] % 1 != 0)
        ).sum()
    )

    if (
        invalid_date
        or invalid_qty
        or negative_qty
        or non_integer_qty
    ):
        raise ValueError(
            f"Data tidak valid: tanggal tidak terbaca={invalid_date}, "
            f"jumlah tidak numerik={invalid_qty}, "
            f"jumlah negatif={negative_qty}, "
            f"jumlah bukan bilangan bulat={non_integer_qty}."
        )

    raw["Tanggal"] = raw["Tanggal"].dt.normalize()

    zero_qty = int(
        (raw["Jumlah_Produk"] == 0).sum()
    )

    # Transaksi nol tidak menambah total unit terjual.
    raw_valid = raw.loc[
        raw["Jumlah_Produk"] > 0
    ].copy()

    if raw_valid.empty:
        raise ValueError(
            "Tidak ditemukan transaksi dengan jumlah unit lebih dari nol."
        )

    daily = (
        raw_valid.groupby("Tanggal", as_index=False)
        ["Jumlah_Produk"]
        .sum()
        .rename(
            columns={"Jumlah_Produk": TARGET}
        )
        .sort_values("Tanggal")
        .reset_index(drop=True)
    )

    return raw_valid, daily, zero_qty




# ---------- Load and validate ----------
st.title("🍞 Dashboard Prediksi Penjualan RoKus")
st.caption("Dashboard penelitian dan prediksi operasional UMKM RoKus — Outlet 1.")

if not DATA_FILE.exists():
    st.error(f"File data tidak ditemukan: {DATA_FILE.name}")
    st.stop()
if not EXPERIMENT_FILE.exists():
    st.error(f"File hasil eksperimen tidak ditemukan: {EXPERIMENT_FILE.name}")
    st.stop()

try:
    history = load_history()
    evaluation, rolling_detail, origin_audit = load_experiment()
except Exception as exc:
    st.error(f"Gagal membaca file penelitian: {exc}")
    st.stop()
tanggal_awal = history["Tanggal"].min()
tanggal_akhir = history["Tanggal"].max()

required_eval = {"Algoritma", "Horizon_Observasi", "Jumlah_Prediksi", "MAE", "RMSE", "WAPE (%)"}
if not required_eval.issubset(evaluation.columns):
    st.error("Kolom Ringkasan_Horizon tidak sesuai. Pastikan menggunakan file konfigurasi eksperimen 7 fitur.")
    st.stop()


def compare_uploaded_history(upload_daily, history):
    """Membandingkan data upload dengan historis tanpa mengubah sumber."""
    uploaded = upload_daily[["Tanggal", TARGET]].copy()
    existing = history[["Tanggal", TARGET]].copy()

    uploaded["Tanggal"] = pd.to_datetime(uploaded["Tanggal"]).dt.normalize()
    existing["Tanggal"] = pd.to_datetime(existing["Tanggal"]).dt.normalize()

    merged_check = uploaded.merge(
        existing,
        on="Tanggal",
        how="left",
        suffixes=("_upload", "_historis"),
        indicator=True
    )

    new_rows = merged_check[merged_check["_merge"] == "left_only"].copy()
    matched = merged_check[merged_check["_merge"] == "both"].copy()
    conflicts = matched[
        matched[f"{TARGET}_upload"] != matched[f"{TARGET}_historis"]
    ].copy()
    unchanged = matched[
        matched[f"{TARGET}_upload"] == matched[f"{TARGET}_historis"]
    ].copy()

    return new_rows, conflicts, unchanged


def build_updated_workbook(new_rows, history):
    """Membuat salinan workbook; file sumber tidak pernah ditimpa."""
    from openpyxl import load_workbook

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"File historis utama tidak ditemukan: {DATA_FILE.name}. "
            "Pembaruan dibatalkan demi keamanan."
        )

    combined = pd.concat(
        [history[["Tanggal", TARGET]],
         new_rows[["Tanggal", f"{TARGET}_upload"]].rename(
             columns={f"{TARGET}_upload": TARGET}
         )],
        ignore_index=True
    )
    combined["Tanggal"] = pd.to_datetime(combined["Tanggal"]).dt.normalize()
    combined = combined.sort_values("Tanggal").drop_duplicates(
        subset=["Tanggal"], keep="last"
    ).reset_index(drop=True)

    workbook = load_workbook(DATA_FILE)
    if "Data_Harian" not in workbook.sheetnames:
        raise ValueError("Sheet Data_Harian tidak ditemukan pada workbook historis.")

    ws = workbook["Data_Harian"]
    if ws.max_row > 0:
        ws.delete_rows(1, ws.max_row)
    ws.append(["Tanggal", TARGET])
    for row in combined.itertuples(index=False):
        ws.append([pd.Timestamp(row[0]).to_pydatetime(), int(row[1])])

    output = BytesIO()
    workbook.save(output)
    output.seek(0)
    return output.getvalue(), combined

st.sidebar.header("Navigasi")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Dashboard Utama", "Upload Data Penjualan", "Prediksi Model", "Evaluasi Model"]
)


if page == "Dashboard Utama":
    st.subheader("Ringkasan Data Historis")

    c1, c2, c3, c4 = st.columns([1, 1.1, 1.3, 1.8])

    c1.metric("Tanggal tercatat", f"{len(history):,}")
    c2.metric("Total unit terjual", f"{int(history[TARGET].sum()):,}")
    c3.metric("Rata-rata / tanggal", f"{history[TARGET].mean():.2f} unit")
    c4.metric("Tanggal terakhir", f"{tanggal_akhir:%d-%m-%Y}")

    st.caption(
        f"Rentang data historis: {tanggal_awal:%d-%m-%Y} "
        f"sampai {tanggal_akhir:%d-%m-%Y}"
    )

    st.subheader("Tren Total Unit Terjual per Tanggal Tercatat")

# Membuat sumbu tanggal harian tanpa menganggap tanggal kosong sebagai nol.
    chart_history = (
    history.set_index("Tanggal")[TARGET]
    .reindex(pd.date_range(tanggal_awal, tanggal_akhir, freq="D"))
    .rename_axis("Tanggal")
    .reset_index()
    )

    fig = px.line(
    chart_history,
    x="Tanggal",
    y=TARGET,
    markers=True,
    labels={
        "Tanggal": "Tanggal",
        TARGET: "Total Unit Terjual"
    },
    hover_data={
        "Tanggal": "|%d-%m-%Y",
        TARGET: True
    }
    )

    fig.update_traces(
    line=dict(width=2),
    marker=dict(size=6),
    connectgaps=False
    )

    fig.update_layout(
    xaxis_title="Tanggal",
    yaxis_title="Total Unit Terjual",
    xaxis=dict(
        tickformat="%d-%m-%Y",
        tickangle=-30
    ),
    hovermode="x unified",
    margin=dict(l=20, r=20, t=30, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)  

    st.info(
    f"Data historis terdiri dari {len(history)} tanggal yang memiliki "
    f"catatan transaksi dengan total {int(history[TARGET].sum()):,} unit "
    f"terjual. Tanggal tanpa catatan tidak otomatis dianggap sebagai "
    f"penjualan nol. Dataset pemodelan terdiri dari 71 observasi setelah "
    f"pembentukan fitur berdasarkan tujuh observasi sebelumnya."
    )

    with st.expander("Lihat data historis"):
        history_display = history.copy()
        history_display["Tanggal"] = (
            history_display["Tanggal"].dt.strftime("%d-%m-%Y")
        )
        st.dataframe(
            history_display,
            use_container_width=True,
            hide_index=True
        )




elif page == "Upload Data Penjualan":
    st.subheader("Validasi dan Rekap Data Penjualan")

    st.write(
        "Unggah file Excel atau CSV. Sistem mendukung data transaksi mentah "
        "maupun data harian yang sudah direkap."
    )

    file = st.file_uploader(
        "Pilih file penjualan",
        type=["csv", "xlsx", "xls"]
    )

    if file is not None:
        try:
            is_excel = file.name.lower().endswith((".xlsx", ".xls"))

            if is_excel:
                file.seek(0)
                excel = pd.ExcelFile(file)
                sheet_names = excel.sheet_names

                st.caption(f"File: {file.name}")

                selected_sheet = st.selectbox(
                    "Pilih sheet data",
                    sheet_names,
                    index=(
                        sheet_names.index("Dataset_Harian_Final")
                        if "Dataset_Harian_Final" in sheet_names
                        else 0
                    )
                )

                file.seek(0)
                preview = pd.read_excel(
                    file,
                    sheet_name=selected_sheet,
                    nrows=5
                )
            else:
                selected_sheet = None
                file.seek(0)
                preview = pd.read_csv(file, nrows=5)

            st.write("Pratinjau data:")
            st.dataframe(preview, use_container_width=True)

            headers = preview.columns.tolist()

            # Deteksi otomatis format data harian
            daily_format = (
                "Tanggal" in headers
                and TARGET in headers
            )

            if daily_format:
                st.success(
                    "Format data harian terdeteksi. "
                    "Kolom tanggal dan total unit terjual dikenali otomatis."
                )

                st.write("Kolom tanggal: `Tanggal`")
                st.write("Kolom jumlah: `Total_Unit_Terjual`")

                if st.button(
                    "Validasi dan rekap data",
                    type="primary"
                ):
                    if is_excel:
                        daily = aggregate_daily_upload(
                            file,
                            selected_sheet,
                            "Tanggal",
                            TARGET
                        )
                    else:
                        file.seek(0)
                        raw = pd.read_csv(file)
                        raw["Tanggal"] = pd.to_datetime(
                            raw["Tanggal"],
                            errors="coerce",
                            dayfirst=True
                        )
                        raw[TARGET] = pd.to_numeric(
                            raw[TARGET],
                            errors="coerce"
                        )

                        if raw[["Tanggal", TARGET]].isna().any().any():
                            raise ValueError(
                                "Terdapat tanggal atau jumlah unit yang tidak valid."
                            )

                        if (raw[TARGET] < 0).any():
                            raise ValueError(
                                "Jumlah unit tidak boleh negatif."
                            )

                        if (raw[TARGET] % 1 != 0).any():
                            raise ValueError(
                                "Jumlah unit harus berupa bilangan bulat."
                            )

                        raw["Tanggal"] = raw["Tanggal"].dt.normalize()
                        daily = (
                            raw.groupby("Tanggal", as_index=False)[TARGET]
                            .sum()
                            .sort_values("Tanggal")
                            .reset_index(drop=True)
                        )

                    st.session_state["validated_upload_daily"] = daily
                    st.session_state["validated_upload_name"] = file.name

                    st.success("Validasi data harian berhasil.")

                    a, b, c = st.columns(3)
                    a.metric("Tanggal tercatat", f"{len(daily):,}")
                    b.metric("Total unit terjual", f"{int(daily[TARGET].sum()):,}")
                    c.metric("Rata-rata per tanggal", f"{daily[TARGET].mean():.2f}")

                    st.dataframe(
                        daily,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Unduh rekap harian CSV",
                        daily.to_csv(index=False).encode("utf-8-sig"),
                        "Rekap_Harian_RoKus.csv",
                        "text/csv"
                    )

                    st.info(
                        "Data berhasil divalidasi dan direkap. "
                        "Data historis utama dan model penelitian "
                        "belum diubah oleh proses upload ini."
                    )

            else:
                st.warning(
                    "Format data harian belum terdeteksi. "
                    "Silakan pilih kolom tanggal dan jumlah produk "
                    "untuk data transaksi mentah."
                )

                if len(headers) < 2:
                    st.error("File harus memiliki minimal dua kolom.")
                else:
                    default_date = (
                        headers.index("Tanggal")
                        if "Tanggal" in headers else 0
                    )

                    qty_candidates = [
                        col for col in headers
                        if str(col).strip().lower() in [
                            "jumlah produk",
                            "jumlah_produk",
                            "qty",
                            "quantity",
                            "total_unit_per_transaksi",
                            "total unit per transaksi",
                            "total_unit_terjual",
                            "total unit terjual"
                        ]
                    ]

                    default_qty = (
                        headers.index(qty_candidates[0])
                        if qty_candidates else 1
                    )

                    date_col = st.selectbox(
                        "Kolom tanggal",
                        headers,
                        index=default_date
                    )

                    qty_col = st.selectbox(
                        "Kolom jumlah produk",
                        headers,
                        index=default_qty
                    )

                    if st.button(
                        "Validasi dan rekap transaksi",
                        type="primary"
                    ):
                        raw, daily, zero_qty = aggregate_upload(
                            file,
                            selected_sheet,
                            date_col,
                            qty_col
                        )

                        st.session_state["validated_upload_daily"] = daily
                        st.session_state["validated_upload_name"] = file.name

                        st.success("Validasi dan rekap transaksi berhasil.")

                        a, b, c = st.columns(3)
                        a.metric("Baris rincian valid", f"{len(raw):,}")
                        b.metric("Tanggal transaksi", f"{len(daily):,}")
                        c.metric("Total unit", f"{int(daily[TARGET].sum()):,}")

                        if zero_qty:
                            st.warning(
                                f"{zero_qty} baris dengan jumlah nol "
                                "tidak dihitung sebagai unit terjual."
                            )

                        st.dataframe(
                            daily,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.download_button(
                            "Unduh rekap harian CSV",
                            daily.to_csv(index=False).encode("utf-8-sig"),
                            "Rekap_Harian_RoKus.csv",
                            "text/csv"
                        )

                        st.info(
                            "Upload hanya melakukan validasi dan rekap. "
                            "Model dan hasil evaluasi penelitian tidak "
                            "otomatis berubah."
                        )

        except Exception as exc:
            st.error(f"Validasi gagal: {exc}")

    if "validated_upload_daily" in st.session_state:
        st.caption(
            "Rekap terakhir berhasil divalidasi: "
            + st.session_state.get(
                "validated_upload_name",
                "file upload"
            )
        )

        st.divider()
        st.subheader("Pemeriksaan pembaruan data historis")
        st.write(
            "Bandingkan hasil upload dengan Data_Harian saat ini. "
            "Tanggal yang sudah ada dan nilainya sama tidak akan ditambahkan ulang."
        )

        try:
            upload_daily = st.session_state["validated_upload_daily"]
            new_rows, conflicts, unchanged = compare_uploaded_history(
                upload_daily, history
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Tanggal baru", f"{len(new_rows):,}")
            m2.metric("Tanggal sama dan cocok", f"{len(unchanged):,}")
            m3.metric("Tanggal berbeda nilai", f"{len(conflicts):,}")

            if not new_rows.empty:
                st.write("Tanggal yang akan ditambahkan:")
                st.dataframe(
                    new_rows[["Tanggal", f"{TARGET}_upload"]].rename(
                        columns={f"{TARGET}_upload": TARGET}
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            if not conflicts.empty:
                st.error(
                    "Ditemukan tanggal yang sudah ada tetapi jumlah unitnya berbeda. "
                    "Pembaruan otomatis dinonaktifkan sampai perbedaan diperiksa."
                )
                st.dataframe(
                    conflicts[[
                        "Tanggal", f"{TARGET}_historis", f"{TARGET}_upload"
                    ]].rename(columns={
                        f"{TARGET}_historis": "Unit_Historis",
                        f"{TARGET}_upload": "Unit_Upload"
                    }),
                    use_container_width=True,
                    hide_index=True
                )
            elif new_rows.empty:
                st.success(
                    "Tidak ada tanggal baru dan tidak ditemukan perbedaan nilai. "
                    "Data upload sudah tercatat seluruhnya; tidak perlu memperbarui historis."
                )
            else:
                st.warning(
                    f"Ada {len(new_rows)} tanggal baru. Periksa daftar di atas "
                    "sebelum menyiapkan salinan workbook yang diperbarui."
                )
                confirm = st.checkbox(
                    "Saya sudah memeriksa tanggal dan jumlah unit baru di atas."
                )
                if confirm and st.button(
                    "Siapkan salinan data historis terbaru",
                    type="primary"
                ):
                    file_bytes, combined = build_updated_workbook(
                        new_rows, history
                    )
                    st.download_button(
                        "Unduh workbook historis terbaru",
                        data=file_bytes,
                        file_name="Hasil_Analisis_RoKus_DATA78_FINAL_UPDATED.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
                    st.success(
                        f"Salinan berhasil disiapkan: {len(combined)} tanggal, "
                        f"{int(combined[TARGET].sum()):,} unit. "
                        "File sumber dan model tidak diubah."
                    )

            st.caption(
                "Catatan: fitur ini hanya menyiapkan file hasil pembaruan untuk diunduh. "
                "File historis asli, model operasional, dan hasil eksperimen tidak ditimpa "
                "atau dilatih ulang otomatis."
            )
        except Exception as exc:
            st.error(f"Pemeriksaan pembaruan gagal: {exc}")

elif page == "Prediksi Model":
    st.subheader("Prediksi Operasional 1–3 Hari Kalender")
    st.write(
        "Prediksi berikut dibuat secara rekursif. Prediksi setiap model menggunakan hasil "
        "prediksi model itu sendiri sebagai riwayat untuk hari berikutnya."
    )

    try:
        models, metadata = load_models()


        forecast = forecast_calendar_days(
            history, models, metadata, horizon=3
        )

        last_date = history["Tanggal"].max()
        st.info(
            f"Tanggal terakhir yang tercatat: {last_date:%d-%m-%Y}. "
            f"Prediksi kalender: {(last_date + pd.Timedelta(days=1)):%d-%m-%Y} "
            f"sampai {(last_date + pd.Timedelta(days=3)):%d-%m-%Y}."
        )
        st.warning(
            "Perhatian: data pelatihan berasal dari tanggal tercatat yang tidak selalu berurutan. "
            "Prediksi 1–3 hari kalender ini merupakan penggunaan operasional model; "
            "hasil evaluasi penelitian pada halaman Evaluasi Model menggunakan horizon 1–3 observasi, "
            "bukan otomatis 1–3 hari kalender."
        )

        selected_date = st.selectbox(
            "Pilih tanggal prediksi",
            forecast["Tanggal"].drop_duplicates().tolist(),
            format_func=lambda d: pd.Timestamp(d).strftime("%d-%m-%Y")
        )
        selected = forecast.loc[forecast["Tanggal"] == selected_date].copy()

        cols = st.columns(3)
        for col, (_, row) in zip(cols, selected.iterrows()):
            col.metric(
                row["Algoritma"],
                f"{row['Estimasi_Unit_Pembulatan']} unit",
                help=f"Nilai prediksi model: {row['Prediksi_Unit']:.3f} unit"
            )

        st.caption(
            "Prediksi operasional dibatasi minimum 0 unit. Jika model menghasilkan "
            "nilai mentah negatif, nilai 0 yang digunakan untuk tampilan dan "
            "sebagai masukan prediksi rekursif berikutnya. Kolom Prediksi_Mentah "
            "disediakan untuk audit keluaran asli model."
        )
        st.subheader("Tabel Prediksi Ketiga Algoritma")
        st.dataframe(
            forecast.assign(Tanggal=forecast["Tanggal"].dt.strftime("%d-%m-%Y")).round(3),
            use_container_width=True,
            hide_index=True
        )
        
        fig = px.scatter(
            history,
            x="Tanggal",
            y=TARGET,
            title="Distribusi Total Unit Terjual per Tanggal Tercatat",
            labels={
                "Tanggal": "Tanggal",
                TARGET: "Total Unit Terjual"
            },
            hover_data={
                "Tanggal": "|%d-%m-%Y",
                TARGET: True
            }
            )

        fig.update_traces(
            marker=dict(size=9),
            mode="markers"
            )

        fig.update_layout(
            xaxis_title="Tanggal",
            yaxis_title="Total Unit Terjual",
            xaxis=dict(
                tickformat="%d-%m-%Y",
                tickangle=-30
            ),
            margin=dict(l=20, r=20, t=60, b=20)
            )

        st.plotly_chart(fig, use_container_width=True)

        

        st.download_button(
            "Unduh hasil prediksi operasional CSV",
            forecast.assign(Tanggal=forecast["Tanggal"].dt.strftime("%Y-%m-%d"))
            .to_csv(index=False).encode("utf-8-sig"),
            "Prediksi_Operasional_RoKus_1-3_Hari.csv",
            "text/csv"
        )
        st.caption("Hasil merupakan estimasi model, bukan jaminan jumlah penjualan aktual.")

    except Exception as exc:
        st.error(f"Gagal menghasilkan prediksi operasional: {exc}")


elif page == "Evaluasi Model":
    st.subheader("Perbandingan Kinerja Tiga Algoritma")
    st.write(
        "Evaluasi menggunakan hasil Eksperimen 5 dengan konfigurasi 7 fitur dan metode rolling-origin recursive. Horizon menunjukkan jumlah observasi berikutnya, bukan jumlah hari kalender."
    )

    algorithms = evaluation[
        evaluation["Algoritma"].isin(MODEL_ORDER)
    ].copy()

    horizon = st.selectbox(
        "Pilih horizon evaluasi",
        [1, 2, 3],
        format_func=lambda x: f"{x} observasi berikutnya"
    )

    selected_eval = algorithms[
        algorithms["Horizon_Observasi"] == horizon
    ].copy()

    selected_eval["Algoritma"] = pd.Categorical(
        selected_eval["Algoritma"],
        categories=MODEL_ORDER,
        ordered=True
    )
    selected_eval = selected_eval.sort_values("Algoritma")

    if not selected_eval.empty:
        # Ringkasan algoritma terbaik berdasarkan setiap metrik
        c1, c2, c3 = st.columns(3)

        best_mae = selected_eval.loc[selected_eval["MAE"].idxmin()]
        best_rmse = selected_eval.loc[selected_eval["RMSE"].idxmin()]
        best_wape = selected_eval.loc[selected_eval["WAPE (%)"].idxmin()]

        c1.metric("MAE terendah", str(best_mae["Algoritma"]))
        c1.caption(f"Nilai MAE: {best_mae['MAE']:.4f}")

        c2.metric("RMSE terendah", str(best_rmse["Algoritma"]))
        c2.caption(f"Nilai RMSE: {best_rmse['RMSE']:.4f}")

        c3.metric("WAPE terendah", str(best_wape["Algoritma"]))
        c3.caption(f"Nilai WAPE: {best_wape['WAPE (%)']:.2f}%")

        st.dataframe(
            selected_eval.round(4),
            use_container_width=True,
            hide_index=True
        )

        # Grafik perbandingan tiga metrik
        algorithm_colors = {
            "Random Forest": "#2878B5",
            "XGBoost": "#E28E2C",
            "CatBoost": "#3A9D5D"
        }

        for metric, title, y_title in [
            ("MAE", "Perbandingan Mean Absolute Error", "MAE"),
            ("RMSE", "Perbandingan Root Mean Squared Error", "RMSE"),
            (
                "WAPE (%)",
                "Perbandingan Weighted Absolute Percentage Error",
                "WAPE (%)"
            ),
        ]:
            fig = px.bar(
                selected_eval,
                x="Algoritma",
                y=metric,
                color="Algoritma",
                color_discrete_map=algorithm_colors,
                text=selected_eval[metric].round(4),
                title=f"{title} pada Horizon {horizon}"
            )

            fig.update_traces(
                texttemplate="%{text:.4f}",
                textposition="outside"
            )

            fig.update_layout(
                xaxis_title="Algoritma",
                yaxis_title=y_title,
                showlegend=False,
                margin=dict(l=20, r=20, t=60, b=20)
            )

            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning(
            f"Tidak ditemukan hasil evaluasi untuk horizon {horizon}."
        )

    # Perbandingan hasil seluruh horizon
    st.subheader("Perbandingan Hasil pada Seluruh Horizon")

    all_horizon_display = algorithms.copy()
    all_horizon_display["Algoritma"] = all_horizon_display[
        "Algoritma"
    ].astype(str)

    all_horizon_display = all_horizon_display.sort_values(
        ["Horizon_Observasi", "Algoritma"],
        key=lambda col: (
            col.map({name: i for i, name in enumerate(MODEL_ORDER)})
            if col.name == "Algoritma"
            else col
        )
    )

    st.dataframe(
        all_horizon_display.round(4),
        use_container_width=True,
        hide_index=True
    )

    # Perbandingan baseline untuk seluruh horizon
    baseline = evaluation[
        evaluation["Algoritma"].astype(str).str.contains(
            "Baseline", case=False, na=False
        )
    ].copy()

    if not baseline.empty:
        st.subheader("Perbandingan Baseline pada Seluruh Horizon")

        baseline_display = baseline.sort_values("Horizon_Observasi")

        st.dataframe(
            baseline_display.round(4),
            use_container_width=True,
            hide_index=True
        )

    # Detail evaluasi Rolling-Origin
    st.subheader("Detail Evaluasi Rolling-Origin")

    detail_models = rolling_detail[
        rolling_detail["Algoritma"].isin(MODEL_ORDER)
    ].copy()

    detail_horizon = detail_models[
        detail_models["Horizon"] == horizon
    ].copy()

    detail_display = detail_horizon.copy()

    for col in detail_display.columns:
        if (
            "Tanggal" in col
            and pd.api.types.is_datetime64_any_dtype(detail_display[col])
        ):
            detail_display[col] = detail_display[col].dt.strftime("%d-%m-%Y")

    st.dataframe(
        detail_display,
        use_container_width=True,
        hide_index=True
    )

    # Audit titik awal evaluasi
    with st.expander("Audit titik awal evaluasi"):
        audit_display = origin_audit.copy()

        for col in audit_display.columns:
            if (
                "Tanggal" in col
                and pd.api.types.is_datetime64_any_dtype(audit_display[col])
            ):
                audit_display[col] = audit_display[col].dt.strftime("%d-%m-%Y")

        st.dataframe(
            audit_display,
            use_container_width=True,
            hide_index=True
        )

    st.info(
        "Data historis terdiri dari 78 tanggal yang memiliki catatan transaksi "
        "dengan total 2.176 unit terjual. Tanggal tanpa catatan transaksi "
        "tidak otomatis dianggap sebagai penjualan nol. "
        "Dari 78 observasi historis, sebanyak 71 observasi digunakan dalam "
        "pemodelan setelah pembentukan fitur berdasarkan tujuh observasi sebelumnya."
    )
