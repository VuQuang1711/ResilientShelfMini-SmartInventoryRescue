"""
prepare_data.py
---------------
Thực hiện trọn vẹn STEP 1, STEP 2 và STEP 3 trên dữ liệu thực tế Kaggle M5 mở rộng:
- STEP 1: Đọc tiết kiệm RAM từ data/raw/sales_train_validation.csv, lọc toàn bộ
          10 cửa hàng thuộc 3 bang (CA_1..CA_4, TX_1..TX_3, WI_1..WI_3), chọn
          6 item_id bán chạy nhất có tổng doanh số > 0 ở cả 10 cửa hàng trong
          49 ngày cuối (2.940 quan sát sạch) -> lưu data/m5_selected.csv.
- STEP 2: Kiểm tra chất lượng dữ liệu (không xóa ngày doanh số = 0), vẽ 3 biểu đồ
          EDA (results/eda_01.png, eda_02.png, eda_03.png), tách chặt 42 ngày lịch
          sử / 7 ngày kiểm tra (chống data leakage), tính dự báo 7 ngày từ trung
          bình 7 ngày lịch sử cuối -> lưu data/demand_forecast.csv và
          data/demand_actual_test.csv.
- STEP 3: Sinh kịch bản tồn kho đầu kỳ đa vùng (CA_1/WI_1=50%, TX_1=55%, CA_4=80%,
          TX_3=115%, CA_2/WI_2=155%, CA_3/TX_2/WI_3=160%), ngưỡng an toàn 100%,
          sức chứa >=200%, ma trận chi phí đối xứng nội bang (1.0–2.5 USD) và
          liên bang (3.6–5.55 USD), cùng 3 kịch bản NORMAL / FLASH_SALE / SURGE
          -> lưu data/inventory_scenario.csv, data/transfer_cost.csv, data/scenarios.csv.
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "sales_train_validation.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

STORES: List[str] = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3",
]
N_ITEMS = 6
N_RECENT_DAYS = 49
N_HISTORY_DAYS = 42
N_TEST_DAYS = 7

# Quy tắc mô phỏng tồn kho đầu kỳ cho 10 cửa hàng thuộc 3 bang (công bố trong docs/assumptions.md)
INITIAL_INV_RATIO: Dict[str, float] = {
    "CA_1": 0.50,
    "CA_2": 1.55,
    "CA_3": 1.60,
    "CA_4": 0.80,
    "TX_1": 0.55,
    "TX_2": 1.60,
    "TX_3": 1.15,
    "WI_1": 0.50,
    "WI_2": 1.55,
    "WI_3": 1.60,
}
SAFETY_TARGET_RATIO = 1.00
CAPACITY_RATIO = 2.00

# Ma trận chi phí điều chuyển giả định (USD/đơn vị), đối xứng, đường chéo = 0
# Nội bang: 1.0 - 2.5 USD/đv | Liên bang: 3.6 - 5.55 USD/đv
INTRA_STATE_COST: Dict[Tuple[str, str], float] = {
    ("CA_1", "CA_2"): 1.5,
    ("CA_1", "CA_3"): 2.0,
    ("CA_1", "CA_4"): 2.5,
    ("CA_2", "CA_3"): 1.0,
    ("CA_2", "CA_4"): 2.0,
    ("CA_3", "CA_4"): 2.2,
    ("TX_1", "TX_2"): 1.4,
    ("TX_1", "TX_3"): 2.0,
    ("TX_2", "TX_3"): 1.2,
    ("WI_1", "WI_2"): 1.3,
    ("WI_1", "WI_3"): 1.9,
    ("WI_2", "WI_3"): 1.2,
}

INTER_STATE_BASE: Dict[Tuple[str, str], float] = {
    ("CA", "TX"): 3.6,
    ("TX", "CA"): 3.6,
    ("TX", "WI"): 3.9,
    ("WI", "TX"): 3.9,
    ("CA", "WI"): 4.8,
    ("WI", "CA"): 4.8,
}

# Phí mở chuyến xe cố định F_ij (USD / chuyến, dùng chung cho mọi SKU trên cùng tuyến i -> j)
FIXED_COST_INTRA_STATE_USD = 180.0
FIXED_COST_INTER_STATE_USD = 400.0


def get_pair_fixed_cost(s_from: str, s_to: str) -> float:
    """Trả về phí mở chuyến xe cố định (USD/chuyến) giữa 2 cửa hàng."""
    if s_from == s_to:
        return 0.0
    if s_from.split("_")[0] == s_to.split("_")[0]:
        return FIXED_COST_INTRA_STATE_USD
    return FIXED_COST_INTER_STATE_USD


def get_pair_transfer_cost(s_from: str, s_to: str) -> float:
    """Trả về cước điều chuyển đối xứng (USD/đv) giữa 2 cửa hàng."""
    if s_from == s_to:
        return 0.0
    if (s_from, s_to) in INTRA_STATE_COST:
        return float(INTRA_STATE_COST[(s_from, s_to)])
    if (s_to, s_from) in INTRA_STATE_COST:
        return float(INTRA_STATE_COST[(s_to, s_from)])
    st_i, idx_i = s_from.split("_")
    st_j, idx_j = s_to.split("_")
    base = INTER_STATE_BASE[(st_i, st_j)]
    return round(base + 0.15 * (int(idx_i) + int(idx_j) - 2), 2)


def step1_select_m5_data(raw_csv: Path = RAW_CSV) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """STEP 1: Lọc 10 cửa hàng × 6 sản phẩm × 49 ngày cuối từ file M5 gốc."""
    if not raw_csv.exists() or raw_csv.stat().st_size == 0:
        raw_zip = raw_csv.with_suffix(".csv.zip")
        if raw_zip.exists() and raw_zip.stat().st_size > 0:
            print(f"[STEP 1] Phát hiện file nén {raw_zip.name}, đang tự động giải nén vào {raw_csv.parent}...")
            with zipfile.ZipFile(raw_zip, "r") as zf:
                zf.extractall(raw_csv.parent)
    if not raw_csv.exists() or raw_csv.stat().st_size == 0:
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu M5 gốc tại: {raw_csv}\n"
            "Hãy tải file sales_train_validation.csv từ "
            "https://www.kaggle.com/competitions/m5-forecasting-accuracy/data "
            "và đặt vào thư mục data/raw/."
        )

    header_cols = pd.read_csv(raw_csv, nrows=0).columns.tolist()
    day_cols = [c for c in header_cols if c.startswith("d_")]
    if len(day_cols) < N_RECENT_DAYS:
        raise ValueError(f"File dữ liệu chỉ có {len(day_cols)} cột ngày (< {N_RECENT_DAYS}).")

    recent_days = day_cols[-N_RECENT_DAYS:]
    usecols = ["item_id", "store_id"] + recent_days

    print(f"[STEP 1] Đang đọc {raw_csv.name} (chỉ nạp {len(usecols)} cột cho {len(STORES)} cửa hàng)...")
    raw = pd.read_csv(raw_csv, usecols=usecols)
    raw = raw[raw["store_id"].isin(STORES)].copy()

    history_days = recent_days[:N_HISTORY_DAYS]
    last7_hist_days = history_days[-7:]

    raw["last49_sum"] = raw[recent_days].sum(axis=1)
    raw["last7_hist_sum"] = raw[last7_hist_days].sum(axis=1)

    store_counts = raw.groupby("item_id")["store_id"].nunique()
    min_49_by_item = raw.groupby("item_id")["last49_sum"].min()
    min_7h_by_item = raw.groupby("item_id")["last7_hist_sum"].min()

    valid_ids = store_counts[
        (store_counts == len(STORES))
        & (min_49_by_item > 0)
        & (min_7h_by_item > 0)
    ].index

    if len(valid_ids) < N_ITEMS:
        valid_ids = store_counts[(store_counts == len(STORES)) & (min_49_by_item > 0)].index

    if len(valid_ids) < N_ITEMS:
        raise ValueError(f"Không tìm đủ {N_ITEMS} sản phẩm thỏa mãn bán ở cả {len(STORES)} cửa hàng.")

    candidates = raw[raw["item_id"].isin(valid_ids)].copy()
    scores = candidates.groupby("item_id")["last49_sum"].sum()
    chosen_items = scores.sort_values(ascending=False).head(N_ITEMS).index.tolist()

    selected = candidates[candidates["item_id"].isin(chosen_items)].copy()
    selected["store_id"] = pd.Categorical(selected["store_id"], categories=STORES, ordered=True)
    selected["item_id"] = pd.Categorical(selected["item_id"], categories=chosen_items, ordered=True)
    selected = selected.sort_values(["item_id", "store_id"]).reset_index(drop=True)
    selected["item_id"] = selected["item_id"].astype(str)
    selected["store_id"] = selected["store_id"].astype(str)

    out_cols = ["item_id", "store_id"] + recent_days
    out_df = selected[out_cols].copy()
    out_path = DATA_DIR / "m5_selected.csv"
    try:
        out_df.to_csv(out_path, index=False)
    except PermissionError:
        if out_path.exists() and pd.read_csv(out_path).equals(out_df):
            print(f"[STEP 1 INFO] {out_path.name} đang được chương trình khác mở nhưng nội dung đã khớp 100%, tiếp tục bước tiếp theo.")
        else:
            raise

    print(f"[STEP 1 OK] Đã lưu {out_path.name} | Stores: {len(STORES)} | Items ({len(chosen_items)}): {chosen_items} | Rows: {len(out_df)}")
    return out_df, chosen_items, recent_days


def step2_eda_and_forecast(
    selected: pd.DataFrame,
    chosen_items: List[str],
    recent_days: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """STEP 2: Kiểm tra chất lượng dữ liệu, vẽ 3 biểu đồ EDA, tạo dự báo & tập test."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    history_days = recent_days[:N_HISTORY_DAYS]
    test_days = recent_days[N_HISTORY_DAYS:]
    assert len(history_days) == N_HISTORY_DAYS and len(test_days) == N_TEST_DAYS

    # --- 1. Kiểm tra chất lượng dữ liệu ---
    sales_values = selected[recent_days].to_numpy()
    n_rows = len(selected)
    n_days = len(recent_days)
    n_missing = int(pd.isna(sales_values).sum())
    n_negative = int((sales_values < 0).sum())
    n_zeros = int((sales_values == 0).sum())
    zero_pct = 100.0 * n_zeros / sales_values.size

    # --- 2. Dự báo đơn giản (CHỈ dùng lịch sử, KHÔNG nhìn thấy 7 ngày test) ---
    last7_hist = history_days[-7:]
    prev7_hist = history_days[-14:-7]

    forecast_rows = []
    actual_rows = []
    for _, row in selected.iterrows():
        item_id = row["item_id"]
        store_id = row["store_id"]

        hist_last7_vals = row[last7_hist].to_numpy(dtype=float)
        daily_mean = float(np.mean(hist_last7_vals))
        forecast_7d = 7.0 * daily_mean
        seasonal_naive_7d = float(np.sum(row[prev7_hist].to_numpy(dtype=float)))

        forecast_rows.append(
            {
                "item_id": item_id,
                "store_id": store_id,
                "daily_mean_last7_hist": round(daily_mean, 4),
                "forecast_7d": round(forecast_7d, 4),
                "seasonal_naive_7d": round(seasonal_naive_7d, 4),
            }
        )

        test_vals = {d: int(row[d]) for d in test_days}
        actual_record = {
            "item_id": item_id,
            "store_id": store_id,
            **test_vals,
            "actual_7d": int(sum(test_vals.values())),
        }
        actual_rows.append(actual_record)

    forecast_df = pd.DataFrame(forecast_rows)
    actual_df = pd.DataFrame(actual_rows)

    forecast_df.to_csv(DATA_DIR / "demand_forecast.csv", index=False)
    actual_df.to_csv(DATA_DIR / "demand_actual_test.csv", index=False)

    merged_eval = forecast_df.merge(actual_df[["item_id", "store_id", "actual_7d"]], on=["item_id", "store_id"])
    mae_ma7 = float(np.mean(np.abs(merged_eval["forecast_7d"] - merged_eval["actual_7d"])))
    mae_snaive = float(np.mean(np.abs(merged_eval["seasonal_naive_7d"] - merged_eval["actual_7d"])))

    # --- 3. Biểu đồ EDA 01: Biến động doanh số 49 ngày theo 3 bang (CA, TX, WI) cho 6 SKU ---
    sel_with_state = selected.copy()
    sel_with_state["state"] = sel_with_state["store_id"].str.split("_").str[0]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.2), sharex=True)
    axes_flat = axes.ravel()
    x_idx = np.arange(1, N_RECENT_DAYS + 1)
    state_colors = {"CA": "#1f77b4", "TX": "#ff7f0e", "WI": "#2ca02c"}
    for ax, item_id in zip(axes_flat, chosen_items):
        sub = sel_with_state[sel_with_state["item_id"] == item_id]
        for st in ["CA", "TX", "WI"]:
            y = sub[sub["state"] == st][recent_days].sum(axis=0).to_numpy(dtype=float)
            ax.plot(x_idx, y, marker="o", markersize=2.2, linewidth=1.4, label=f"Bang {st}", color=state_colors[st])
        ax.axvline(N_HISTORY_DAYS + 0.5, color="crimson", linestyle="--", linewidth=1.2, label="History / Test" if ax is axes_flat[0] else None)
        ax.set_title(f"{item_id}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Đv/ngày")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", ncol=2, fontsize=7.5)
    axes_flat[4].set_xlabel(f"Ngày ({recent_days[0]} → {recent_days[-1]} | 1–42: History, 43–49: Test)")
    axes_flat[5].set_xlabel(f"Ngày ({recent_days[0]} → {recent_days[-1]} | 1–42: History, 43–49: Test)")
    fig.suptitle("EDA 01: Chuỗi thời gian doanh số 49 ngày theo 3 bang (10 cửa hàng × 6 SKU)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RESULTS_DIR / "eda_01.png", dpi=150)
    plt.close(fig)

    # --- 4. Biểu đồ EDA 02: Tổng doanh số 42 ngày lịch sử theo 10 cửa hàng (xếp chồng 6 SKU) ---
    hist_totals = selected[["item_id", "store_id"]].copy()
    hist_totals["total_42d"] = selected[history_days].sum(axis=1)
    pivot_42 = hist_totals.pivot(index="store_id", columns="item_id", values="total_42d").loc[STORES, chosen_items]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    pivot_42.plot(kind="bar", stacked=True, ax=ax, width=0.68, colormap="tab10")
    totals_per_store = pivot_42.sum(axis=1)
    for idx_s, tot in enumerate(totals_per_store):
        ax.text(idx_s, tot + totals_per_store.max() * 0.018, f"{int(tot):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("EDA 02: Tổng doanh số 42 ngày lịch sử theo 10 cửa hàng (6 SKU)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Cửa hàng (3 bang: CA, TX, WI)")
    ax.set_ylabel("Tổng doanh số 42 ngày (đơn vị)")
    ax.set_ylim(0, totals_per_store.max() * 1.14)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Sản phẩm (SKU)", ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_02.png", dpi=150)
    plt.close(fig)

    # --- 5. Biểu đồ EDA 03: Bản đồ nhiệt nhu cầu dự báo 7 ngày (10 cửa hàng × 6 SKU) ---
    pivot_f7 = forecast_df.pivot(index="store_id", columns="item_id", values="forecast_7d").loc[STORES, chosen_items]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    im = ax.imshow(pivot_f7.to_numpy(), cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(chosen_items)))
    ax.set_xticklabels(chosen_items, fontsize=8.5, rotation=15, ha="right")
    ax.set_yticks(np.arange(len(STORES)))
    ax.set_yticklabels(STORES, fontsize=9)
    vals = pivot_f7.to_numpy()
    vmax = vals.max()
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            txt_col = "white" if v > vmax * 0.55 else "black"
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Dự báo nhu cầu 7 ngày (đơn vị)", fontsize=9)
    ax.set_title("EDA 03: Phân bố nhu cầu dự báo 7 ngày trên mạng lưới 10 cửa hàng × 6 SKU", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Sản phẩm (SKU)")
    ax.set_ylabel("Cửa hàng")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_03.png", dpi=150)
    plt.close(fig)

    # --- 6. Lưu báo cáo EDA Markdown ---
    total_hist_units = int(pivot_42.to_numpy().sum())
    eda_lines = [
        "# Báo cáo Kiểm tra Dữ liệu & EDA (STEP 2)",
        "",
        f"- **Phạm vi dữ liệu M5 thật:** {len(STORES)} cửa hàng (`{', '.join(STORES)}`) × {len(chosen_items)} SKU × {n_days} ngày = **{sales_values.size:,} quan sát**",
        f"- **Số chuỗi (`store × item`):** {n_rows}",
        f"- **Tổng lượng bán 42 ngày lịch sử:** {total_hist_units:,} đơn vị",
        f"- **Số ngày quan sát:** {n_days} (`{recent_days[0]} .. {recent_days[-1]}`)",
        f"  - Lịch sử (*History*): {N_HISTORY_DAYS} ngày (`{history_days[0]} .. {history_days[-1]}`)",
        f"  - Kiểm tra (*Test*): {N_TEST_DAYS} ngày (`{test_days[0]} .. {test_days[-1]}`)",
        f"- **Số giá trị thiếu (`NaN`):** {n_missing}",
        f"- **Số giá trị âm (`< 0`):** {n_negative}",
        f"- **Số ngày doanh số `= 0`:** {n_zeros} / {sales_values.size} ({zero_pct:.2f}%) *(Giữ nguyên, không xóa)*",
        "",
        "## So sánh sai số dự báo 7 ngày trên tập test *(chỉ tham khảo EDA)*",
        f"- **MAE Trung bình 7 ngày lịch sử cuối (dùng cho mô hình):** `{mae_ma7:.2f} đơn vị`",
        f"- **MAE Đối chứng 7 ngày tuần liền trước đó (`lag 2w`):** `{mae_snaive:.2f} đơn vị`",
        "",
        "## Bảng tổng hợp Dự báo 7 ngày vs Thực tế 7 ngày",
        "",
        "```text",
        merged_eval.to_string(index=False),
        "```",
    ]
    (RESULTS_DIR / "eda_report.md").write_text("\n".join(eda_lines) + "\n", encoding="utf-8")

    print(f"[STEP 2 OK] Đã lưu demand_forecast.csv, demand_actual_test.csv và 3 biểu đồ eda_01..03.png.")
    print(f"            Tổng 42 ngày lịch sử: {total_hist_units:,} đv | MAE(MA7)={mae_ma7:.2f} | MAE(lag2w)={mae_snaive:.2f}")
    print(f"            Chất lượng: NaN={n_missing}, âm={n_negative}, bằng 0={n_zeros}/{sales_values.size} ({zero_pct:.2f}%).")
    return forecast_df, actual_df


def step3_create_scenarios(
    forecast_df: pd.DataFrame,
    chosen_items: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """STEP 3: Sinh tồn kho đầu kỳ, sức chứa, ma trận chi phí 10×10 và 3 kịch bản nhu cầu."""
    inv_rows = []
    for _, row in forecast_df.iterrows():
        item_id = row["item_id"]
        store_id = row["store_id"]
        f7 = float(row["forecast_7d"])

        init_inv = int(round(INITIAL_INV_RATIO[store_id] * f7))
        safety_target = int(round(SAFETY_TARGET_RATIO * f7))
        max_surplus = max(0, init_inv - safety_target)
        capacity = max(int(math.ceil(CAPACITY_RATIO * f7)), init_inv)

        inv_rows.append(
            {
                "item_id": item_id,
                "store_id": store_id,
                "forecast_7d": round(f7, 4),
                "initial_inventory": init_inv,
                "safety_target": safety_target,
                "max_surplus_send": max_surplus,
                "capacity": capacity,
            }
        )
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(DATA_DIR / "inventory_scenario.csv", index=False)

    cost_rows = []
    for s_from in STORES:
        for s_to in STORES:
            c = get_pair_transfer_cost(s_from, s_to)
            f_fix = get_pair_fixed_cost(s_from, s_to)
            cost_rows.append(
                {
                    "from_store": s_from,
                    "to_store": s_to,
                    "unit_cost_usd": c,
                    "fixed_cost_usd": f_fix,
                }
            )
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(DATA_DIR / "transfer_cost.csv", index=False)

    # 3 kịch bản: sốc cầu cục bộ đồng thời tại 3 cửa hàng trọng điểm 3 bang (CA_1, TX_1, WI_1) cho 2 SKU bán chạy nhất
    shock_stores = ["CA_1", "TX_1", "WI_1"]
    shock_items = chosen_items[:2]
    scenarios_rows = [
        {
            "scenario": "NORMAL",
            "item_id": "ALL",
            "store_id": "ALL",
            "multiplier": 1.0,
            "description": "Nhu cầu gốc trên toàn mạng lưới 10 cửa hàng × 6 SKU (không có sốc cầu).",
        }
    ]
    for st in shock_stores:
        for it in shock_items:
            scenarios_rows.append(
                {
                    "scenario": "FLASH_SALE",
                    "item_id": it,
                    "store_id": st,
                    "multiplier": 1.3,
                    "description": f"Tăng +30% nhu cầu cục bộ tại CA_1, TX_1, WI_1 cho 2 SKU chủ lực ({', '.join(shock_items)}).",
                }
            )
    for st in shock_stores:
        for it in shock_items:
            scenarios_rows.append(
                {
                    "scenario": "SURGE",
                    "item_id": it,
                    "store_id": st,
                    "multiplier": 1.5,
                    "description": f"Tăng +50% nhu cầu đột biến tại CA_1, TX_1, WI_1 cho 2 SKU chủ lực ({', '.join(shock_items)}).",
                }
            )

    scenarios_df = pd.DataFrame(scenarios_rows)
    scenarios_df.to_csv(DATA_DIR / "scenarios.csv", index=False)

    print("[STEP 3 OK] Đã lưu inventory_scenario.csv (60 chuỗi), transfer_cost.csv (10×10) và scenarios.csv.")
    return inv_df, cost_df, scenarios_df


def main() -> int:
    selected, chosen_items, recent_days = step1_select_m5_data()
    forecast_df, _ = step2_eda_and_forecast(selected, chosen_items, recent_days)
    step3_create_scenarios(forecast_df, chosen_items)
    print("\n[DONE] Hoàn tất chuẩn bị dữ liệu mở rộng (10 cửa hàng × 6 SKU = 2.940 quan sát). Bước tiếp theo: py src/run_experiments.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
