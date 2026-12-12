"""
sensitivity_analysis.py
-----------------------
Phân tích độ nhạy (Sensitivity Analysis) cho:
1. Tham số hàm mục tiêu: phạt thiếu hàng p (shortage_penalty) và chi phí tồn dư h (leftover_cost).
   Kiểm chứng điều kiện hòa vốn kinh tế: chuyển hàng có lợi <=> c_ij < p + h,
   và tỷ lệ phục vụ Newsvendor p / (p + h).
2. Siêu tham số thuật toán KLA–LS: (pop_size, max_iter, ls_every) về độ chính xác vs thời gian chạy.

Đầu ra:
- results/sensitivity_objective.csv
- results/sensitivity_hyperparams.csv
- results/sensitivity_objective.png
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kla import solve_kla
from local_search import solve_kla_ls
from simulator import compute_objective_from_demand, load_problem_instance, no_transfer_plan, simulate_7_days
from verify_optimality_milp import solve_milp_exact


def run_objective_sensitivity() -> pd.DataFrame:
    base_inst = load_problem_instance(DATA_DIR, "SURGE")
    configs = [
        # Thay đổi phạt thiếu hàng p (giữ h = 0.5)
        ("sweep_p", 1.5, 0.5),
        ("sweep_p", 2.0, 0.5),
        ("sweep_p", 3.0, 0.5),
        ("sweep_p", 5.0, 0.5),
        ("sweep_p", 10.0, 0.5),
        ("sweep_p", 15.0, 0.5),
        # Thay đổi chi phí lưu kho h (giữ p = 10.0)
        ("sweep_h", 10.0, 0.1),
        ("sweep_h", 10.0, 0.5),
        ("sweep_h", 10.0, 1.5),
        ("sweep_h", 10.0, 3.0),
    ]
    rows = []
    for group, p_val, h_val in configs:
        inst = copy.deepcopy(base_inst)
        inst.shortage_penalty = p_val
        inst.leftover_cost = h_val

        _, milp_f, _, _ = solve_milp_exact(inst)
        m_none = simulate_7_days(no_transfer_plan(inst), inst, use_actual=True)["metrics"]

        kla_costs, klals_costs, klals_fobjs, klals_units, klals_fr = [], [], [], [], []
        for seed in (42, 43, 44):
            xk, _ = solve_kla(inst, pop_size=15, max_iter=35, seed=seed)
            kla_costs.append(simulate_7_days(xk, inst, use_actual=True)["metrics"]["total_cost"])

            xl, _ = solve_kla_ls(inst, pop_size=15, max_iter=35, seed=seed, ls_every=10)
            ml = simulate_7_days(xl, inst, use_actual=True)["metrics"]
            klals_costs.append(ml["total_cost"])
            klals_units.append(ml["total_units_moved"])
            klals_fr.append(ml["fill_rate"])
            klals_fobjs.append(compute_objective_from_demand(xl, inst, inst.forecast_demand)["total_cost"])

        kla_mean = float(np.mean(kla_costs))
        klals_mean = float(np.mean(klals_costs))
        gap_pct = 100.0 * (kla_mean - klals_mean) / kla_mean if kla_mean > 0 else 0.0
        milp_gap = max(abs(v - milp_f) for v in klals_fobjs)

        rows.append(
            {
                "group": group,
                "p_shortage": p_val,
                "h_leftover": h_val,
                "breakeven_p_plus_h": round(p_val + h_val, 2),
                "newsvendor_fractile_pct": round(100.0 * p_val / (p_val + h_val), 2),
                "no_transfer_cost": round(float(m_none["total_cost"]), 2),
                "kla_mean_cost": round(kla_mean, 2),
                "klals_mean_cost": round(klals_mean, 2),
                "klals_std": round(float(np.std(klals_costs, ddof=1)), 2),
                "klals_vs_kla_pct": round(-gap_pct, 2),
                "klals_units_moved": int(round(float(np.mean(klals_units)))),
                "klals_fill_rate": round(float(np.mean(klals_fr)), 2),
                "milp_forecast_opt": round(milp_f, 2),
                "milp_max_gap": round(milp_gap, 4),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sensitivity_objective.csv", index=False)
    return df


def run_hyperparam_sensitivity() -> pd.DataFrame:
    inst = load_problem_instance(DATA_DIR, "SURGE")
    _, milp_f, _, _ = solve_milp_exact(inst)
    configs = [
        (10, 20, 10),
        (15, 25, 10),
        (15, 35, 10),  # Cấu hình mặc định
        (20, 50, 10),
        (15, 35, 5),
    ]
    rows = []
    for pop, iters, lse in configs:
        costs, fobjs, rts = [], [], []
        for seed in (42, 43, 44):
            xl, info = solve_kla_ls(inst, pop_size=pop, max_iter=iters, seed=seed, ls_every=lse)
            costs.append(simulate_7_days(xl, inst, use_actual=True)["metrics"]["total_cost"])
            fobjs.append(float(info["forecast_objective"]))
            rts.append(float(info["runtime_sec"]))
        rows.append(
            {
                "pop_size": pop,
                "max_iter": iters,
                "ls_every": lse,
                "mean_test_cost": round(float(np.mean(costs)), 2),
                "std_test_cost": round(float(np.std(costs, ddof=1)), 2),
                "milp_max_gap": round(max(abs(v - milp_f) for v in fobjs), 4),
                "mean_runtime_sec": round(float(np.mean(rts)), 3),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sensitivity_hyperparams.csv", index=False)
    return df


def plot_sensitivity(obj_df: pd.DataFrame) -> None:
    sub_p = obj_df[obj_df["group"] == "sweep_p"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    axes[0].plot(sub_p["p_shortage"], sub_p["no_transfer_cost"], "o--", label="No Transfer", color="#1f77b4")
    axes[0].plot(sub_p["p_shortage"], sub_p["kla_mean_cost"], "s--", label="KLA thuần", color="#2ca02c")
    axes[0].plot(sub_p["p_shortage"], sub_p["klals_mean_cost"], "^-", label="KLA–LS (= MILP)", color="#d62728", linewidth=2.2)
    axes[0].set_title("Độ nhạy tổng chi phí theo phạt thiếu hàng p (h = 0,5 $)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Hệ số phạt thiếu hàng p (USD/đv)")
    axes[0].set_ylabel("Tổng chi phí kiểm tra 7 ngày (USD)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    ax2 = axes[1]
    ax2.bar(sub_p["p_shortage"].astype(str), sub_p["klals_units_moved"], color="#3b82f6", alpha=0.8, label="Tổng lượng chuyển (đv)")
    ax2.set_title("Lượng điều chuyển & Fill Rate của KLA–LS theo p", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Hệ số phạt thiếu hàng p (USD/đv)")
    ax2.set_ylabel("Tổng lượng điều chuyển (đơn vị)", color="#1d4ed8")
    ax2.grid(axis="y", alpha=0.3)
    ax2_r = ax2.twinx()
    ax2_r.plot(sub_p["p_shortage"].astype(str), sub_p["klals_fill_rate"], "o-", color="#dc2626", linewidth=2.0, label="Fill Rate (%)")
    ax2_r.set_ylabel("Fill Rate (%)", color="#dc2626")
    ax2_r.set_ylim(78, 100)

    fig.suptitle("Phân tích độ nhạy tham số hàm mục tiêu (Kịch bản SURGE — 10 kho × 6 SKU)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(RESULTS_DIR / "sensitivity_objective.png", dpi=150)
    plt.close(fig)


def main() -> None:
    print("=== 1. PHÂN TÍCH ĐỘ NHẠY THAM SỐ HÀM MỤC TIÊU (p, h) TRÊN KỊCH BẢN SURGE ===")
    obj_df = run_objective_sensitivity()
    print(obj_df.to_string(index=False))

    print("\n=== 2. PHÂN TÍCH ĐỘ NHẠY SIÊU THAM SỐ KLA–LS (pop_size, max_iter, ls_every) ===")
    hp_df = run_hyperparam_sensitivity()
    print(hp_df.to_string(index=False))

    plot_sensitivity(obj_df)
    print("\n[DONE] Đã lưu sensitivity_objective.csv, sensitivity_hyperparams.csv và sensitivity_objective.png")


if __name__ == "__main__":
    main()
