# -*- coding: utf-8 -*-
"""
verify_optimality_milp.py
-------------------------
Kiểm chứng độc lập bằng Quy hoạch nguyên tuyến tính hỗn hợp (MILP — scipy.optimize.milp / HiGHS):
- Hỗ trợ đầy đủ bài toán NP-hard liên kết đa SKU có phí mở chuyến cố định F_ij * y_ij
  (540 biến nguyên x_ijk + 90 biến nhị phân y_ij + ràng buộc liên kết Big-M).
- Đối chiếu trực tiếp nghiệm chính xác MILP với Greedy (baseline) và KLA–LS (5 seeds: 42..46),
  chứng minh rõ khoảng cách tối ưu mà KLA–LS vượt qua Greedy!
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from greedy import solve_greedy
from local_search import solve_kla_ls
from simulator import ProblemInstance, compute_objective_from_demand, load_problem_instance


def solve_milp_exact(inst: ProblemInstance) -> Tuple[np.ndarray, float, bool, float]:
    """
    Giải chính xác bài toán điều chuyển đa cửa hàng đa SKU (có hoặc không có phí cố định F_ij)
    bằng bộ giải MILP (HiGHS) trên hàm mục tiêu dự báo.
    """
    S, K = inst.n_stores, inst.n_items
    pairs = [(i, j) for i in range(S) for j in range(S) if i != j]
    P = len(pairs)
    use_fixed = inst.has_fixed_cost

    n_x = P * K
    n_y = P if use_fixed else 0
    n_s = S * K
    n_l = S * K
    n_tot = n_x + n_y + n_s + n_l

    def idx_x(p: int, k: int) -> int:
        return p * K + k

    def idx_y(p: int) -> int:
        return n_x + p

    def idx_s(s: int, k: int) -> int:
        return n_x + n_y + s * K + k

    def idx_l(s: int, k: int) -> int:
        return n_x + n_y + n_s + s * K + k

    c = np.zeros(n_tot, dtype=float)
    for p, (i, j) in enumerate(pairs):
        for k in range(K):
            c[idx_x(p, k)] = float(inst.transfer_cost[i, j])
        if use_fixed:
            c[idx_y(p)] = float(inst.fixed_transfer_cost[i, j])
    c[n_x + n_y : n_x + n_y + n_s] = float(inst.shortage_penalty)
    c[n_x + n_y + n_s :] = float(inst.leftover_cost)

    n_con = 5 * S * K + (P if use_fixed else 0)
    A = lil_matrix((n_con, n_tot), dtype=float)
    b = np.zeros(n_con, dtype=float)
    r = 0

    for s in range(S):
        in_ps = [p for p, (_, j) in enumerate(pairs) if j == s]
        out_ps = [p for p, (i, _) in enumerate(pairs) if i == s]
        for k in range(K):
            I0 = float(inst.initial_inventory[s, k])
            D = float(inst.forecast_demand[s, k])
            M_send = float(inst.max_surplus_send[s, k])
            cap = float(inst.capacity[s, k])

            # 1. outflow <= max_surplus_send
            for p in out_ps:
                A[r, idx_x(p, k)] = 1.0
            b[r] = M_send
            r += 1

            # 2. inflow - outflow <= cap - I0
            for p in in_ps:
                A[r, idx_x(p, k)] = 1.0
            for p in out_ps:
                A[r, idx_x(p, k)] = -1.0
            b[r] = cap - I0
            r += 1

            # 3. outflow - inflow <= I0
            for p in out_ps:
                A[r, idx_x(p, k)] = 1.0
            for p in in_ps:
                A[r, idx_x(p, k)] = -1.0
            b[r] = I0
            r += 1

            # 4. shortage >= D - I_after
            for p in out_ps:
                A[r, idx_x(p, k)] = 1.0
            for p in in_ps:
                A[r, idx_x(p, k)] = -1.0
            A[r, idx_s(s, k)] = -1.0
            b[r] = I0 - D
            r += 1

            # 5. leftover >= I_after - D
            for p in in_ps:
                A[r, idx_x(p, k)] = 1.0
            for p in out_ps:
                A[r, idx_x(p, k)] = -1.0
            A[r, idx_l(s, k)] = -1.0
            b[r] = D - I0
            r += 1

    if use_fixed:
        for p, (i, _) in enumerate(pairs):
            M_p = float(np.sum(inst.max_surplus_send[i, :]))
            for k in range(K):
                A[r, idx_x(p, k)] = 1.0
            A[r, idx_y(p)] = -M_p
            b[r] = 0.0
            r += 1

    integrality = np.zeros(n_tot, dtype=int)
    integrality[: n_x + n_y] = 1
    lb = np.zeros(n_tot, dtype=float)
    ub = np.full(n_tot, np.inf, dtype=float)
    if use_fixed:
        ub[n_x : n_x + n_y] = 1.0

    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A.tocsc(), -np.inf, b),
    )
    elapsed = time.perf_counter() - t0

    x_sol = np.zeros((S, S, K), dtype=int)
    if res.success:
        for p, (i, j) in enumerate(pairs):
            for k in range(K):
                x_sol[i, j, k] = int(round(res.x[idx_x(p, k)]))
    return x_sol, float(res.fun), bool(res.success), elapsed


def solve_sku_milp_exact(inst: ProblemInstance, k: int) -> Tuple[float, bool]:
    """Hàm tương thích ngược cho 1 SKU (khi F_ij = 0)."""
    sub = ProblemInstance(
        scenario_name=inst.scenario_name,
        stores=inst.stores,
        items=[inst.items[k]],
        initial_inventory=inst.initial_inventory[:, k : k + 1],
        safety_target=inst.safety_target[:, k : k + 1],
        max_surplus_send=inst.max_surplus_send[:, k : k + 1],
        capacity=inst.capacity[:, k : k + 1],
        forecast_demand=inst.forecast_demand[:, k : k + 1],
        transfer_cost=inst.transfer_cost,
        fixed_transfer_cost=np.zeros_like(inst.transfer_cost),
        shortage_penalty=inst.shortage_penalty,
        leftover_cost=inst.leftover_cost,
    )
    _, val, ok, _ = solve_milp_exact(sub)
    return val, ok


def main() -> None:
    print("=== KIỂM CHỨNG NGHIỆM TỐI ƯU NP-HARD (MILP) VS GREEDY & KLA–LS ===")
    for scen in ("NORMAL", "FLASH_SALE", "SURGE"):
        inst = load_problem_instance(DATA_DIR, scen)
        x_milp, milp_total, ok, rt_m = solve_milp_exact(inst)
        if not ok:
            raise RuntimeError(f"MILP thất bại ở kịch bản {scen}.")
        milp_routes = int(np.sum(x_milp.sum(axis=2) > 0))

        x_greedy, _ = solve_greedy(inst)
        greedy_eval = compute_objective_from_demand(x_greedy, inst, inst.forecast_demand)
        greedy_obj = float(greedy_eval["total_cost"])
        greedy_routes = int(greedy_eval["active_routes"])

        kla_ls_objs, kla_ls_routes = [], []
        for seed in (42, 43, 44, 45, 46):
            x_kl, _ = solve_kla_ls(inst, pop_size=15, max_iter=35, seed=seed, ls_every=10)
            ev = compute_objective_from_demand(x_kl, inst, inst.forecast_demand)
            kla_ls_objs.append(float(ev["total_cost"]))
            kla_ls_routes.append(int(ev["active_routes"]))

        best_kl = min(kla_ls_objs)
        mean_kl = float(np.mean(kla_ls_objs))
        gap_best_pct = 100.0 * (best_kl - milp_total) / milp_total
        gap_mean_pct = 100.0 * (mean_kl - milp_total) / milp_total
        gap_greedy_pct = 100.0 * (greedy_obj - milp_total) / milp_total

        assert mean_kl <= greedy_obj + 1e-6, f"KLA-LS ({mean_kl}) phải tốt hơn hoặc bằng Greedy ({greedy_obj})!"
        assert gap_best_pct < 0.5, f"Best KLA-LS lệch MILP quá 0.5%: {gap_best_pct:.2f}%"

        print(
            f"  [PASS] {scen:10s} | MILP = {milp_total:8.2f} $ ({milp_routes} tuyến, {rt_m:.2f}s) "
            f"| Greedy = {greedy_obj:8.2f} $ ({greedy_routes} tuyến, +{gap_greedy_pct:.2f}%) "
            f"| KLA–LS TB = {mean_kl:8.2f} $ (Best={best_kl:.2f} $, gap={gap_best_pct:.2f}%, mean_gap={gap_mean_pct:.2f}%, tuyến={sorted(set(kla_ls_routes))})"
        )

    print("=== XÁC NHẬN: KLA–LS VƯỢT TRỘI GREEDY VÀ TIỆM CẬN / CHẠM ĐÚNG NGHIỆM TỐI ƯU NP-HARD MILP ===")


if __name__ == "__main__":
    main()
