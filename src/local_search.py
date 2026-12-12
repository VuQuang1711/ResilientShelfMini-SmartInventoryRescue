"""
local_search.py
---------------
Thuật toán Tìm kiếm cục bộ (Local Search) và thuật toán lai Memetic KLA–LS (STEP 6).

Hỗ trợ cả hai chế độ bài toán:
1. Bài toán NP-hard liên kết đa SKU có phí mở chuyến cố định F_ij (Fixed-Charge Multi-SKU):
   - N1: Điều chỉnh số lượng đa bước (±50, ±20, ±10, ±5, ±2, ±1) có tính đến bật/tắt phí F_ij.
   - N2: Đổi kho gửi (Swap Sender) có tính đến đóng/mở tuyến F_ij.
   - N3: Hoán đổi chéo 2 tuyến (2-Arc Cross-Swap) có tính đến đóng/mở tuyến F_ij.
   - N4: Gộp tuyến & Đóng chuyến đa SKU (Multi-SKU Route Consolidation / Drop-Route / Hub-Swap):
         đóng trọn 1 chuyến xe (i -> j) trên cả K SKU rồi dồn hàng sang tuyến đã mở hoặc 1 kho nguồn duy nhất.
   - N5: Mở chuyến gộp đa SKU (Joint Multi-SKU Route Opening): đồng thời nạp nhiều SKU vào 1 xe
         để vượt ngưỡng phí cố định F_ij mà tối ưu từng SKU đơn lẻ không nhận ra.
2. Bài toán tuyến tính tách rời từng SKU (F_ij = 0):
   - 4 lân cận O(1): đa bước ±50..±1, Đổi kho gửi, Đổi kho nhận, Hoán đổi chéo 2 tuyến.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np

from kla import (
    _off_diagonal_indices,
    build_coupled_bounds_and_sparse_init,
    build_sku_bounds,
    decode_3d_coupled,
    decode_vector_to_sku_matrix,
    encode_3d_coupled,
    encode_sku_matrix_to_vector,
    evaluate_sku_objective,
    kla_optimize_continuous,
)
from simulator import (
    ProblemInstance,
    check_feasible,
    compute_objective_from_demand,
)


def _is_sku_matrix_feasible(
    x_mat: np.ndarray,
    initial_inv_k: np.ndarray,
    max_surplus_k: np.ndarray,
    capacity_k: np.ndarray,
) -> bool:
    if np.any(x_mat < 0):
        return False
    if np.any(np.diag(x_mat) != 0):
        return False
    outflow = x_mat.sum(axis=1)
    if np.any(outflow > max_surplus_k):
        return False
    inv_after = initial_inv_k + x_mat.sum(axis=0) - outflow
    if np.any(inv_after < 0) or np.any(inv_after > capacity_k):
        return False
    return True


def local_search_sku(
    start_mat: np.ndarray,
    initial_inv_k: np.ndarray,
    max_surplus_k: np.ndarray,
    capacity_k: np.ndarray,
    forecast_k: np.ndarray,
    transfer_cost: np.ndarray,
    shortage_penalty: float,
    leftover_cost: float,
    max_rounds: int = 30,
    steps: Tuple[int, ...] = (50, 20, 10, 5, 2, 1),
) -> Tuple[np.ndarray, float, int]:
    """Tìm kiếm cục bộ đa bước O(1) cho 1 SKU (khi không có phí cố định F_ij)."""
    S = initial_inv_k.shape[0]
    x = np.asarray(start_mat, dtype=int).copy()
    outflow = x.sum(axis=1)
    inflow = x.sum(axis=0)
    inv_after = initial_inv_k + inflow - outflow

    def store_pen(idx: int, inv_val: int) -> float:
        d = float(forecast_k[idx])
        if inv_val < d:
            return shortage_penalty * (d - inv_val)
        return leftover_cost * (inv_val - d)

    pen = np.array([store_pen(s, int(inv_after[s])) for s in range(S)], dtype=float)
    best_obj = float(np.sum(x * transfer_cost)) + float(np.sum(pen))
    improvements = 0

    for _ in range(max_rounds):
        improved_this_round = False

        # N1: +/- delta on (i -> j)
        for i in range(S):
            if max_surplus_k[i] <= 0:
                continue
            for j in range(S):
                if i == j:
                    continue
                cij = float(transfer_cost[i, j])
                for delta in steps:
                    for sign in (-1, 1):
                        d = sign * delta
                        if x[i, j] + d < 0 or outflow[i] + d > max_surplus_k[i]:
                            continue
                        ni = int(inv_after[i] - d)
                        nj = int(inv_after[j] + d)
                        if ni < 0 or ni > capacity_k[i] or nj < 0 or nj > capacity_k[j]:
                            continue
                        new_pi = store_pen(i, ni)
                        new_pj = store_pen(j, nj)
                        diff = d * cij + (new_pi - pen[i]) + (new_pj - pen[j])
                        if diff < -1e-9:
                            x[i, j] += d
                            outflow[i] += d
                            inflow[j] += d
                            inv_after[i], inv_after[j] = ni, nj
                            pen[i], pen[j] = new_pi, new_pj
                            best_obj += diff
                            improvements += 1
                            improved_this_round = True

        # N2: Swap Sender
        for i in range(S):
            for j in range(S):
                if i == j or x[i, j] <= 0:
                    continue
                for i_alt in range(S):
                    if i_alt == i or i_alt == j or max_surplus_k[i_alt] <= 0:
                        continue
                    rem_alt = int(max_surplus_k[i_alt] - outflow[i_alt])
                    if rem_alt <= 0:
                        continue
                    max_d = min(int(x[i, j]), rem_alt)
                    for d in sorted({min(max_d, s) for s in steps} | {max_d}, reverse=True):
                        if d <= 0 or x[i, j] < d:
                            continue
                        ni = int(inv_after[i] + d)
                        na = int(inv_after[i_alt] - d)
                        if ni > capacity_k[i] or na < 0:
                            continue
                        new_pi, new_pa = store_pen(i, ni), store_pen(i_alt, na)
                        diff = (
                            d * (float(transfer_cost[i_alt, j]) - float(transfer_cost[i, j]))
                            + (new_pi - pen[i])
                            + (new_pa - pen[i_alt])
                        )
                        if diff < -1e-9:
                            x[i, j] -= d
                            x[i_alt, j] += d
                            outflow[i] -= d
                            outflow[i_alt] += d
                            inv_after[i], inv_after[i_alt] = ni, na
                            pen[i], pen[i_alt] = new_pi, new_pa
                            best_obj += diff
                            improvements += 1
                            improved_this_round = True
                            break

        # N3: Swap Receiver
        for i in range(S):
            for j in range(S):
                if i == j or x[i, j] <= 0:
                    continue
                for j_alt in range(S):
                    if j_alt == i or j_alt == j:
                        continue
                    room_alt = int(capacity_k[j_alt] - inv_after[j_alt])
                    if room_alt <= 0:
                        continue
                    max_d = min(int(x[i, j]), room_alt)
                    for d in sorted({min(max_d, s) for s in steps} | {max_d}, reverse=True):
                        if d <= 0 or x[i, j] < d:
                            continue
                        nj = int(inv_after[j] - d)
                        na = int(inv_after[j_alt] + d)
                        if nj < 0 or na > capacity_k[j_alt]:
                            continue
                        new_pj, new_pa = store_pen(j, nj), store_pen(j_alt, na)
                        diff = (
                            d * (float(transfer_cost[i, j_alt]) - float(transfer_cost[i, j]))
                            + (new_pj - pen[j])
                            + (new_pa - pen[j_alt])
                        )
                        if diff < -1e-9:
                            x[i, j] -= d
                            x[i, j_alt] += d
                            inflow[j] -= d
                            inflow[j_alt] += d
                            inv_after[j], inv_after[j_alt] = nj, na
                            pen[j], pen[j_alt] = new_pj, new_pa
                            best_obj += diff
                            improvements += 1
                            improved_this_round = True
                            break

        # N4: 2-Arc Cross-Swap
        active_arcs = [(i, j) for i in range(S) for j in range(S) if i != j and x[i, j] > 0]
        n_act = len(active_arcs)
        for a_idx in range(n_act):
            i1, j1 = active_arcs[a_idx]
            if x[i1, j1] <= 0:
                continue
            for b_idx in range(a_idx + 1, n_act):
                i2, j2 = active_arcs[b_idx]
                if x[i2, j2] <= 0 or i1 == i2 or j1 == j2 or i1 == j2 or i2 == j1:
                    continue
                gain = (float(transfer_cost[i1, j1]) + float(transfer_cost[i2, j2])) - (
                    float(transfer_cost[i1, j2]) + float(transfer_cost[i2, j1])
                )
                if gain > 1e-9:
                    d = int(min(x[i1, j1], x[i2, j2]))
                    if d > 0:
                        x[i1, j1] -= d
                        x[i2, j2] -= d
                        x[i1, j2] += d
                        x[i2, j1] += d
                        best_obj -= d * gain
                        improvements += 1
                        improved_this_round = True

        if not improved_this_round:
            break

    exact_obj = evaluate_sku_objective(
        x, initial_inv_k, forecast_k, transfer_cost, shortage_penalty, leftover_cost
    )
    return x, exact_obj, improvements


def joint_multi_sku_local_search(
    start_transfers: np.ndarray,
    instance: ProblemInstance,
    max_rounds: int = 25,
    steps: Tuple[int, ...] = (50, 20, 10, 5, 2, 1),
) -> Tuple[np.ndarray, float, int]:
    """
    Tìm kiếm cục bộ liên kết đa SKU (Joint Multi-SKU Local Search) cho bài toán
    NP-hard Fixed-Charge Transshipment có phí mở chuyến cố định F_ij.
    """
    S, K = instance.n_stores, instance.n_items
    F_mat = instance.fixed_transfer_cost
    C_mat = instance.transfer_cost
    x = np.asarray(start_transfers, dtype=int).copy()
    improvements = 0

    def eval_obj(xm: np.ndarray) -> float:
        return float(compute_objective_from_demand(xm, instance, instance.forecast_demand)["total_cost"])

    def is_feasible_all(xm: np.ndarray) -> bool:
        for k in range(K):
            if not _is_sku_matrix_feasible(
                xm[:, :, k],
                instance.initial_inventory[:, k],
                instance.max_surplus_send[:, k],
                instance.capacity[:, k],
            ):
                return False
        return True

    def fill_on_open_routes(xm: np.ndarray) -> None:
        """Nhanh chóng lấp đầy thiếu hụt trên các tuyến ĐÃ MỞ (0 chi phí cố định tăng thêm)."""
        rqty = xm.sum(axis=2)
        open_pairs = [(i, j) for i in range(S) for j in range(S) if i != j and rqty[i, j] > 0]
        open_pairs.sort(key=lambda p: C_mat[p[0], p[1]])
        for i, j in open_pairs:
            if C_mat[i, j] >= instance.shortage_penalty + instance.leftover_cost:
                continue
            for k in range(K):
                rem_i = int(instance.max_surplus_send[i, k] - xm[i, :, k].sum())
                if rem_i <= 0:
                    continue
                inv_j = int(instance.initial_inventory[j, k] + xm[:, j, k].sum() - xm[j, :, k].sum())
                def_j = int(max(0, round(instance.forecast_demand[j, k] - inv_j)))
                room_j = int(instance.capacity[j, k] - inv_j)
                take = min(rem_i, def_j, room_j)
                if take > 0:
                    xm[i, j, k] += take

    best_f = eval_obj(x)

    for _ in range(max_rounds):
        improved = False

        # --- N4: Gộp tuyến / Đóng chuyến / Đổi kho trung tâm (Multi-SKU) ---
        route_qty = x.sum(axis=2)
        active_routes = [(i, j) for i in range(S) for j in range(S) if i != j and route_qty[i, j] > 0]
        active_routes.sort(key=lambda p: route_qty[p[0], p[1]])

        for i, j in active_routes:
            if x[i, j, :].sum() == 0:
                continue

            # 4A: Đóng hẳn tuyến (i -> j) nếu phí cố định lớn hơn lợi ích hàng chuyển
            cand = x.copy()
            cand[i, j, :] = 0
            f_drop = eval_obj(cand)
            if f_drop < best_f - 1e-9:
                x, best_f, improvements, improved = cand, f_drop, improvements + 1, True
                continue

            # 4B: Đóng tuyến (i -> j) và dồn toàn bộ hàng sang các tuyến ĐÃ MỞ đến j
            cand = x.copy()
            cand[i, j, :] = 0
            fill_on_open_routes(cand)
            if is_feasible_all(cand):
                f_reroute = eval_obj(cand)
                if f_reroute < best_f - 1e-9:
                    x, best_f, improvements, improved = cand, f_reroute, improvements + 1, True
                    continue

            # 4C: Thay thế trọn gói tuyến (i -> j) bằng 1 kho gửi thay thế (ia -> j) + tận dụng tuyến đã mở
            alt_senders = [ia for ia in range(S) if ia != i and ia != j and instance.max_surplus_send[ia, :].sum() > 0]
            alt_senders.sort(key=lambda ia: C_mat[ia, j])
            replaced = False
            for ia in alt_senders:
                if x[ia, j, :].sum() > 0:
                    continue
                cand2 = x.copy()
                cand2[i, j, :] = 0
                for k in range(K):
                    rem_ia = int(instance.max_surplus_send[ia, k] - cand2[ia, :, k].sum())
                    inv_j = int(instance.initial_inventory[j, k] + cand2[:, j, k].sum() - cand2[j, :, k].sum())
                    def_j = int(max(0, round(instance.forecast_demand[j, k] - inv_j)))
                    room_j = int(instance.capacity[j, k] - inv_j)
                    take = min(rem_ia, def_j, room_j)
                    if take > 0:
                        cand2[ia, j, k] += take
                fill_on_open_routes(cand2)
                if is_feasible_all(cand2):
                    f2 = eval_obj(cand2)
                    if f2 < best_f - 1e-9:
                        x, best_f, improvements, improved, replaced = cand2, f2, improvements + 1, True, True
                        break
            if replaced:
                continue

        # --- N5: Mở đồng thời 1 tuyến gộp đa SKU (i -> j) ---
        route_qty = x.sum(axis=2)
        for i in range(S):
            if instance.max_surplus_send[i, :].sum() <= 0:
                continue
            for j in range(S):
                if i == j or route_qty[i, j] > 0:
                    continue
                if C_mat[i, j] >= instance.shortage_penalty + instance.leftover_cost:
                    continue
                cand = x.copy()
                moved_any = False
                for k in range(K):
                    rem_i = int(instance.max_surplus_send[i, k] - cand[i, :, k].sum())
                    inv_j = int(instance.initial_inventory[j, k] + cand[:, j, k].sum() - cand[j, :, k].sum())
                    def_j = int(max(0, round(instance.forecast_demand[j, k] - inv_j)))
                    room_j = int(instance.capacity[j, k] - inv_j)
                    take = min(rem_i, def_j, room_j)
                    if take > 0:
                        cand[i, j, k] += take
                        moved_any = True
                if moved_any and is_feasible_all(cand):
                    f_open = eval_obj(cand)
                    if f_open < best_f - 1e-9:
                        x, best_f, improvements, improved = cand, f_open, improvements + 1, True
                        route_qty[i, j] = x[i, j, :].sum()

        # --- N1, N2, N3: Tinh chỉnh từng SKU có tính chênh lệch phí cố định F_ij ---
        route_qty = x.sum(axis=2)
        for k in range(K):
            out = x[:, :, k].sum(axis=1)
            inf = x[:, :, k].sum(axis=0)
            inv = instance.initial_inventory[:, k] + inf - out
            fore = instance.forecast_demand[:, k]
            surp = instance.max_surplus_send[:, k]
            cap = instance.capacity[:, k]

            def spen(s: int, iv: int) -> float:
                d_val = float(fore[s])
                return instance.shortage_penalty * (d_val - iv) if iv < d_val else instance.leftover_cost * (iv - d_val)

            pen = np.array([spen(s, int(inv[s])) for s in range(S)], dtype=float)

            # N1: +/- delta
            for i in range(S):
                if surp[i] <= 0:
                    continue
                for j in range(S):
                    if i == j:
                        continue
                    cij = float(C_mat[i, j])
                    fij = float(F_mat[i, j])
                    for delta in steps:
                        for sign in (-1, 1):
                            d = sign * delta
                            if x[i, j, k] + d < 0 or out[i] + d > surp[i]:
                                continue
                            ni = int(inv[i] - d)
                            nj = int(inv[j] + d)
                            if ni < 0 or ni > cap[i] or nj < 0 or nj > cap[j]:
                                continue
                            old_rq = int(route_qty[i, j])
                            new_rq = old_rq + d
                            dfix = fij if (old_rq == 0 and new_rq > 0) else (-fij if (old_rq > 0 and new_rq == 0) else 0.0)
                            npi, npj = spen(i, ni), spen(j, nj)
                            diff = d * cij + dfix + (npi - pen[i]) + (npj - pen[j])
                            if diff < -1e-9:
                                x[i, j, k] += d
                                out[i] += d
                                inf[j] += d
                                inv[i], inv[j] = ni, nj
                                pen[i], pen[j] = npi, npj
                                route_qty[i, j] = new_rq
                                best_f += diff
                                improvements += 1
                                improved = True

            # N2: Swap Sender (có tính F_ij)
            for i in range(S):
                for j in range(S):
                    if i == j or x[i, j, k] <= 0:
                        continue
                    for ia in range(S):
                        if ia == i or ia == j or surp[ia] <= 0:
                            continue
                        rem_a = int(surp[ia] - out[ia])
                        if rem_a <= 0:
                            continue
                        max_d = min(int(x[i, j, k]), rem_a)
                        for d in sorted({min(max_d, s) for s in steps} | {max_d}, reverse=True):
                            if d <= 0 or x[i, j, k] < d:
                                continue
                            ni = int(inv[i] + d)
                            na = int(inv[ia] - d)
                            if ni > cap[i] or na < 0:
                                continue
                            dfix = 0.0
                            if route_qty[i, j] == d:
                                dfix -= float(F_mat[i, j])
                            if route_qty[ia, j] == 0:
                                dfix += float(F_mat[ia, j])
                            npi, npa = spen(i, ni), spen(ia, na)
                            diff = d * (float(C_mat[ia, j]) - float(C_mat[i, j])) + dfix + (npi - pen[i]) + (npa - pen[ia])
                            if diff < -1e-9:
                                x[i, j, k] -= d
                                x[ia, j, k] += d
                                out[i] -= d
                                out[ia] += d
                                inv[i], inv[ia] = ni, na
                                pen[i], pen[ia] = npi, npa
                                route_qty[i, j] -= d
                                route_qty[ia, j] += d
                                best_f += diff
                                improvements += 1
                                improved = True
                                break

            # N3: 2-Arc Cross-Swap (có tính F_ij)
            act = [(i, j) for i in range(S) for j in range(S) if i != j and x[i, j, k] > 0]
            for a in range(len(act)):
                i1, j1 = act[a]
                if x[i1, j1, k] <= 0:
                    continue
                for b in range(a + 1, len(act)):
                    i2, j2 = act[b]
                    if x[i2, j2, k] <= 0 or i1 == i2 or j1 == j2 or i1 == j2 or i2 == j1:
                        continue
                    d = int(min(x[i1, j1, k], x[i2, j2, k]))
                    if d <= 0:
                        continue
                    dfix = 0.0
                    if route_qty[i1, j1] == d:
                        dfix -= float(F_mat[i1, j1])
                    if route_qty[i2, j2] == d:
                        dfix -= float(F_mat[i2, j2])
                    if route_qty[i1, j2] == 0:
                        dfix += float(F_mat[i1, j2])
                    if route_qty[i2, j1] == 0:
                        dfix += float(F_mat[i2, j1])
                    dvar = d * ((float(C_mat[i1, j2]) + float(C_mat[i2, j1])) - (float(C_mat[i1, j1]) + float(C_mat[i2, j2])))
                    if dvar + dfix < -1e-9:
                        x[i1, j1, k] -= d
                        x[i2, j2, k] -= d
                        x[i1, j2, k] += d
                        x[i2, j1, k] += d
                        route_qty[i1, j1] -= d
                        route_qty[i2, j2] -= d
                        route_qty[i1, j2] += d
                        route_qty[i2, j1] += d
                        best_f += dvar + dfix
                        improvements += 1
                        improved = True

        # --- N4D: Đổi tập tuyến (Pairwise Hub Swap cho từng kho nhận j có >= 2 nguồn) ---
        route_qty = x.sum(axis=2)
        for j in range(S):
            senders_j = [i for i in range(S) if i != j and route_qty[i, j] > 0]
            if len(senders_j) < 2:
                continue
            for i_drop in senders_j:
                cand = x.copy()
                cand[i_drop, j, :] = 0
                fill_on_open_routes(cand)
                if is_feasible_all(cand):
                    fc = eval_obj(cand)
                    if fc < best_f - 1e-9:
                        x, best_f, improvements, improved = cand, fc, improvements + 1, True
                        break

        # --- N6: Chuyển nguồn gộp đa SKU (Joint Multi-SKU Cheaper-Sender Reroute) ---
        # Một SKU đơn lẻ không đủ bù phí cố định F_ij, nhưng gộp cả K SKU chuyển sang nguồn ia rẻ hơn
        # (thậm chí giải phóng nguồn ia từ tuyến đắt hơn ia -> j2 sang nguồn khác) sẽ giảm mạnh tổng chi phí!
        route_qty = x.sum(axis=2)
        for j in range(S):
            expensive_senders = [i for i in range(S) if i != j and route_qty[i, j] > 0]
            if not expensive_senders:
                continue
            for ia in range(S):
                if ia == j or instance.max_surplus_send[ia, :].sum() <= 0:
                    continue
                # Chỉ xét ia nếu rẻ hơn ít nhất 1 nguồn đang cấp cho j
                higher = [i for i in expensive_senders if i != ia and C_mat[ia, j] < C_mat[i, j] - 1e-9]
                if not higher:
                    continue
                higher.sort(key=lambda i: -C_mat[i, j])

                # Phương án 6A: Chuyển (hoặc mở mới) (ia -> j) bằng phần dư còn rảnh của ia trên cả K SKU
                cand = x.copy()
                moved = False
                for k in range(K):
                    rem_ia = int(instance.max_surplus_send[ia, k] - cand[ia, :, k].sum())
                    for i_exp in higher:
                        if rem_ia <= 0:
                            break
                        take = min(rem_ia, int(cand[i_exp, j, k]))
                        if take > 0:
                            cand[i_exp, j, k] -= take
                            cand[ia, j, k] += take
                            rem_ia -= take
                            moved = True
                if moved and is_feasible_all(cand):
                    f6a = eval_obj(cand)
                    if f6a < best_f - 1e-9:
                        x, best_f, improvements, improved = cand, f6a, improvements + 1, True
                        break

                # Phương án 6B: Hoán đổi chéo đa SKU — giải phóng 1 tuyến (ia -> j2) sang i_exp (i_exp -> j2)
                # để dồn toàn bộ nguồn rẻ ia vào j (triệt tiêu tuyến chéo đa SKU, bất kể ia -> j đã mở hay chưa!)
                ia_out_targets = [j2 for j2 in range(S) if j2 != ia and j2 != j and route_qty[ia, j2] > 0]
                swapped_6b = False
                for j2 in ia_out_targets:
                    for i_exp in higher:
                        if i_exp == j2:
                            continue
                        cand2 = x.copy()
                        # Đẩy toàn bộ hàng (ia -> j2) sang (i_exp -> j2) trước, rồi đẩy (i_exp -> j) sang (ia -> j)
                        cand2[i_exp, j2, :] += cand2[ia, j2, :]
                        cand2[ia, j2, :] = 0
                        for k in range(K):
                            rem_ia = int(instance.max_surplus_send[ia, k] - cand2[ia, :, k].sum())
                            take = min(max(0, rem_ia), int(cand2[i_exp, j, k]))
                            if take > 0:
                                cand2[i_exp, j, k] -= take
                                cand2[ia, j, k] += take
                        if is_feasible_all(cand2):
                            f6b = eval_obj(cand2)
                            if f6b < best_f - 1e-9:
                                x, best_f, improvements, improved, swapped_6b = cand2, f6b, improvements + 1, True, True
                                break
                    if swapped_6b:
                        break
                if swapped_6b:
                    break

        if not improved:
            break

    return x, eval_obj(x), improvements


def improve_transfers_local_search(
    start_transfers: np.ndarray,
    instance: ProblemInstance,
    max_rounds: int = 30,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Áp dụng Local Search lên toàn bộ phương án điều chuyển 3D (S × S × K)."""
    t0 = time.perf_counter()
    if instance.has_fixed_cost:
        improved, _, total_improvements = joint_multi_sku_local_search(
            start_transfers, instance, max_rounds=max_rounds
        )
    else:
        S, K = instance.n_stores, instance.n_items
        improved = np.zeros((S, S, K), dtype=int)
        total_improvements = 0
        for k in range(K):
            mat_k, _, n_imp = local_search_sku(
                start_mat=start_transfers[:, :, k],
                initial_inv_k=instance.initial_inventory[:, k],
                max_surplus_k=instance.max_surplus_send[:, k],
                capacity_k=instance.capacity[:, k],
                forecast_k=instance.forecast_demand[:, k],
                transfer_cost=instance.transfer_cost,
                shortage_penalty=instance.shortage_penalty,
                leftover_cost=instance.leftover_cost,
                max_rounds=max_rounds,
            )
            improved[:, :, k] = mat_k
            total_improvements += n_imp

    elapsed = time.perf_counter() - t0
    feasible, reasons = check_feasible(improved, instance)
    if not feasible:
        raise RuntimeError(f"Local Search tạo nghiệm không khả thi: {reasons}")

    eval_res = compute_objective_from_demand(improved, instance, instance.forecast_demand)
    return improved, {
        "runtime_sec": elapsed,
        "feasible": feasible,
        "n_improvements": total_improvements,
        "forecast_objective": eval_res["total_cost"],
        "active_routes": eval_res["active_routes"],
    }


def solve_kla_ls(
    instance: ProblemInstance,
    pop_size: int = 15,
    max_iter: int = 35,
    seed: int = 42,
    ls_every: int = 10,
    ls_max_rounds: int = 25,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Thuật toán lai Memetic KLA–LS (Kirchhoff's Law Algorithm + Local Search):
    - Dùng CHUNG quần thể khởi tạo, seed, pop_size và max_iter với KLA thuần.
    - Sau mỗi `ls_every` vòng lặp và ở vòng cuối cùng, gọi Local Search tinh chỉnh nghiệm
      tốt nhất hiện tại và phản hồi ngược lại vào quần thể KLA.
    """
    t0 = time.perf_counter()
    S, K = instance.n_stores, instance.n_items
    pairs = _off_diagonal_indices(S)
    total_ls_improvements = 0

    if instance.has_fixed_cost:
        lb, ub, init_pop = build_coupled_bounds_and_sparse_init(instance, pairs, pop_size, seed)

        def obj_coupled(vec: np.ndarray) -> float:
            x3d = decode_3d_coupled(vec, instance, pairs)
            return float(compute_objective_from_demand(x3d, instance, instance.forecast_demand)["total_cost"])

        ls_counter = [0]

        def ls_hook_coupled(
            it: int, best_vec: np.ndarray, best_f: float, _rng: np.random.Generator
        ) -> Tuple[np.ndarray, float]:
            if (it % ls_every != 0) and (it != max_iter):
                return best_vec, best_f
            x3d = decode_3d_coupled(best_vec, instance, pairs)
            imp_x, imp_f, n_imp = joint_multi_sku_local_search(
                x3d, instance, max_rounds=ls_max_rounds
            )
            ls_counter[0] += n_imp
            if imp_f < best_f - 1e-9:
                return encode_3d_coupled(imp_x, pairs), imp_f
            return best_vec, best_f

        best_vec, _, hist_all = kla_optimize_continuous(
            objective_fn=obj_coupled,
            lb=lb,
            ub=ub,
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            init_solutions=init_pop,
            post_iter_hook=ls_hook_coupled,
        )
        transfers = decode_3d_coupled(best_vec, instance, pairs)
        total_history = np.asarray(hist_all, dtype=float)
        total_ls_improvements = ls_counter[0]
    else:
        transfers = np.zeros((S, S, K), dtype=int)
        total_history = np.zeros(max_iter + 1, dtype=float)

        for k in range(K):
            lb, ub = build_sku_bounds(instance, k, pairs)
            init_k = instance.initial_inventory[:, k]
            surp_k = instance.max_surplus_send[:, k]
            cap_k = instance.capacity[:, k]
            fore_k = instance.forecast_demand[:, k]

            def obj_k(vec: np.ndarray) -> float:
                mat = decode_vector_to_sku_matrix(
                    vec, S, pairs, init_k, surp_k, cap_k, instance.transfer_cost
                )
                return evaluate_sku_objective(
                    mat, init_k, fore_k, instance.transfer_cost,
                    instance.shortage_penalty, instance.leftover_cost,
                )

            ls_counter = [0]

            def ls_hook(it: int, best_vec: np.ndarray, best_f: float, _rng: np.random.Generator) -> Tuple[np.ndarray, float]:
                if (it % ls_every != 0) and (it != max_iter):
                    return best_vec, best_f
                cur_mat = decode_vector_to_sku_matrix(
                    best_vec, S, pairs, init_k, surp_k, cap_k, instance.transfer_cost
                )
                imp_mat, imp_f, n_imp = local_search_sku(
                    start_mat=cur_mat,
                    initial_inv_k=init_k,
                    max_surplus_k=surp_k,
                    capacity_k=cap_k,
                    forecast_k=fore_k,
                    transfer_cost=instance.transfer_cost,
                    shortage_penalty=instance.shortage_penalty,
                    leftover_cost=instance.leftover_cost,
                    max_rounds=ls_max_rounds,
                )
                ls_counter[0] += n_imp
                if imp_f < best_f:
                    return encode_sku_matrix_to_vector(imp_mat, pairs), imp_f
                return best_vec, best_f

            init_pop = [np.zeros(len(pairs), dtype=float)]
            best_vec, _, hist_k = kla_optimize_continuous(
                objective_fn=obj_k,
                lb=lb,
                ub=ub,
                pop_size=pop_size,
                max_iter=max_iter,
                seed=seed * 100 + k,
                init_solutions=init_pop,
                post_iter_hook=ls_hook,
            )
            transfers[:, :, k] = decode_vector_to_sku_matrix(
                best_vec, S, pairs, init_k, surp_k, cap_k, instance.transfer_cost
            )
            total_history += np.asarray(hist_k, dtype=float)
            total_ls_improvements += ls_counter[0]

    elapsed = time.perf_counter() - t0
    feasible, reasons = check_feasible(transfers, instance)
    if not feasible:
        raise RuntimeError(f"KLA-LS tạo nghiệm không khả thi: {reasons}")

    forecast_eval = compute_objective_from_demand(transfers, instance, instance.forecast_demand)
    info = {
        "method": "KLA-LS",
        "seed": seed,
        "pop_size": pop_size,
        "max_iter": max_iter,
        "ls_every": ls_every,
        "ls_improvements": total_ls_improvements,
        "runtime_sec": elapsed,
        "feasible": feasible,
        "forecast_objective": forecast_eval["total_cost"],
        "active_routes": forecast_eval["active_routes"],
        "convergence_history": total_history.tolist(),
    }
    return transfers, info
