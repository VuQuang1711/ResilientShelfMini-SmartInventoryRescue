# Kịch bản Video Sơ khảo (~4 phút 15 giây < 5 phút) & Bộ 7 câu hỏi Q&A (Cập nhật `run_10`)

**Đội thi:** Team Chuyển Kho — HUIT Data Science Challenge 2026  
*Mọi số liệu dưới đây trích xuất trực tiếp từ `results/eda_report.md`, `results/logs/run_10.md`, `src/verify_optimality_milp.py` và `results/sensitivity_objective.csv`.*

---

## Phần 1: Kịch bản Video giới thiệu giải pháp (Tổng ~4 phút 15 giây)

### `[00:00 – 00:35 | 35 giây]` Vấn đề & Người dùng
- Giới thiệu đội **Team Chuyển Kho** (`15DHKHDL03`) và tên đề tài.
- Nêu nghịch lý bán lẻ đa cửa hàng: cùng một mặt hàng nhưng cửa hàng `CA_1`, `TX_1`, `WI_1` thiếu hàng trầm trọng trong khi các kho trung tâm `CA_2`, `CA_3`, `TX_2`, `WI_3` lại dư hàng vượt ngưỡng an toàn.
- Nhấn mạnh bản chất **NP-hard**: mỗi lần gọi xe tải từ kho $i \to j$ phát sinh **phí mở chuyến cố định $F_{ij}$** (`180 USD` nội bang, `400 USD` liên bang) dùng chung cho tất cả **6 SKU** — nếu giải tham lam từng sản phẩm sẽ mở thừa chuyến xe nhỏ lẻ gây lỗ.

### `[00:35 – 01:25 | 50 giây]` Dữ liệu & EDA *(hiển thị `eda_01.png`, `eda_02.png`, `eda_03.png`)*
- **Nguồn dữ liệu thật:** Kaggle M5 Forecasting – Accuracy (`sales_train_validation.csv`).
- **Phạm vi thực nghiệm (`10 × 6`):** Toàn bộ **10 cửa hàng** thuộc 3 bang (`CA_1..4`, `TX_1..3`, `WI_1..3`) × **06 sản phẩm thực phẩm bán chạy** (`FOODS_3_090, 586, 252, 587, 555, 120`) × **49 ngày cuối** (`d_1865..d_1913`), tổng **2.940 quan sát sạch**, `0` giá trị thiếu, `0` giá trị âm, giữ nguyên `117` ngày bằng `0` (`3,98%`).
- **Tách cứng 42/7 chống rò rỉ dữ liệu:** 42 ngày đầu (`82.293` đơn vị) làm lịch sử EDA & dự báo `MA7` (`MAE = 25,98 < 33,20` của `lag 2w`); 7 ngày cuối khóa kín trong `demand_actual_test.csv` chỉ dùng chấm điểm ngoài mẫu.
- **Công bố trung thực (Điều 8):** M5 là doanh số (*censored demand*), nên tồn đầu kỳ đa vùng (`50%–160%`), ngưỡng an toàn (`100%`), sức chứa (`200%`), cước vận chuyển (`1,0–2,5 $` nội bang, `3,6–5,55 $` liên bang) và phí mở chuyến (`180 / 400 $`) được mô phỏng minh bạch trong `docs/assumptions.md`.

### `[01:25 – 02:30 | 65 giây]` Phương pháp & Thuật toán `KLA–LS` *(hiển thị `convergence_kla.png`)*
- **Mô hình toán NP-hard:** `540` biến số lượng nguyên $x_{ijk} \ge 0$ + `90` biến nhị phân mở chuyến $y_{ij} \in \{0, 1\}$, hàm mục tiêu thống nhất:
  $$F(X) = \sum_{i \neq j} F_{ij}\,y_{ij} + \sum_{i,j,k} c_{ij}\,x_{ijk} + 10 \cdot \text{Shortage}(X) + 0{,}5 \cdot \text{Leftover}(X)$$
  với tỷ số tới hạn Newsvendor $p/(p+h) = 95{,}24\%$ và **5 ràng buộc cứng**.
- **Đối chứng 4 phương pháp:** `No Transfer`, `Greedy`, `KLA` thuần (*Ghasemi et al., AI Review 2025*) và `KLA–LS` đề xuất (`pop=15, iter=35, ls_every=10, 5 seeds`).
- **3 đóng góp kỹ thuật cốt lõi:** (1) Mã hóa **Route-Gate** (`90` cổng $g_{ij} \in [0, 1]$, ngưỡng `0,5` ngăn bùng nổ tuyến) + `540` biến lưu lượng; (2) **Repair 4 bước** ép khả thi `100%`; (3) **Local Search đa SKU (`N1–N6`)** với cơ chế **đóng tuyến lỗ** (`WI_3 → WI_1` 4 gói) và **gộp xe đa SKU** (`CA_2 → CA_4` 20 gói dồn sang `CA_3 → CA_4`), phản hồi Memetic vào quần thể.

### `[02:30 – 03:45 | 75 giây]` Kết quả thực nghiệm `run_10` & Demo Streamlit trực tiếp
- Hiển thị `compare_cost.png`, `compare_service.png` và `sensitivity_objective.png`:
  - **`NORMAL`:** Chi phí giảm `22.016,5 → 11.129,7 USD` (`-49,4%`), Fill Rate tăng `86,05% → 95,96%`, thắng Greedy `-573,6 USD` (`-4,90%`, `5` vs `7` chuyến), thắng KLA thuần `-6,87%`.
  - **`FLASH_SALE (+30%)`:** Chi phí giảm `26.936,5 → 12.302,0 USD` (`-54,3%`), Fill Rate tăng `83,09% → 95,81%`, thắng Greedy `-262,4 USD` (`-2,09%`, `6` vs `7` chuyến).
  - **`SURGE (+50%)`:** Chi phí giảm `30.216,5 → 13.186,2 USD` (`-56,4%`), Fill Rate tăng `81,22% → 95,73%`, thắng Greedy `-262,4 USD` (`-1,95%`, `7` vs `8` chuyến).
  - **Kiểm chứng 3 tầng:** `5/5` Unit Tests PASS; `15/15` lượt đạt **`0,00%` Exact MILP** (`Std = 0,0 $`, tốc độ `0,29–0,40s`, trong khi Greedy lệch `+2,72%..+6,14%`); quét độ nhạy 9 chế độ `(p, h)` & 5 cấu hình siêu tham số đạt `100%` `0,00%` MILP gap.
- Mở trực tiếp app Streamlit (`py -m streamlit run app/app.py`, chạy **100% offline**):
  - Chọn `NORMAL` (5 chuyến tối ưu) → chuyển `SURGE` (tự động mở thêm 2 chuyến cứu viện `TX_3`, `WI_3`).
  - Bật chế độ **"Chạy tối ưu trực tiếp (Live)"**, đổi seed sang `99` → chạy thật trong `~0,3–0,4 giây` ra ngay `13.186,2 USD`, khả thi `100%`.

### `[03:45 – 04:15 | 30 giây]` Kết luận, Giới hạn & Lộ trình Chung kết
- Nhìn nhận thẳng các giới hạn bản Sơ khảo: bài toán 1 kỳ (`lead time = 0`), chưa có ràng buộc tải trọng xe chung $Q_{ij}$, dữ liệu M5 là doanh số (*censored demand*) và `MA7` chưa khai thác `calendar.csv` / `sell_prices.csv`.
- **Hướng phát triển Vòng Chung kết:** Đa kỳ cuốn chiếu (*Rolling Horizon*, `lead time > 0`), ràng buộc tải trọng xe $Q_{ij}$ & hàng cận hạn FEFO, dự báo phân vị LightGBM gắn giá bán `sell_prices.csv`, và mở rộng quy mô `50–100` cửa hàng (`20–30` seeds, kiểm định Wilcoxon/Friedman).
- Khẳng định tuân thủ Điều 8 & Điều 11 (minh bạch nguồn dữ liệu, bản quyền BSD 3-Clause, vai trò AI) và công khai toàn bộ mã nguồn trên GitHub.

---

## Phần 2: 7 Câu hỏi Phản biện Trọng tâm & Gợi ý Trả lời ngắn

1. **Dữ liệu thật lấy từ đâu và phần nào là mô phỏng?**
   > Doanh số thật 100% lấy từ **Kaggle M5 Forecasting – Accuracy** (`10` cửa hàng 3 bang `CA/TX/WI` × `6` SKU × `49` ngày = `2.940` quan sát). Tồn kho đầu kỳ (`50%–160%`), ngưỡng an toàn (`100%`), sức chứa (`200%`), cước biến đổi (`1,0–5,55 $/đv`) và phí mở chuyến cố định (`180/400 $`) là dữ liệu mô phỏng công bố minh bạch trong `docs/assumptions.md`.

2. **Làm sao đảm bảo tuyệt đối không rò rỉ dữ liệu (data leakage)?**
   > 49 ngày được tách cứng theo trục thời gian: 42 ngày đầu dùng để tính dự báo `MA7` và dựng tồn kho đầu kỳ; 7 ngày cuối khóa riêng trong `demand_actual_test.csv`. Toàn bộ thuật toán tối ưu chỉ nhìn `demand_forecast.csv`, sau đó mới đưa lệnh chuyển vào mô phỏng trên 7 ngày thực tế.

3. **Vì sao Greedy bị thua `KLA–LS` trên bài toán NP-hard?**
   > Greedy xếp tuyến theo cước lẻ $c_{ij}$ và giải tách từng SKU nên không thấy phí mở chuyến $F_{ij} = 180\text{ USD}$. Ở `NORMAL`, Greedy mở thừa 2 chuyến lỗ/nhỏ lẻ (`CA_2 → CA_4` 20 đv và `WI_3 → WI_1` 4 đv), tốn 7 chuyến (`11.703,3 $`); còn `KLA–LS` gộp `CA_2 → CA_4` vào xe đã mở `CA_3 → CA_4` và hủy chuyến lỗ 4 gói, chỉ dùng 5 chuyến (`11.129,7 $`, tiết kiệm thêm `573,6 $`).

4. **Mã hóa Route-Gate (`g_ij`) là gì và tại sao chọn ngưỡng `0,5`?**
   > Mỗi tuyến $i \to j$ có thêm 1 cổng liên tục $g_{ij} \in [0, 1]$ điều khiển chung cả 6 SKU: $g_{ij} \le 0{,}5$ ép cả 6 SKU bằng `0` (đóng tuyến, không mất $F_{ij}$), $g_{ij} > 0{,}5$ mới mở tuyến. Nhờ lớp đệm `[0; 0,5]`, khi KLA tổ hợp 4 cá thể thưa sẽ không bị bùng nổ tuyến mở, giúp đường hội tụ `KLA` thuần giảm mượt và tốc độ chạy nhanh gấp đôi (`0,29–0,40s`).

5. **Tại sao chọn $p = 10\text{ USD}$, $h = 0{,}5\text{ USD}$? Đổi tham số thì sao?**
   > Tỷ số tới hạn **Newsvendor** $p/(p+h) = 10/10{,}5 = 95{,}24\%$ khớp chuẩn mục tiêu Fill Rate `95%` ngành FMCG, và ngưỡng hoàn vốn $p+h = 10{,}5\text{ \$}$ ưu tiên chuyển nội bang. Quét độ nhạy 9 chế độ trong `src/sensitivity_analysis.py` chứng minh hệ thống phản ứng theo bậc thang hợp lý, bão hòa ổn định từ $p \ge 5\text{ \$}$ và đạt `0,00%` Exact MILP trên cả 9 chế độ.

6. **MILP đã giải ra `0,00%` thì cần `KLA–LS` làm gì?**
   > Ở quy mô Sơ khảo (`10×6`), `Exact MILP` đóng vai trò **thước đo vàng** để chứng minh `KLA–LS` đạt `0,00%` sai số tối ưu (`15/15` lượt). Khi mở rộng lên `50–100` cửa hàng đa kỳ hoặc bổ sung hàm mục tiêu phi tuyến (chiết khấu bậc thang, rủi ro CVaR, hạn dùng FEFO), MILP sẽ bùng nổ thời gian theo hàm mũ còn `KLA–LS` vẫn chạy linh hoạt trong ngân sách thời gian cố định.

7. **Giới hạn hiện tại và hướng phát triển Vòng Chung kết?**
   > Bản Sơ khảo mới xét 1 kỳ (`lead time = 0`), chưa có tải trọng xe chung $Q_{ij}$, dùng `MA7` trên doanh số (*censored demand*). Vòng Chung kết sẽ nâng lên đa kỳ cuốn chiếu (*Rolling Horizon*, `lead time > 0`), tải trọng xe $Q_{ij}$ & FEFO, dự báo phân vị LightGBM gắn `sell_prices.csv` và kiểm chứng quy mô lớn `50–100` kho.
