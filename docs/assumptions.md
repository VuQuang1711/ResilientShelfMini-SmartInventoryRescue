# Công bố các Giả định và Quy tắc Mô phỏng (Assumptions)

**Đội thi:** Team Chuyển Kho — HUIT Data Science Challenge 2026 (Vòng Sơ Khảo)

---

## 1. Phân biệt dữ liệu thật và dữ liệu mô phỏng
- **Dữ liệu THẬT:** Chuỗi doanh số bán lẻ hàng ngày của toàn bộ **10 cửa hàng thuộc 3 bang** (`CA_1..CA_4`, `TX_1..TX_3`, `WI_1..WI_3`) và **06 sản phẩm bán chạy nhất** trong 49 ngày cuối (**2.940 quan sát**, không gian **540 biến quyết định** điều chuyển) từ bộ dữ liệu công khai **Kaggle M5 Forecasting – Accuracy** (`sales_train_validation.csv`).
- **Dữ liệu MÔ PHỎNG** (vì bộ M5 không công bố tồn kho, sức chứa hay cước vận chuyển):
  - Tồn kho đầu kỳ (`initial_inventory`)
  - Ngưỡng tồn kho an toàn (`safety_target`)
  - Sức chứa lưu kho (`capacity`)
  - Chi phí điều chuyển đơn vị (`unit_cost_usd`)
  - Hệ số phạt thiếu hàng và chi phí tồn dư (`shortage_penalty`, `leftover_cost`)

---

## 2. Giả định vận hành phiên bản sơ khảo (MVP)
- **Quyết định một kỳ (Single-period transfer):** Toàn bộ lệnh điều chuyển được thực hiện **ngay trước ngày đầu tiên** của chu kỳ 7 ngày.
- **Độ trễ vận chuyển (Lead time):** Giả định bằng `0` (hàng chuyển đến ngay đầu kỳ). Báo cáo không khẳng định đã xét độ trễ giao hàng ở vòng sơ khảo; yếu tố độ trễ và điều chuyển nhiều kỳ được xác định là hướng phát triển cho vòng sau.
- **Đại diện nhu cầu (Demand proxy):** Dùng doanh số quan sát trong M5 làm đại diện gần đúng cho nhu cầu. Doanh số thực tế có thể nhỏ hơn nhu cầu khi cửa hàng hết hàng (*censored demand*).
- **Bảo toàn dữ liệu gốc:** Không xóa ngày có doanh số bằng `0`; không sửa doanh số `0` thành số dương.

---

## 3. Quy tắc chống rò rỉ dữ liệu (No Data Leakage)
- 49 ngày cuối được chia cố định:
  - **42 ngày đầu:** Tập lịch sử (dùng cho EDA, tính dự báo $\hat{D}$ và sinh kịch bản).
  - **07 ngày cuối:** Tập kiểm tra (`demand_actual_test.csv`), tách biệt hoàn toàn khỏi quá trình tối ưu.
- Dự báo tổng nhu cầu 7 ngày chỉ dùng 7 ngày lịch sử ngay trước kỳ kiểm tra:
  $$\hat{D}_{ik} = 7 \times \text{mean}(\text{sales trong 7 ngày lịch sử cuối của cửa hàng } i, \text{ SKU } k)$$
- Mọi thuật toán (`Greedy`, `KLA`, `KLA–LS`) chỉ tối ưu trên nhu cầu dự báo $\hat{D}$ (có nhân hệ số kịch bản), **không** nhìn thấy doanh số thực 7 ngày kiểm tra.
- Đánh giá cuối cùng (`Total Cost`, `Unmet Demand`, `Fill Rate`) được tính lại trên doanh số thực 7 ngày kiểm tra đã giữ riêng.

---

## 4. Quy tắc tạo kịch bản tồn kho, sức chứa và chi phí
- **Tồn kho đầu kỳ đa vùng** (làm tròn về số nguyên từ $\hat{D}$):
  - Nhóm cửa hàng thiếu hàng rõ rệt: `CA_1` (`50%`), `WI_1` (`50%`), `TX_1` (`55%`), `CA_4` (`80%`).
  - Nhóm cửa hàng cân bằng / dư nhẹ: `TX_3` (`115%`).
  - Nhóm kho trung tâm dư hàng: `CA_2` (`155%`), `WI_2` (`155%`), `CA_3` (`160%`), `TX_2` (`160%`), `WI_3` (`160%`).
- **Tồn kho mục tiêu an toàn tại cửa hàng gửi:**
  - `safety_target = round(1.00 * D_hat)`
  - Chỉ cho phép xuất phần hàng vượt ngưỡng an toàn: `max_surplus_send = max(0, initial_inventory - safety_target)`
- **Sức chứa tối đa mỗi cửa hàng – sản phẩm:**
  - `capacity = max(ceil(2.00 * D_hat), initial_inventory)`
- **Ma trận chi phí điều chuyển 10×10 đối xứng, đường chéo bằng 0 (USD/đơn vị):**
  - **Nội bang (cước thấp `1.0 – 2.5 USD/đv`):** `CA_2↔CA_3: 1.0`, `TX_2↔TX_3 / WI_2↔WI_3: 1.2`, `WI_1↔WI_2: 1.3`, `TX_1↔TX_2: 1.4`, `CA_1↔CA_2: 1.5`, `WI_1↔WI_3: 1.9`, `CA_1↔CA_3 / CA_2↔CA_4 / TX_1↔TX_3: 2.0`, `CA_3↔CA_4: 2.2`, `CA_1↔CA_4: 2.5`.
  - **Liên bang (cước cao `3.6 – 5.55 USD/đv`):** `CA↔TX` (`3.60 – 4.35 USD/đv`), `TX↔WI` (`4.20 – 4.65 USD/đv`), `CA↔WI` (`4.80 – 5.55 USD/đv`), phản ánh khoảng cách địa lý xa giữa 3 bang.
  - **Phí mở chuyến xe cố định $F_{ij}$ dùng chung cho cả 6 SKU trên tuyến $i \to j$ (NP-hard Fixed-Charge Multi-SKU):**
    - Chuyến nội bang (`CA↔CA`, `TX↔TX`, `WI↔WI`): **`180.0 USD / chuyến`**.
    - Chuyến liên bang (`CA↔TX`, `TX↔WI`, `CA↔WI`): **`400.0 USD / chuyến`**.
    - Biến nhị phân kích hoạt chuyến: $y_{ij} = \mathbb{I}\!\left(\sum_{k=1}^{6} x_{ijk} > 0\right) \in \{0, 1\}$.
- **Ba kịch bản nhu cầu:**
  - `NORMAL`: Nhu cầu gốc (hệ số `1.0` toàn mạng lưới 10 cửa hàng × 6 SKU).
  - `FLASH_SALE`: Tăng `+30%` (hệ số `1.3`) cục bộ tại 3 cửa hàng trọng điểm 3 bang (`CA_1`, `TX_1`, `WI_1`) cho 2 SKU chủ lực (`FOODS_3_090`, `FOODS_3_586`).
  - `SURGE`: Tăng `+50%` (hệ số `1.5`) đột biến tại `CA_1`, `TX_1`, `WI_1` cho 2 SKU chủ lực (`FOODS_3_090`, `FOODS_3_586`).

---

## 5. Hàm mục tiêu và chỉ số đánh giá dùng chung
- **Biến quyết định:** $x_{ijk} \in \mathbb{Z}_{\ge 0}$ (số đơn vị SKU $k$ chuyển từ cửa hàng $i$ sang cửa hàng $j$).
- **Tồn kho sau điều chuyển tại đầu kỳ:**
  $$I_{ik,\text{after}} = I_{ik,\text{before}} + \sum_j x_{jik} - \sum_j x_{ijk}$$
- **Hàm mục tiêu NP-hard thống nhất cho mọi thuật toán (đơn vị: USD):**
  $$F(X) = \sum_{i \neq j} F_{ij}\, y_{ij} + \sum_{i,j,k} c_{ij}\, x_{ijk} + 10.0 \times \text{Shortage}(X) + 0.5 \times \text{Leftover}(X)$$
  Trong đó:
  - $\sum_{i \neq j} F_{ij}\, y_{ij}$: Tổng phí mở chuyến xe cố định (ràng buộc chéo tất cả 6 SKU, biến bài toán thành **NP-hard**).
  - $\sum_{i,j,k} c_{ij}\, x_{ijk}$: Tổng cước điều chuyển biến đổi theo đơn vị.
  - `10.0 USD/đv`: Chi phí phạt giả định cho mỗi đơn vị hàng bị thiếu (`unmet demand`).
  - `0.5 USD/đv`: Chi phí lưu kho/tồn dư giả định cho mỗi đơn vị tồn cuối kỳ 7 ngày.
- **Tỷ lệ đáp ứng nhu cầu (Fill Rate):**
  $$\text{FillRate} = 100 \times \frac{\text{TotalDemand} - \text{UnmetDemand}}{\text{TotalDemand}}\ (\%) $$
  Khi `TotalDemand = 0`: ghi `"N/A (không xác định)"`, không tự động gán `100%`.

---

## 6. Cấu hình thử nghiệm thuật toán KLA và KLA–LS
- **Thuật toán gốc tham khảo:** Kirchhoff's Law Algorithm (Ghasemi et al., 2025, *Artificial Intelligence Review*, 58, 325, DOI: `10.1007/s10462-025-11289-5`).
- **Cấu hình thử nghiệm sơ khảo:** `pop_size = 15`, `max_iter = 35`, chạy lặp 5 seeds (`42, 43, 44, 45, 46`) để đánh giá tính ổn định sơ bộ. Đây là cấu hình thử nghiệm cho bản MVP, không khẳng định là siêu tham số tối ưu toàn cục.
- **Mã hóa liên kết cổng mở tuyến (Route-Gate, `run_10`):** Trong chế độ NP-hard có $F_{ij} > 0$, mỗi cá thể KLA được mã hóa bằng `90` biến cổng tuyến liên tục $g_{ij} \in [0, 1]$ (ngưỡng mở tuyến `0.5`: $g_{ij} \le 0.5$ đóng hoàn toàn cả 6 SKU trên tuyến $i \to j$, $g_{ij} > 0.5$ mở tuyến nạp hàng) kết hợp `540` biến lưu lượng $x_{ijk}$ (tổng `630` chiều), ngăn hiện tượng bùng nổ số tuyến khi tổ hợp 4 cá thể thưa.
- `KLA` (thuần) và `KLA–LS` (lai Local Search liên kết đa SKU gồm 5 nhóm lân cận rời rạc: đa bước `±50..±1`, Đổi kho gửi, Hoán đổi chéo 2 tuyến `2-Arc Cross-Swap`, **Gộp tuyến & Đóng chuyến đa SKU**, và **Mở chuyến gộp đa SKU**) dùng chung quần thể khởi tạo thưa theo tuyến và được đánh giá tách biệt.
