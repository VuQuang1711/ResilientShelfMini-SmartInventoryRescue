# Data Dictionary — Team Chuyển Kho (HUIT Data Science Challenge 2026)

> **Lưu ý quan trọng về bản chất dữ liệu (Điều 8 — Minh bạch học thuật):**
> - Bộ dữ liệu gốc **Kaggle M5 Forecasting – Accuracy** (`sales_train_validation.csv`) là **dữ liệu doanh số bán lẻ** (*unit sales*), **không phải** dữ liệu tồn kho thực tế.
> - Nhóm sử dụng lịch sử doanh số làm đại diện gần đúng cho nhu cầu khách hàng (*demand proxy*). Do doanh số quan sát có thể bị chặn dưới khi cửa hàng hết hàng (*censored demand*), đây được công bố rõ là một giới hạn nghiên cứu của mô hình.
> - Các thông số tồn kho đầu kỳ, ngưỡng tồn an toàn, sức chứa cửa hàng, cước vận chuyển và phí mở chuyến cố định $F_{ij}$ là **dữ liệu mô phỏng** theo quy tắc minh bạch (xem `docs/assumptions.md`).

---

## 1. `data/raw/sales_train_validation.csv` *(Dữ liệu thật từ Kaggle M5 — không đẩy lên Git)*
- `id`: Mã định danh duy nhất của chuỗi (`item_id + store_id + validation`).
- `item_id`: Mã sản phẩm (SKU), ví dụ `FOODS_3_090`.
- `dept_id`: Mã nhóm hàng (department).
- `cat_id`: Mã ngành hàng (`HOBBIES`, `HOUSEHOLD`, `FOODS`).
- `store_id`: Mã cửa hàng (`CA_1..CA_4`, `TX_1..TX_3`, `WI_1..WI_3`).
- `state_id`: Mã bang (`CA`, `TX`, `WI`).
- `d_1..d_1913`: Số lượng đơn vị sản phẩm bán ra (`sales`, số nguyên `>= 0`) theo từng ngày.

---

## 2. `data/m5_selected.csv` *(Dữ liệu thật sau khi lọc phạm vi `10 × 6`)*
- **Số dòng:** **60 chuỗi** (**10 cửa hàng** thuộc 3 bang `CA_1..CA_4`, `TX_1..TX_3`, `WI_1..WI_3` × **06 sản phẩm bán chạy nhất** có tổng bán > 0 tại cả 10 cửa hàng trong 49 ngày cuối: `FOODS_3_090`, `FOODS_3_586`, `FOODS_3_252`, `FOODS_3_587`, `FOODS_3_555`, `FOODS_3_120`).
- **Tổng quan sát:** `60 chuỗi × 49 ngày = 2.940 quan sát` (`0 NaN`, `0` giá trị âm, giữ nguyên `117` ngày doanh số bằng `0`).
- `item_id`: Mã sản phẩm (06 SKU được chọn).
- `store_id`: Mã cửa hàng trong 10 kho thuộc 3 bang `CA`, `TX`, `WI`.
- `d_1865..d_1913` (49 cột ngày cuối):
  - **42 ngày đầu (`d_1865..d_1906`):** Tập lịch sử (`82.293` đơn vị) dùng cho EDA và dự báo.
  - **07 ngày cuối (`d_1907..d_1913`):** Tập kiểm tra (*test*) khóa kín, không đưa vào bước tối ưu.

---

## 3. `data/demand_forecast.csv` *(Dự báo từ lịch sử — KHÔNG dùng tập test)*
- `item_id`: Mã sản phẩm.
- `store_id`: Mã cửa hàng.
- `daily_mean_last7_hist`: Trung bình doanh số/ngày trong 7 ngày lịch sử cuối (`d_1900..d_1906`).
- `forecast_7d`: Dự báo tổng nhu cầu 7 ngày = `7 × daily_mean_last7_hist` (`MAE = 25.98 đơn vị`).
- `seasonal_naive_7d`: Dự báo đối chứng 7 ngày tuần liền trước đó (`lag 2w`, `d_1893..d_1899`, `MAE = 33.20 đơn vị`) dùng làm mốc so sánh trong EDA.

---

## 4. `data/demand_actual_test.csv` *(Tập kiểm tra 7 ngày — Giữ riêng)*
- `item_id`: Mã sản phẩm.
- `store_id`: Mã cửa hàng.
- `d_1907..d_1913` (7 ngày cuối): Doanh số thực quan sát được từng ngày trong kỳ test.
- `actual_7d`: Tổng doanh số thực quan sát được trong 7 ngày kiểm tra.

---

## 5. `data/inventory_scenario.csv` *(Dữ liệu tồn kho & sức chứa MÔ PHỎNG)*
- `item_id`: Mã sản phẩm.
- `store_id`: Mã cửa hàng.
- `forecast_7d`: Tổng nhu cầu dự báo 7 ngày (từ `demand_forecast.csv`).
- `initial_inventory`: Tồn kho đầu kỳ giả lập (làm tròn nguyên theo vai trò vùng):
  - Kho thiếu nặng: `CA_1` (`50%`), `WI_1` (`50%`), `TX_1` (`55%`), `CA_4` (`80%`).
  - Kho dư nhẹ: `TX_3` (`115%`).
  - Kho trung tâm dư hàng: `CA_2` (`155%`), `WI_2` (`155%`), `CA_3` (`160%`), `TX_2` (`160%`), `WI_3` (`160%`).
- `safety_target`: Ngưỡng tồn kho an toàn mục tiêu = `round(100% × forecast_7d)`.
- `max_surplus_send`: Lượng hàng dư tối đa được phép xuất đi = `max(0, initial_inventory - safety_target)`.
- `capacity`: Sức chứa tối đa = `max(ceil(200% × forecast_7d), initial_inventory)`.

---

## 6. `data/transfer_cost.csv` *(Ma trận chi phí điều chuyển 10×10 MÔ PHỎNG)*
- `from_store`: Cửa hàng gửi (10 cửa hàng `CA_1..4`, `TX_1..3`, `WI_1..3`).
- `to_store`: Cửa hàng nhận (10 cửa hàng).
- `unit_cost_usd`: Cước vận chuyển biến đổi (USD/đơn vị), đối xứng, đường chéo = `0`:
  - Nội bang: `1.0 – 2.5 USD/đơn vị`.
  - Liên bang: `3.6 – 5.55 USD/đơn vị`.
- `fixed_cost_usd`: **Phí mở chuyến xe cố định $F_{ij}$** dùng chung cho cả 6 SKU trên tuyến $i \to j$ (trả 1 lần khi $\sum_k x_{ijk} > 0$, đường chéo = `0`):
  - Nội bang: **`180.0 USD/chuyến`**.
  - Liên bang: **`400.0 USD/chuyến`**.

---

## 7. `data/scenarios.csv` *(Định nghĩa 3 kịch bản nhu cầu)*
- `scenario`: Tên kịch bản (`NORMAL`, `FLASH_SALE`, `SURGE`).
- `item_id`: Mã sản phẩm áp dụng hệ số nhân (`ALL` cho `NORMAL`; 2 SKU chủ lực `FOODS_3_090` và `FOODS_3_586` cho `FLASH_SALE` và `SURGE`).
- `store_id`: Mã cửa hàng áp dụng hệ số nhân (`ALL` cho `NORMAL`; 3 cửa hàng trọng điểm 3 bang `CA_1`, `TX_1`, `WI_1` cho `FLASH_SALE` và `SURGE`).
- `multiplier`: Hệ số nhân nhu cầu (`1.0` cho `NORMAL`; `1.3` cho `FLASH_SALE +30%`; `1.5` cho `SURGE +50%`).
- `description`: Mô tả ngắn ý nghĩa kịch bản.
