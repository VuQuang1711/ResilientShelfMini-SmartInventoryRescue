# Team Chuyển Kho — HUIT Data Science Challenge 2026

**Đề tài:** Tối ưu điều chuyển tồn kho đa cửa hàng dưới nhu cầu bất định bằng thuật toán lai **Kirchhoff's Law Algorithm và Tìm kiếm cục bộ (`KLA–LS`)** — Mô hình tổ hợp **NP-hard** có phí mở chuyến cố định $F_{ij}$ dùng chung đa SKU.

**Đội thi (`15DHKHDL03`):** Võ Tấn Đạt *(Nhóm trưởng)* · Vũ Thế Quang · Nguyễn Đình Bảo Tấn · Nguyễn Hoàng Khiêm  
**GVHD:** ThS. Đinh Nguyễn Trọng Nghĩa

---

## 1. Tổng quan bài toán & Điểm mới kỹ thuật (`run_10`)

Trong chuỗi bán lẻ đa cửa hàng, nhu cầu biến động cục bộ khiến nơi cháy hàng, nơi tồn dư. Khi bổ sung **phí mở chuyến xe cố định $F_{ij}$** (`180 USD` nội bang, `400 USD` liên bang) dùng chung cho tất cả **6 SKU** trên cùng một tuyến $i \to j$, bài toán điều chuyển chuyển từ quy hoạch tuyến tính sang bài toán **tối ưu tổ hợp NP-hard** (*Fixed-Charge Multi-Commodity Network Design / Multi-SKU Lateral Transshipment*):

- **Dữ liệu thật (Kaggle M5 Forecasting – Accuracy):** Toàn bộ **10 cửa hàng** thuộc 3 bang (`CA_1..CA_4`, `TX_1..TX_3`, `WI_1..WI_3`) × **06 sản phẩm thực phẩm bán chạy** (`FOODS_3_090, 586, 252, 587, 555, 120`) × **49 ngày cuối** (`d_1865..d_1913`) = **2.940 quan sát** (`0 NaN`, `0` giá trị âm, giữ nguyên `117` ngày bằng `0`).
- **Tách tập thời gian chống rò rỉ (`42 / 7`):** `42` ngày đầu (`82.293` đơn vị) làm lịch sử cho EDA và dự báo 7 ngày tới bằng trung bình trượt `MA7` (`MAE = 25,98 < 33,20` của `lag 2w`); `07` ngày cuối khóa kín trong `demand_actual_test.csv` chỉ dùng chấm điểm ngoài mẫu (*out-of-sample*).
- **Không gian quyết định NP-hard:** `540` biến số lượng nguyên không âm $x_{ijk} \in \mathbb{Z}_{\ge 0}$ + `90` biến nhị phân bật/tắt tuyến xe $y_{ij} \in \{0, 1\}$, chịu **5 ràng buộc cứng** (không tự chuyển, không chuyển ngược 2 chiều, bảo toàn ngưỡng an toàn `100%`, không vượt sức chứa `200%`, bảo toàn tồn kho).
- **Hàm mục tiêu thống nhất:**
  $$\min F(X) = \sum_{i \neq j} F_{ij}\,y_{ij} + \sum_{i,j,k} c_{ij}\,x_{ijk} + 10 \cdot \text{Shortage}(X) + 0{,}5 \cdot \text{Leftover}(X)$$
  với tỷ số tới hạn Newsvendor $\frac{p}{p+h} = \frac{10}{10{,}5} = 95{,}24\%$ phù hợp chuẩn phục vụ `95%` ngành FMCG.
- **Thuật toán lai `KLA–LS` cải tiến (`run_10`):**
  - Kế thừa lõi phi tham số **Kirchhoff's Law Algorithm** (*Ghasemi et al., Artificial Intelligence Review, 2025*; mã MATLAB BSD 3-Clause).
  - **Mã hóa cổng mở tuyến Route-Gate (`630` chiều):** `90` cổng liên tục $g_{ij} \in [0, 1]$ (ngưỡng `0,5`: $g_{ij} \le 0{,}5$ đóng cả 6 SKU, tránh tốn $F_{ij}$; $g_{ij} > 0{,}5$ mở tuyến) + `540` biến lưu lượng $x_{ijk}$ giúp `KLA` hội tụ mượt và nhanh gấp đôi.
  - **Toán tử Repair 4 bước:** Đảm bảo **100% phương án khả thi**.
  - **Local Search đa SKU (`N1–N6`, gọi tại vòng `10, 20, 30, 35`) với phản hồi Memetic:** Nổi bật với **đóng chuyến lỗ** và **gộp toàn bộ 6 SKU sang chuyến xe đã mở sẵn**.

---

## 2. Kết quả thực nghiệm chuẩn (`results/logs/run_10.md`)

Toàn bộ thuật toán tối ưu **chỉ nhìn dự báo `42` ngày** và được chấm công bằng trên **7 ngày kiểm tra ẩn** (`pop_size = 15`, `max_iter = 35`, `ls_every = 10`, `5 seeds: 42..46`):

| Kịch bản | No Transfer (Chi phí \| FR) | Greedy (Chi phí \| Chuyến \| FR) | KLA thuần (TB ± Std \| FR) | **KLA–LS đề xuất (TB ± Std \| Chuyến \| FR \| Thời gian)** | KLA–LS vs Greedy | Đối chứng Exact MILP (Dự báo \| Gap) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | 22.016,5 $ \| 86,05% | 11.703,3 $ \| 7 \| 95,82% | 11.950,7 ± 1.294,9 $ \| 96,73% | **11.129,7 ± 0,0 $ \| 5 \| 95,96% \| 0,291s** | **-573,6 $ (-4,90%)** | 5.240,70 $ \| **0,00%** (15/15) |
| **FLASH_SALE (+30%)** | 26.936,5 $ \| 83,09% | 12.564,4 $ \| 7 \| 95,76% | 12.422,7 ± 602,1 $ \| 96,73% | **12.302,0 ± 0,0 $ \| 6 \| 95,81% \| 0,314s** | **-262,4 $ (-2,09%)** | 5.948,90 $ \| **0,00%** (15/15) |
| **SURGE (+50%)** | 30.216,5 $ \| 81,22% | 13.448,6 $ \| 8 \| 95,67% | 13.302,9 ± 1.076,7 $ \| 96,92% | **13.186,2 ± 0,0 $ \| 7 \| 95,73% \| 0,401s** | **-262,4 $ (-1,95%)** | 6.563,95 $ \| **0,00%** (15/15) |

### Kiểm chứng 3 tầng (đều PASS 100%)
1. **Kiểm thử đơn vị (`src/verify_pipeline.py` — 5/5 PASS):** 3 ca biên rỗng, `FillRate = None` khi `TotalDemand = 0`, bảo toàn tồn kho & `check_feasible`, lõi KLA liên tục trên Sphere 5D (`< 1e-6`), và **TEST 5 NP-hard** chứng minh `KLA–LS` gộp xe (`420 $ / 1 chuyến`) thắng `Greedy` (`560 $ / 2 chuyến`).
2. **Đối chứng Exact MILP (`src/verify_optimality_milp.py` — 15/15 PASS):** Dùng `scipy.optimize.milp` (HiGHS) làm thước đo vàng — `KLA–LS` đạt sai số tối ưu **`0,00%`** trên cả 3 kịch bản × 5 seeds, trong khi `Greedy` lệch **`+2,72%` đến `+6,14%`**.
3. **Phân tích độ nhạy (`src/sensitivity_analysis.py`):** Quét **9 chế độ `(p, h)`** (`p = 1,5..15 $`, `h = 0,1..3,0 $` — phản ứng bậc thang hợp lý và bão hòa bền vững tại `2.503 đv / 95,73%` từ `p ≥ 5 $`) cùng **5 cấu hình siêu tham số** (`pop = 10..20`, `iter = 20..50`): **100% đạt `0,00%` Exact MILP và `Std = 0,0 $`**.

---

## 3. Cấu trúc thư mục chuẩn

```text
Team_Chuyen_Kho/
├── app/
│   └── app.py                           # Ứng dụng Streamlit 1 trang (Precomputed & Live offline ~0,3–0,4s)
├── data/
│   ├── raw/                             # Đặt sales_train_validation.csv tải từ Kaggle tại đây (không đẩy lên Git)
│   ├── m5_selected.csv                  # 60 chuỗi (10 cửa hàng 3 bang × 6 SKU) × 49 ngày = 2.940 obs thật
│   ├── demand_forecast.csv              # Dự báo 7 ngày từ 7 ngày lịch sử cuối (MA7, MAE = 25,98)
│   ├── demand_actual_test.csv           # Doanh số thực 7 ngày cuối (khóa kín, chỉ dùng chấm điểm)
│   ├── inventory_scenario.csv           # Tồn đầu kỳ, ngưỡng an toàn 100%, sức chứa 200% (mô phỏng)
│   ├── transfer_cost.csv                # Ma trận cước 10×10 nội/liên bang + phí mở chuyến F_ij (180/400 $)
│   ├── scenarios.csv                    # 3 kịch bản: NORMAL, FLASH_SALE (+30%), SURGE (+50%)
│   └── data_dictionary.md               # Từ điển dữ liệu đầy đủ
├── docs/
│   ├── assumptions.md                   # Công bố minh bạch dữ liệu thật – mô phỏng & tham số NP-hard
│   ├── kich_ban_video_va_qa.md          # Kịch bản video 4 phút 15 giây & 7 câu Q&A chuẩn run_10
│   ├── thanh_vien_va_phan_cong.md       # Phân công 4 thành viên & quy chế làm việc nhóm
│   ├── tom_tat_y_tuong_dang_ky.md       # Tóm tắt ý tưởng đăng ký sơ khảo
│   └── document & reference/            # Bài báo gốc KLA (2025) & mã tham khảo MATLAB KLA (BSD 3-Clause)
├── results/
│   ├── logs/run_01.md .. run_10.md      # Nhật ký thực nghiệm theo tiến trình (run_10.md là bản chốt)
│   ├── SummaryForDemo/                  # Bảng kết quả & phiếu lệnh đồng bộ cho ứng dụng Streamlit
│   ├── summary.csv                      # Bảng tổng hợp 36 lượt đánh giá (3 kịch bản × 4 thuật toán)
│   ├── eda_01.png .. eda_03.png         # 3 biểu đồ phân tích khám phá EDA
│   ├── compare_cost.png                 # Biểu đồ so sánh chi phí 4 phương pháp (run_10)
│   ├── compare_service.png              # Biểu đồ so sánh Unmet Demand & Fill Rate (run_10)
│   ├── convergence_kla.png              # Đường hội tụ trung bình 5 seeds: KLA (Route-Gate) vs KLA–LS
│   ├── sensitivity_objective.png        # Biểu đồ độ nhạy tham số (p, h) & tỷ số Newsvendor
│   ├── sensitivity_objective.csv        # Bảng số liệu 9 chế độ (p, h)
│   ├── sensitivity_hyperparams.csv      # Bảng số liệu 5 cấu hình (pop, iter, ls_every)
│   ├── eda_report.md                    # Báo cáo EDA tự động
│   └── experiment_log.md                # Nhật ký bản mới nhất (đồng bộ 100% với logs/run_10.md)
├── src/
│   ├── prepare_data.py                  # Lọc M5 10×6, vẽ EDA, tách cứng 42/7, sinh kịch bản & cước 10×10
│   ├── simulator.py                     # Mô phỏng 7 ngày, 5 ràng buộc khả thi & hàm mục tiêu NP-hard F(X)
│   ├── greedy.py                        # Thuật toán đối chứng Greedy (tham lam theo từng SKU)
│   ├── kla.py                           # Lõi KLA (2025), mã hóa Route-Gate (630 chiều) & Repair 4 bước
│   ├── local_search.py                  # Local Search đa SKU (N1–N6) & thuật toán lai Memetic KLA–LS
│   ├── run_experiments.py               # Chạy toàn bộ thực nghiệm 3×4×5 seeds, xuất CSV, PNG & logs
│   ├── verify_pipeline.py               # 5 bài kiểm thử tự động (chạy độc lập trong RAM)
│   ├── verify_optimality_milp.py        # Đối chứng nghiệm chính xác Exact MILP (SciPy HiGHS)
│   └── sensitivity_analysis.py          # Phân tích độ nhạy (p, h) Newsvendor & siêu tham số
├── 0_menu_chay_du_an.bat                # Menu chạy 1 chạm toàn bộ dự án trên Windows
├── 1_cai_dat_thu_vien.bat .. 5_mo_app_streamlit.bat
├── requirements.txt
└── README.md
```

---

## 4. Hướng dẫn cài đặt và tái lập kết quả (Windows / CLI)

> **Chạy nhanh 1 chạm trên Windows:** Nhấp đúp `0_menu_chay_du_an.bat` để chạy từng bước hoặc chạy toàn trình.

### Bước 1: Cài đặt thư viện
```powershell
py -m pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu M5 gốc *(chỉ cần nếu muốn chạy lại bước cắt dữ liệu `prepare_data.py`)*
Các tệp đã lọc (`data/m5_selected.csv`, `demand_forecast.csv`, `demand_actual_test.csv`, ...) đã có sẵn trong repo để chạy ngay Bước 3–6. Nếu muốn tái tạo từ dữ liệu gốc Kaggle:
1. Tải `sales_train_validation.csv` từ [Kaggle M5 Forecasting – Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
2. Đặt tệp tại `data/raw/sales_train_validation.csv` và chạy:
```powershell
py src/prepare_data.py
```

### Bước 3: Kiểm thử đơn vị & Đối chứng Exact MILP + Độ nhạy
```powershell
py src/verify_pipeline.py
py src/verify_optimality_milp.py
py src/sensitivity_analysis.py
```

### Bước 4: Chạy toàn bộ thực nghiệm & sinh biểu đồ
```powershell
py src/run_experiments.py
```

### Bước 5: Khởi chạy ứng dụng Demo Streamlit (100% offline)
```powershell
py -m streamlit run app/app.py
```

---

## 5. Minh bạch học thuật, Bản quyền & Tài liệu tham khảo (Điều 8 & Điều 11)

- **Minh bạch dữ liệu:** Doanh số thật `100%` lấy từ Kaggle M5 (không chứa dữ liệu cá nhân); tồn kho đầu kỳ, ngưỡng an toàn, sức chứa và ma trận cước/phí mở chuyến được công bố rõ là tham số mô phỏng trong [`docs/assumptions.md`](docs/assumptions.md).
- **Bản quyền mã nguồn:** Kế thừa cấu trúc lõi KLA (~75–80%) theo giấy phép **BSD 3-Clause** (*Copyright © 2025, Nima Khodadadi*; bảo toàn nguyên vẹn trong `docs/document & reference/kla_algorithm-1.0.1/license.txt`). Toàn bộ kiến trúc NP-hard đa SKU, mã hóa Route-Gate (`g_ij`), toán tử Repair 4 bước, Local Search N1–N6, kiểm chứng Exact MILP, phân tích độ nhạy và ứng dụng Streamlit do nhóm tự thiết kế và kiểm chứng.
- **Tài liệu tham khảo chính:**
  1. Kaggle, *M5 Forecasting – Accuracy*, https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
  2. Ghasemi, M., Khodadadi, N., Trojovský, P., Li, L., Mansor, Z., Abualigah, L., Alharbi, A. H., & El-Kenawy, E.-S. M. (2025). *Kirchhoff's law algorithm (KLA): a novel physics-inspired non-parametric metaheuristic algorithm for optimization problems*. Artificial Intelligence Review, 58, 325. https://doi.org/10.1007/s10462-025-11289-5
  3. Khodadadi, N. (2025). *Kirchhoff's Law Algorithm (KLA) MATLAB Implementation (BSD 3-Clause)*, MathWorks File Exchange: https://www.mathworks.com/matlabcentral/fileexchange/181589-kirchhoff-s-law-algorithm-kla
