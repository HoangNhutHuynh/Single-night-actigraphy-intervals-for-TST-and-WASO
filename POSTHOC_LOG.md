# POSTHOC_LOG — phân tích độ nhạy hậu kiểm (khai báo trước khi chạy), 01/12/2026

Các phân tích dưới đây được viết **sau** khi Test đã được đánh giá (lần chính 01/12/2026, ablation ánh sáng, 09_posthoc.py), để trả lời phản biện nội bộ. Chúng là post-hoc, không sửa pipeline đã khóa (08_route2_models.py, hash trong FREEZE.md) và không dùng để chọn lại mô hình chính.

## 11_posthoc_sensitivity.py (một lần chạy trên Test)
- R: tái tạo pipeline chính và so với results/route2_test_beta0.1/per_night.csv.
- C1: B1/B4 thêm dịch vị trí ước lượng trên Train (xác suất epoch OOF); Cal chỉ dùng cho conformal. C1a giữ sàn s_min gốc (lấy từ B4); C1b cho B1 dùng sàn của chính nó (K3).
- BMI: C0 với giá trị thiếu điền bằng trung vị Train (bản khóa điền bằng trung vị của tập đang dự đoán; 1 người Test).
- C2: Cole–Kripke và Sadeh (epoch 30 s như Palotti 2019 áp dụng cho MESA; hệ số Sadeh gốc 0,703) → CQR cấp đêm.
- C3: 1D-CNN giãn nở + BiLSTM, cấu hình cố định trong DL_CFG (không tinh chỉnh); 5 fold trong Train, dừng sớm trên 15% người của phần train trong fold; Cal/Test = trung bình 5 mô hình; nhiệt độ trên Train OOF → CQR cấp đêm (B2_DL).

## Diễn giải đã cam kết trước
- Kết luận chính ("quá rộng") bị đe dọa nếu bất kỳ phương pháp nào ở C2/C3 có độ rộng trung vị TST ≤ 90 phút hoặc WASO ≤ 60 phút với coverage 90% ở mức ≥ 0,87.
- Nếu B2_DL hẹp hơn B2 có ý nghĩa nhưng vẫn > 90 phút (TST): báo cáo như giới hạn K1 đã được kiểm, kết luận giữ nguyên.
- C1: nếu B4 vẫn kém B1 hoặc B3 về ES sau khi dịch vị trí, kết luận H1 âm giữ nguyên; nếu B4 thắng, báo cáo rằng H1 âm trong phân tích chính một phần do lệch cửa sổ.
- Không chạy lại 11 trên Test sau lần đầu (script tự từ chối nếu kết quả đã tồn tại).

## 12_train_checks.py (chỉ Train)
K8 (định nghĩa waso5), tỷ lệ ngưỡng trên Train, độ ổn định B2 qua 10 seed bằng cross-fit trong Train.

## SHA-256 trước khi chạy
```
bede4de689e4146981efa8c0b6641f192dadae58c2c6d7fba644fcce30afbff8  11_posthoc_sensitivity.py
d0e9a2a3930c97911c23c942c9441e7515f3eaa91339d1b12e1fecd1880faddf  12_train_checks.py
```

---

# Bổ sung 02/12/2026 — sau phản biện vòng 1 (khai báo trước khi chạy)

Lý do: phản biện vòng 1 chỉ ra quy tắc "chọn một đoạn REST* giao PSG lớn nhất" (07_prep_mesa.py) làm 24,3% người có nhiều đoạn bị lệch cửa sổ (PSG ngủ ngoài đoạn được chọn: 74,8 vs 10,1 phút). Đây là thay đổi thiết kế, chạm Test thêm một lần; post-hoc, không thay phân tích chính, không sửa 08/07, không dùng để chọn lại mô hình.

## 14_posthoc_window.py (một lần chạy trên Test)
- D1 "merged": cửa sổ = từ epoch đầu của đoạn REST* đầu tiên đến epoch cuối của đoạn cuối cùng giao cửa sổ PSG (gồm cả khoảng hở giữa các đoạn). Người chỉ có một đoạn dùng cache cũ (không đổi). Đích = TST/WASO PSG cả đêm (như phân tích chính). Chạy lại toàn bộ pipeline khóa (β = 0,1, seed 0, cùng phân vùng).
- D2 "within": cửa sổ gốc, đích = TST/WASO tính từ nhãn PSG theo epoch chỉ trong cửa sổ (night_stats trên label == 1; epoch không chấm điểm coi là không ngủ). Mô hình cấp đêm fit lại với đích này; mô hình epoch không đổi.
- Ma trận nhầm lẫn epoch (ngưỡng 0,5) của bộ phân loại chính trên Test: độ nhạy (ngủ), độ đặc hiệu (thức), PPV, NPV, accuracy, balanced accuracy, κ; CI bootstrap theo người (2000 lần). Tính cho cả cửa sổ gốc và cửa sổ gộp.
- So sánh ghép cặp D1 − chính (B2, C0, B0; width và Winkler; bootstrap theo người) và coverage B2 theo nhóm một/nhiều đoạn.

## 15_supplement_stats.py (chỉ đọc kết quả Test đã có; không fit mô hình)
- Bland–Altman (B0, B2, B3, C0 × TST/WASO): bias, LoA ±1,96 SD, CI bootstrap theo người; độ dốc hồi quy hiệu ~ trung bình (bias tỉ lệ).
- ECE (15 bin đồng số lượng như calib_metrics của 08) và Brier với CI bootstrap; B1/B2/B3/B4/C0; P(TST < 360), P(WASO > 60); Brier chỉ-tỉ-lệ-nền làm mốc.
- Một hình reliability (10 bin đồng số lượng, 2 panel).
- So sánh nhóm được chọn (1761) với nhóm bị loại (398) trong mesa_audit: tuổi, giới, chủng tộc, BMI, AHI 3%, TST, WASO (bộ harmonized 0.8.0), SMD; lý do loại.
- Ghi chú: phần so sánh chọn/loại đã chạy thử một lần trước khi khai báo (dữ liệu mô tả nhóm, không có dự đoán) khi thử code trên per_night giả; phần Test (S1–S3) chỉ chạy sau khai báo này.

## Diễn giải đã cam kết trước
- D1: kết luận chính ("quá rộng") giữ nguyên nếu độ rộng trung vị B2 vẫn > 90 phút (TST) và > 60 phút (WASO). Nếu coverage B2 ở nhóm nhiều đoạn tăng về ≥ 0,88 cả hai đích, báo cáo rằng lệch coverage ở nhóm này do quy tắc chọn đoạn; nếu không, ghi là giới hạn còn lại.
- D1 thu hẹp B2 TST > 10 phút (CI ghép cặp không chứa 0): báo cáo như cải thiện thiết kế khả dĩ cho nghiên cứu sau, không thay số chính.
- D2: độ rộng trong-cửa-sổ là cận dưới của phần do phân loại epoch; nếu D2 vẫn > 90 phút TST, phần lớn độ rộng không do lệch cửa sổ.
- Ma trận nhầm lẫn và 15 là mô tả, không có ngưỡng quyết định.
- Không chạy lại 14 trên Test sau lần đầu (script tự từ chối nếu kết quả đã tồn tại).

## SHA-256 trước khi chạy
```
0a84e7701451487abcab19aa5b9df1c8d5379fe07cddf4929c60fddbbcbfcf3a  14_posthoc_window.py
75e23e6d729a26e08a3ecab0f75a06c61b32a3f0d669cd0180906f85f1099b4a  15_supplement_stats.py
```

---

# Bổ sung 02/12/2026 (chiều) — sau phản biện vòng 2 (khai báo trước khi chạy)

## 16_supplement_addendum.py (chỉ đọc kết quả Test đã có; không fit mô hình)
- Bland–Altman cho B1, B4 (bổ sung Table S5; cùng hàm với 15).
- Đếm khoảng so với ngưỡng cho cả sáu phương pháp chính, quy tắc đầu mút tường minh: TST < 360 → "dưới" nếu hi < 360, "trên" nếu lo ≥ 360; WASO > 60 → "trên" nếu lo > 60, "dưới" nếu hi ≤ 60; còn lại là vắt qua. Kèm số đúng phía. Kiểm tra lại số B2/B0/C0 đã báo cáo.
- Bảng nhóm con đầy đủ (n, k, coverage, Wilson CI, độ rộng trung vị) cho sáu phương pháp × AHI, chủng tộc, giới.
- Trích bias/ES/VS và các so sánh H1, B2 − C0 của D1 từ metrics.json (không tính lại).
- Mô tả, không có ngưỡng quyết định. Đã chạy thử trên per_night giả trước khi khai báo.

```
10de55564b4356f5b287555d467943e788e3e601c96f386e799518d098f03823  16_supplement_addendum.py
```
