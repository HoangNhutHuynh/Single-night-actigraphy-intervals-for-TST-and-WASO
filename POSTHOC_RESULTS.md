# Kết quả phân tích độ nhạy hậu kiểm — 11_posthoc_sensitivity.py và 12_train_checks.py (chạy 01–02/12/2026)

Nguồn: results/route2_posthoc_sensitivity/ (metrics.json, summary.csv, per_night.csv, dl_log.csv), results/route2_train_checks/. Khai báo trước: POSTHOC_LOG.md; SHA-256 của hai script khớp với bản khai (kiểm 02/12/2026). Môi trường Windows: Python 3.11.9, numpy 2.4.6, pandas 2.2.2, scipy 1.17.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.15.0+cu134, 2× RTX A4000. Thời gian chạy 16,1 phút.

## R. Tái tạo pipeline chính
Sai lệch tuyệt đối lớn nhất của cận khoảng so với lần chạy Test chính: ≤ 6e-14 phút cho cả 6 phương pháp → tái tạo chính xác.

## C1. B1/B4 có dịch vị trí (ước lượng trên Train OOF)
Dịch vị trí (TST, WASO): B1 +25,3 / −10,1 phút; B4 +24,9 / −6,6 phút.

| Biến thể | PP | Cov. TST | Độ rộng TST | Winkler TST | Lệch TST | Cov. WASO | Độ rộng WASO | Winkler WASO | ES | VS |
|---|---|---|---|---|---|---|---|---|---|---|
| Gốc | B1 | 0,919 | 323 | 414 | −23,7 | 0,905 | 223 | 329 | 0,948 | 0,334 |
| Gốc | B4 | 0,909 | 342 | 467 | −23,2 | 0,909 | 211 | 326 | 0,974 | 0,339 |
| C1a (sàn gốc) | B1 | 0,924 | 327 | 401 | +1,7 | 0,902 | 225 | 331 | 0,930 | 0,314 |
| C1a | B4 | 0,913 | 331 | 436 | +1,6 | 0,905 | 215 | 337 | 0,951 | 0,324 |
| C1b (B1 sàn riêng) | B1 | 0,915 | 338 | 439 | +1,7 | 0,900 | 220 | 343 | 0,964 | 0,321 |

H1 (Holm trong từng biến thể):
- C1a: B4 − B1 ES +0,021 [0,012; 0,030], p_Holm 0,002; VS +0,010 [−0,007; 0,027]. B4 − B3 ES +0,196 [0,155; 0,237], p_Holm 0,002; VS +0,004 [−0,024; 0,032].
- C1b: B4 − B1 ES −0,015 [−0,021; −0,010], p_Holm 0,002 (B4 tốt hơn); VS +0,002 [−0,002; 0,007]. B4 − B3 ES +0,195 [0,154; 0,236], p_Holm 0,002.
- B4 − B2 Winkler TST +148 [107; 189]; WASO +96 [61; 135].
Kết luận theo khai báo trước: B4 vẫn kém B3 về ES ở mọi biến thể → H1 âm giữ nguyên. Sàn s_min mượn từ B4 (K3) thực ra **có lợi** cho B1 (ES 0,930 so với 0,964 khi dùng sàn riêng); khi B1 dùng sàn riêng, cấu trúc thời gian của B4 tốt hơn lấy mẫu độc lập, nhưng cả hai vẫn kém xa các phương pháp cấp đêm.

## BMI. Điền trung vị Train cho C0
1 người Test thiếu BMI (Cal: 0). Coverage, độ rộng trung vị không đổi; Winkler TST 309,996 → 309,996; WASO 250,450 → 250,453; cận khoảng lệch tối đa 1,2 phút (chỉ người đó). Không ảnh hưởng.

## C2. Thuật toán cổ điển (trong REST, epoch 30 s)
| Thuật toán | κ epoch (Test) | Độ nhạy ngủ | Độ đặc hiệu thức | Lệch thô TST | Lệch thô WASO |
|---|---|---|---|---|---|
| Cole–Kripke | 0,231 | 0,975 | 0,198 | +58,5 | −69,8 |
| Sadeh | 0,206 | 0,983 | 0,167 | +64,7 | −75,8 |

Sau CQR cấp đêm (90%):
| PP | Cov. TST [CI] | Độ rộng TST | Winkler TST | Cov. WASO [CI] | Độ rộng WASO | Winkler WASO |
|---|---|---|---|---|---|---|
| Cole–Kripke | 0,871 [0,840; 0,897] | 210 | 297 | 0,911 [0,884; 0,932] | 175 | 248 |
| Sadeh | 0,907 [0,879; 0,929] | 226 | 302 | 0,924 [0,898; 0,944] | 189 | 244 |
So với B2 (độ rộng): Cole–Kripke TST +2,1 [−1,4; 5,8], WASO +12,0 [8,7; 15,4]; Sadeh TST +18,1 [14,4; 21,9], WASO +18,6 [15,1; 22,0]. Cole–Kripke dưới 0,85 ở AHI ≥ 30 (TST 0,821) và người da đen (TST 0,827).

## C3. 1D-CNN + BiLSTM (B2_DL)
- κ epoch: Train OOF 0,410, Test 0,404 (LightGBM: 0,379 / 0,381); AUROC Test 0,799 (LightGBM 0,785). Nhiệt độ 0,967. Epoch tốt nhất theo fold: 18, 8, 5, 10, 18.
- B2_DL: TST coverage 0,900 [0,871; 0,922], độ rộng 206, Winkler 287; WASO 0,911 [0,884; 0,932], 169, 243. Không nhóm con nào < 0,85.
- B2_DL − B2: độ rộng TST +2,7 [0,9; 4,4], Winkler TST −1,6 [−7,9; 4,5]; độ rộng WASO +3,7 [2,4; 5,0], Winkler WASO +2,3 [−4,7; 9,7].
Kết luận theo khai báo trước: bộ phân loại epoch tốt hơn (κ +0,02) không làm khoảng hẹp hơn; không phương pháp nào ≤ 90 phút (TST) hay ≤ 60 phút (WASO) → kết luận chính giữ nguyên. Giới hạn: mô hình sâu chỉ tăng κ khoảng 0,02, thấp hơn mức 0,50–0,58 mà phản biện dự đoán; không thử kiến trúc khác.

## Nhóm B (chỉ Train)
- Tỷ lệ WASO > 30 trên Train 88,6% (> 60: 64,9%).
- K8: waso5 khớp thức giữa epoch ngủ đầu và cuối (96,4% trong ±1 phút; chênh +2,2 phút trung bình); TST XML khớp slpprdp5 (−0,16 ± 0,33 phút). WASO PSG trong REST thấp hơn waso5 trung bình 28,4 phút (SD 53,5).
- Độ ổn định B2 qua 10 seed (cross-fit trong Train): độ rộng TST 209,7 ± 5,1 phút (203–218), coverage 0,899 ± 0,009; độ rộng WASO 171,1 ± 2,3 (168–176), coverage 0,896 ± 0,006; κ epoch 0,378 ± 0,003. Chỉ đổi seed cấp đêm cho mức dao động tương tự (TST coverage SD 0,010).

---

## 15_supplement_stats.py (chạy 02/12/2026, sau khai báo; hash 75e23e6d…)
Kết quả: results/route2_supplement/ (TableS_bland_altman.csv, TableS_ece_brier.csv, TableS_selected_vs_excluded.csv, FigS_reliability.pdf/png, supplement_stats.json).
- Bland–Altman (Test, n = 528), bias [CI] và LoA:
  - B2 TST 0,7 (−5,3 đến 6,3); LoA −135,3 (−143,7 đến −126,0) đến 136,6 (123,5 đến 148,3).
  - B2 WASO 4,9 (−0,2 đến 10,0); LoA −112,1 đến 121,9.
  - B0 TST LoA −132,5 đến 136,1; B3 TST −135,8 đến 139,0; C0 TST −145,5 đến 137,4; C0 WASO bias 10,1 (4,7 đến 15,3).
  - Độ dốc hiệu ~ trung bình âm ở mọi phương pháp (−0,5 đến −1,5): ước lượng điểm co về trung bình (đêm ngắn bị đoán dài, đêm dài bị đoán ngắn).
- ECE điểm khớp metrics.json của lần chạy khóa. CI bootstrap percentile không đối xứng (ECE lệch dương khi lấy mẫu lại), ví dụ B2 TST 0,066 (0,059–0,126), B4 TST 0,133 (0,107–0,176), B1 WASO 0,077 (0,067–0,129).
- Xác suất ngưỡng của B3 trùng hệ thống với B2 (chênh tối đa 0), nên hai đường trên hình reliability chồng nhau.
- Chọn (1761) và loại (398; 324 không giao PSG, 62 off-wrist/đêm PSG không đạt, 12 khác): SMD |≤ 0,09| với tuổi, BMI, AHI, TST, WASO, giới. Chủng tộc lệch hơn: người da trắng 35,7% vs 45,3% (SMD −0,20), Hispanic 24,5% vs 18,7% (SMD 0,14). TST/WASO/AHI chỉ có ở 215/398 người bị loại (số còn lại không có PSG trong bộ harmonized).

---

## 14_posthoc_window.py (chạy một lần trên Test 02/12/2026, hash 0a84e770…; 4,0 phút)
Kết quả: results/route2_posthoc_window/.
- Cửa sổ gộp áp dụng cho 428/1761 người (24,3%; Test 128). Khoảng hở trung vị giữa các đoạn: 49,75 phút.
- D1 (gộp cửa sổ, đích PSG cả đêm):
  - B2: coverage TST 0,886 (0,856–0,911), WASO 0,877 (0,846–0,902); độ rộng trung vị 206 / 146 phút.
  - Ghép cặp D1 − chính: B2 TST −3,0 (−6,5 đến 0,6), B2 WASO −17,6 (−20,1 đến −14,8); C0 TST −8,6 (−11,6 đến −5,7).
  - B2 ở nhóm nhiều đoạn: coverage TST 0,867 → 0,875, WASO 0,844 → 0,867.
  - B2 ở nhóm một đoạn: coverage giảm (TST 0,915 → 0,890, WASO 0,940 → 0,880).
- D2 (cửa sổ gốc, đích trong cửa sổ): B2 coverage 0,896 / 0,924; độ rộng 162 / 122 phút.
- Ma trận nhầm lẫn epoch (ngưỡng 0,5, Test):
  - Mô hình chính: độ nhạy 0,943 (0,936–0,949), độ đặc hiệu 0,382 (0,360–0,403), PPV 0,836, NPV 0,665, balanced accuracy 0,662, κ 0,381 (0,359–0,403).
  - Cửa sổ gộp: độ đặc hiệu 0,434, κ 0,411 (0,388–0,433).
- So với diễn giải đã cam kết:
  - Kết luận "quá rộng" giữ nguyên: B2 D1 206 > 90 phút (TST) và 146 > 60 phút (WASO).
  - Coverage nhóm nhiều đoạn chưa đạt ≥ 0,88 ở cả hai đích, nên ghi là giới hạn còn lại.
  - B2 TST không hẹp > 10 phút.
  - D2 vẫn 162 phút (TST): phần lớn độ rộng không do lệch cửa sổ.
- Độ rộng B0 là hằng số theo đêm, nên CI hiệu ghép cặp suy biến (−6,01 / −7,78).
- Kèm theo trong metrics D1 (không thuộc phần đã cam kết của 14, báo cáo mô tả): B4 − B1 ES −0,034 (−0,043 đến −0,025), B4 − B3 ES +0,143 (0,103 đến 0,180), VS B4 − B3 +0,060 (0,028 đến 0,093). H1 vẫn không được ủng hộ, cùng chiều C1b. B1/B4 độ rộng TST giảm mạnh (323 → 236, 342 → 220) vì lệch vị trí giảm (bias B4 TST −8 so với −23). B2 − C0 WASO: width −10,3 (−14,3 đến −6,3), Winkler −24,3 (−45,3 đến −4,3).

---

## 16_supplement_addendum.py (chạy 02/12/2026 chiều, sau khai báo; hash 10de5556…)
Kết quả: results/route2_supplement/addendum.json, TableS_subgroups_full.csv.
- Bland–Altman cho B1 và B4:
  - Bias TST B1 −23,7, B4 −23,2.
  - Độ dốc bias tỉ lệ cho TST **dương**: B1 +0,19 (0,09–0,30), B4 +0,17 (0,07–0,27). Cho WASO thì âm: −0,42 và −0,61.
  - Như vậy câu "for every method the difference fell" trong rev1 là sai; đã sửa trong rev2.
- Đếm khoảng so với ngưỡng trên cả sáu phương pháp, theo quy tắc đầu mút tường minh. Số B2/B0/C0 khớp lần đếm trước.

  | Phương pháp | TST: vắt / dưới (đúng) / trên (đúng) | WASO: vắt / dưới / trên (đúng) |
  |---|---|---|
  | B1 | 469 / 55 (38) / 4 (4) | 473 / 0 / 55 (48) |
  | B3 | 512 / 12 (10) / 4 (4) | 503 / 0 / 25 (23) |
  | B4 | 464 / 62 (44) / 2 (2) | 512 / 0 / 16 (14) |

- AHI ≥ 30/h:
  - Các ô < 0,85: B3 TST 0,821; B4 WASO 0,821; B0 WASO 0,837; B0 TST 0,846; C0 WASO 0,846.
  - B2 cao nhất về WASO (0,886). Về TST, B1 cao hơn B2 (0,919), nên câu "B2 highest" trong rev1 sai một phần; đã sửa.
- Dải coverage theo chủng tộc của năm phương pháp actigraphy là 0,850–0,950, xác nhận lại.
- D2 (từ metrics.json): B4 − B1 ES −0,066 (−0,076 đến −0,057); B4 − B3 ES +0,124 (0,086 đến 0,161), Holm p 0,002.

---

# 18_review_descriptives.py — kết quả (2026-12-05; khai báo trong POSTHOC_LOG trước khi chạy, hash 6d90b1e3…aeb4)
Output: results/route2_review/review_descriptives.json. Mô tả; không chọn lại mô hình.

**A1 Khoảng giới hạn miền giá trị (chính, n = 528).** Cận dưới âm: B0 WASO 160, B1 TST 26 / WASO 333, B2 WASO 63, B3 WASO 327, B4 TST 14 / WASO 357, C0 WASO 4. Cắt tại 0 không đổi coverage (không PSG nào < 0); median width WASO: B1 223.0→209.0, B3 202.7→191.9, B4 210.5→201.9, B2 166.4→166.1; Winkler WASO B3 265.8→247.4, B1 328.8→306.8. Không phương pháp nào có khoảng ≤ 90 min (TST) hay ≤ 60 min (WASO) sau khi cắt. D2: cận trên vượt W ở TST B0 137, B1 207, B2 58, B3 232, B4 86, C0 82; dự đoán điểm TST + WASO > W: B0 63, B2 42, B3 13, C0 51, B1/B4 0; đích PSG không bao giờ vượt W.

**A2 Coverage đồng thời (hai khoảng biên cùng trúng).** B0 436/528 = 0.826 [0.791, 0.856]; B1 0.839; B2 447/528 = 0.847 [0.813, 0.875]; B3 0.843; B4 0.860; C0 0.818 [0.783, 0.849]. Vùng chung (joint region) B0 0.903, B1 0.900, B3 0.907, B4 0.907.

**A3 Miss từng đuôi (dưới / trên).** TST: B0 38/19, B1 10/33, B2 34/17, B3 38/19, B4 6/42, C0 39/13. WASO: B0 5/41, B1 24/26, B2 6/38, B3 10/29, B4 6/42, C0 20/40.

**A4 Độ rộng.** B2 TST min 115.7, P10 159.0, median 203.4, P90 284.4, max 353.1; B2 WASO min 100.3, P10 125.9, median 166.4, P90 230.4. C0 WASO min 83.7. B0/B1/B3 gần hằng số. n ≤ tiêu chí = 0 cho mọi phương pháp/đích.

**A5 Quy tắc khoảng.** B2 quyết định 4/528 (TST < 360, đúng 4/4) và 0/528 (WASO > 60); C0 0 và 0; B1 59 (acc 0.71) và 55 (0.87); B4 64 (0.72) và 16 (0.88). Logistic trực tiếp, giữ 10% tự tin nhất: acc TST 0.79, WASO 0.91; 50%: 0.74 / 0.78; 100%: 0.67 / 0.66.

**A6 Sai số điểm.** MAE/RMSE TST: B0 53.04/68.49, B2 53.76/69.31, B3 54.15/70.06, C0 56.69/72.21, B1 63.34/87.09, B4 63.14/86.25. WASO: B3 45.31/60.26, B2 46.80/59.83, B0 47.11/62.24, C0 49.14/62.05, B4 53.48/71.05, B1 54.94/73.28. B2 − B0: TST width −10.6 [−14.5, −6.5], Winkler −11.3 [−30.1, 6.5], |err| +0.72 [−1.31, 2.77]; WASO width +0.34 [−3.0, 3.8], Winkler −31.5 [−55.8, −11.4], |err| −0.31 [−2.00, 1.46].

**A7 D1 so với chính (coverage B2, McNemar chính xác).** TST 24 covered→missed, 15 missed→covered, p = 0.20; WASO 34 / 13, p = 0.0031.

**A8 Coverage B2 theo tam phân vị (n ≈ 176 mỗi nhóm).** Cửa sổ 32–424.5 / 425–502 / 502.5–778.5 min: TST 0.893 / 0.938 / 0.880; WASO 0.927 / 0.932 / 0.891. Dự đoán WASO cao (110–172 min): TST coverage 0.875, median width TST 251.0. Không nhóm nào có Wilson CI loại trừ 0.90.

**A9 Nhất quán đích D2.** Trong cửa sổ ≤ toàn đêm XML ở mọi đêm (TST 0/528, WASO 0/528 vượt). Trong cửa sổ > biến tóm tắt: TST 19, WASO 129 (khớp phản biện). Toàn đêm XML − biến tóm tắt: TST trung bình −0.20, |Δ| > 1 min ở 3 đêm (max 20.5); WASO trung bình +2.56, |Δ| > 5 min ở 21 đêm (max 174.5). Vậy chênh lệch đến từ khác biệt giữa biến tóm tắt NSRR và XML, không phải từ lỗi cắt cửa sổ.

**A10.** Cửa sổ dự phòng 8 h: 0/1761.

---

# 19_beta_sweep_summary.py — kết quả (Train, dev OOF; 2026-12-05)
Output: results/route2_review/beta_sweep_train.csv. ES của B4 theo β: 0 → 1.036; 0.01 → 1.024; 0.025 → 1.011; 0.05 → 1.000; 0.075 → 1.001; 0.1 → 1.012; 0.2 → 1.073; 0.3 → 1.130; 0.5 → 1.223; 1 → 1.405. Cực tiểu nằm bên trong lưới (β ≈ 0.05–0.075), khác β = 0.1 là 0.012. β = 0 (đối chứng âm, chỉ HMM tiên nghiệm) kém hơn β = 0.1, nên xác suất epoch có đóng góp nhỏ vào phân phối mức đêm của B4. Median width Train ở β = 0.05: TST 308.5, WASO 235.5 (B2: 206.2 / 171.4). β = 0.1 giữ nguyên như đã khoá.

# 20_posthoc_review.py — kết quả (Test dùng lại, THĂM DÒ; khai báo trước, hash 64a91e04…eaaec; 7.0 phút)
Output: results/route2_posthoc_review/review_posthoc.json.

**C1.** Tái lập: chênh lệch tối đa giữa các cận khoảng và per_night đã lưu là 5.7e−14 phút cho cả 6 phương pháp.

**C2 Mức danh nghĩa (coverage; median width TST / WASO).** B2: 50% → 0.439 [0.398, 0.482] / 0.517, 73.8 / 69.0; 80% → 0.782 / 0.792, 153.3 / 126.3; 90% → 0.903 / 0.917, 203.4 / 166.4; 95% → 0.949 / 0.955, 262.9 / 201.2. C0: 50% 78.0 / 69.1; 80% 161.8 / 135.6; 90% 230.2 / 167.1; 95% 274.3 / 208.3. Theo cam kết 3: ở mức 50%, median width TST của B2 là 73.8 min (≤ 90); WASO 69.0 (> 60). Coverage TST của B2 ở 50% thấp hơn danh nghĩa (CI loại trừ 0.50).

**C3 Bootstrap Cal (2000).** B2 TST: q 23.2–41.6 (P2.5–P97.5), coverage Test 0.877–0.924, median width 188.1–225.0. B2 WASO: coverage 0.860–0.939, width 147.3–181.7. C0 WASO: coverage 0.848–0.911, 40% lần bootstrap < 0.88.

**C4 CQR bất đối xứng (90%).** B2 TST 0.913, width 211.1, Winkler 284.3, miss dưới/trên 26/20; WASO 0.900, 177.6, 233.9, 29/24. C0 TST 0.909, 249.3; WASO 0.890, 183.3. Hai đuôi cân bằng hơn, width tăng 8–11 min (B2).

**C5 PIT (10 ô, χ² p).** B0 TST p = 2e−5, WASO p = 0.62; B3 TST 1e−5, WASO 0.067; B1 và B4 hình chuông (phân phối quá rộng sau rescale): B1 TST 2e−26, WASO 2e−36; B4 TST 1e−36, WASO 1e−59 (B4 WASO 0 đêm ở ô thấp nhất).

**C6 Baseline lồng nhau (90%; median width TST / WASO; Winkler TST / WASO).** R0 262.0 / 205.3; 341.8 / 261.2. R1 267.3 / 185.6; 356.3 / 263.2. R2 235.3 / 200.3; 310.3 / 260.8. R3 230.2 / 167.1; 310.0 / 250.5. R4 204.6 / 157.8; 290.7 / 234.1. R5 200.7 / 159.7; 286.7 / 229.3. R6 222.1 / 176.6; 297.2 / 248.0. B2 203.4 / 166.4; 288.6 / 241.0. Coverage mọi mô hình 0.883–0.915.
Ghép cặp (Winkler, trung bình [95% CI]): R2 − R0 TST −31.6 [−58.2, −4.6]; R3 − R1 TST −46.3 [−65.4, −28.1]; R4 − R3 TST −19.3 [−38.4, −1.6], WASO −16.4 [−35.6, 3.4]; R5 − R4 TST −4.0 [−10.7, 2.2], WASO −4.8 [−11.5, 1.4]; B2 − R3 TST −21.4 [−41.7, −0.6], WASO −9.5 [−31.2, 11.6]; B2 − R5 TST 1.9 [−5.4, 9.3], WASO 11.7 [4.9, 19.0]; R6 − R2 TST −13.0 [−29.5, 3.2], WASO −12.7 [−29.1, 4.3]; B2 − R6 TST −8.6 [−24.4, 7.3], WASO −7.1 [−23.8, 9.2]. Width: R4 − R3 TST −22.3 [−25.9, −18.5]; B2 − R6 TST −14.0 [−17.7, −10.2], WASO −9.3 [−12.6, −6.1].

**C7 Cửa sổ D3.** 0 trường hợp dự phòng; median 75% thời gian PSG nằm trong cửa sổ; 184/1761 (Test 51/528) đêm có < 50% PSG trong cửa sổ. B2: TST 0.900 [0.871, 0.922], width 201.3, Winkler 291.9; WASO 0.894, 156.3, 237.2. So với tái lập: B2 width TST −5.6 [−9.1, −2.1], WASO −8.2 [−10.6, −5.6]; Winkler TST +3.3 [−8.9, 18.5], WASO −3.7 [−17.1, 9.1]; McNemar TST 16/14 p = 0.86, WASO 26/14 p = 0.081. Cam kết 5 không kích hoạt (coverage trong [0.85, 0.95], width không tăng).

**C8 Thiết kế giai thừa ES (Test; B4 − B1).** Không dịch, sàn chung (B4): B1 0.948, B4 0.974 (+0.025). Không dịch, sàn riêng: B1 0.978, B4 0.975 (−0.003). Dịch, sàn chung (C1a): 0.930 / 0.951 (+0.021). Dịch, sàn riêng (C1b): 0.964 / 0.949 (−0.015). B3 0.754 trong mọi ô. Theo cam kết: thứ hạng B1/B4 đảo chiều theo sàn chuẩn hoá, không kết luận về cấu trúc thời gian. (ES lấy mẫu con nmax = 1000 nên dao động Monte Carlo ≈ 0.001: B1 tái lập 0.947 so với 0.948 đã lưu.)

**Kiểm tra cam kết 2.** Không biến thể 90% nào đạt ≤ 90 / ≤ 60 min: nhỏ nhất R5 TST 200.7, R4 WASO 157.8, D3 B2 201.3 / 156.3, C4 B2 211.1 / 177.6. Kết luận chính giữ nguyên.

# 21_rev10_descriptives.py — kết quả (2026-12-05; khai báo trước khi chạy)
Output: results/route2_review/rev10_descriptives.json.

**E1 D3 theo tỉ lệ PSG trong cửa sổ.** < 0.5 (n = 51): B2 TST coverage 0.863 [0.743, 0.932], MAE 75.2, median width 231.4, Winkler 348.5; WASO 0.902 [0.790, 0.957], MAE 65.8, width 229.5, Winkler 346.2. ≥ 0.5 (n = 477): B2 TST 0.904 [0.874, 0.927], MAE 49.9, width 198.6, Winkler 285.8; WASO 0.893, MAE 44.0, width 151.0, Winkler 225.6. C0 < 0.5: TST 0.843, WASO 0.824 [0.697, 0.904]. Theo cam kết: CI của B2 ở nhóm < 0.5 vẫn chứa 0.90, nên không ghi "thấp hơn rõ"; báo mô tả rằng sai số và độ rộng lớn hơn ở nhóm này.

**E2 D3 điểm phân phối chung.** ES B4 − B3 +0.230 [0.183, 0.279]; B4 − B1 −0.028 [−0.039, −0.018]. VS B4 − B3 +0.023 [−0.002, 0.048]; B4 − B1 −0.001 [−0.016, 0.014]. B4 − B3 về ES dương, nên câu kết luận về HMM (theo ES) giữ được.

**E3 Khoảng rỗng.** 0 trong mọi per_night đã lưu (chính, D1, D2, D3, tái lập, sensitivity). Độ rộng nhỏ nhất: chính 83.7 (C0 WASO), D2 68.4.

**E4 Khoảng hẹp nhất sau khi cắt tại 0 (6 phương pháp, phân tích chính).** TST 115.7 (B2); WASO 71.5 (B4). Không khoảng nào đạt tiêu chí.
