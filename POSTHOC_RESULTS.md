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
