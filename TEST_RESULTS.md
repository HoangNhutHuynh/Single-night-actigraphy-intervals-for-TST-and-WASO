# Kết quả Test — Lộ trình 2 (528 người, chạy một lần ngày 01/12/2026, β = 0,1)
Nguồn: `results/route2_test_beta0.1/` (metrics.json, per_night.csv, summary.csv). Pipeline theo `FREEZE.md`.

## Giả thuyết đã đăng ký
| | Kết quả | Kết luận |
|---|---|---|
| H1 (B4 tốt hơn B1 và không kém B3 về ES/VS) | B4 − B1: ES +0,025 [0,015; 0,035], Holm p = 0,002; VS +0,005 [−0,015; 0,026]. B4 − B3: ES +0,219 [0,174; 0,263], Holm p = 0,002; VS +0,019 [−0,009; 0,051] | **Không được ủng hộ** |
| H2 (coverage 90%) | B4: TST 0,909, WASO 0,909; mọi tầng AHI và nhóm chủng tộc ≥ 0,876 | **Đạt** |
| H3 (độ rộng dùng được: TST ≤ 90, WASO ≤ 60 phút) | Hẹp nhất: TST 203 (B2), WASO 166 (B2) | **Không đạt** ở mọi phương pháp |
| H4 (hiệu chuẩn ngưỡng) | Brier B4 − B2: TST<360 +0,017 [0,004; 0,031]; WASO>60 +0,014 [0,005; 0,024]. Slope B4 (TST<360) 0,28 | B4 kém hơn B2 |

## Bảng chính (Test)
| Phương pháp | Cov. TST | Độ rộng TST | Winkler TST | Cov. WASO | Độ rộng WASO | Winkler WASO | ES | VS |
|---|---|---|---|---|---|---|---|---|
| B0 Actiware + hiệu chỉnh | 0,892 | 222 | 300 | 0,913 | 173 | 273 | 0,755 | 0,319 |
| B1 Bernoulli từng epoch | 0,919 | 323 | 414 | 0,905 | 223 | 329 | 0,948 | 0,334 |
| B2 CQR cấp đêm | 0,903 | 203 | 289 | 0,917 | 166 | 241 | — | — |
| B3 conformal đa biến | 0,892 | 229 | 301 | 0,926 | 203 | 266 | 0,754 | 0,320 |
| B4 HMM + FFBS (đề xuất) | 0,909 | 342 | 467 | 0,909 | 211 | 326 | 0,974 | 0,339 |
| C0 không thiết bị đeo | 0,902 | 230 | 310 | 0,886 | 167 | 250 | — | — |

Epoch model trên Test: κ 0,381, AUROC 0,785.

## Quy tắc quyết định đã cam kết
1. B4 không hơn B2 về Winkler TST (+178 [129; 228]) → báo cáo CQR cấp đêm là đủ cho khoảng của từng chỉ số.
3. C0 không kém hơn B4 quá 5% (C0 tốt hơn B4) → giới hạn chính của actigraphy cổ tay cho ước lượng TST từng người.

## Giá trị gia tăng của thiết bị đeo (phân tích phụ khai báo trong FREEZE.md)
| So sánh | TST Winkler | TST độ rộng | WASO Winkler | WASO độ rộng |
|---|---|---|---|---|
| B2 − C0 | −21,4 [−41,1; −0,6] | −22,3 [−26,7; −17,8] | −9,5 [−30,1; 10,6] | +3,3 [−0,7; 7,0] |
| B0 − C0 | −10,1 [−26,7; 7,8] | −11,7 [−15,4; −7,9] | +22,0 [−7,3; 51,7] | +2,9 [−0,3; 6,2] |

AUROC cho TST < 360: C0 0,727; B2 0,718; B4 0,716; B1 0,714.
