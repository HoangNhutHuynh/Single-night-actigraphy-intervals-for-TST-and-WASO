# Nhật ký phát triển Lộ trình 2 (chỉ Train, 883 người) — ghi trước khi viết FREEZE.md

## Lần 1 — 01/12/2026, `08_route2_models.py --mode dev` (và `--light`)
- Epoch model OOF: κ 0,379, AUROC 0,786; temperature 1,15. Thêm ánh sáng: κ 0,386 (không đáng kể).
- Coverage 90% đạt ở mọi phương pháp (0,886–0,906).
- TST, độ rộng trung vị / Winkler: B2 (CQR cấp đêm) 206 / 291; B0 (Actiware hiệu chỉnh) 220 / 304; C0 (không thiết bị đeo) 230 / 308; B3 233 / 325; B1 290 / 433; **B4 422 / 581**.
- B4 lệch TST −72 phút; thua B1 và B3 có ý nghĩa ở cả Energy Score và Variogram Score (Holm p ≤ 0,003).
- Chẩn đoán: đặc trưng epoch dùng cửa sổ trượt tới 41 epoch, nên xác suất các epoch liền nhau tương quan mạnh. HMM coi chúng là bằng chứng độc lập → hậu nghiệm quá tự tin và lệch về thức.

## Sửa đổi khai báo TRƯỚC khi chạy (amendment A1)
- Thêm số mũ hạ nhiệt β cho xác suất phát xạ của HMM trong B4: e = (p/prior)^β.
- Lưới khai báo trước: β ∈ {1, 0,5, 0,3, 0,2, 0,1}. Chọn β có Energy Score trung bình thấp nhất trong dev (chỉ Train). Không thử giá trị ngoài lưới.
- B1 không có tham số tương ứng; điều này được nêu rõ trong bài như một lợi thế điều chỉnh dành cho B4.
- Nếu với β tốt nhất B4 vẫn không thắng B1 theo H1, kết luận "cấu trúc thời gian không giúp" được giữ, và không sửa B4 thêm nữa.

## Lần 2 — 01/12/2026, lưới β theo amendment A1 (chỉ Train)
| β | ES B4 | ES B1 | ES B3 | VS B4 | Độ rộng TST B4 | Winkler TST B4 | Lệch TST B4 |
|---|---|---|---|---|---|---|---|
| 1 | 1,405 | 1,013 | 0,785 | 0,416 | 422 | 581 | −72 |
| 0,5 | 1,223 | 0,993 | 0,785 | 0,350 | 381 | 536 | −60 |
| 0,3 | 1,130 | 0,998 | 0,785 | 0,341 | 347 | 500 | −49 |
| 0,2 | 1,073 | 0,998 | 0,785 | 0,341 | 313 | 474 | −39 |
| **0,1** | **1,012** | 0,998 | 0,785 | 0,347 | 302 | 462 | −25 |

- Theo quy tắc (ES thấp nhất): **chọn β = 0,1**. ES giảm đơn điệu tới biên lưới; theo amendment A1 không thử giá trị ngoài lưới.
- Với β = 0,1, B4 so với B1: ES +0,013 [0,004; 0,022] (B4 kém hơn), VS −0,014 [−0,028; −0,001] (B4 tốt hơn).
- B4 so với B3: ES +0,227 (B4 kém hơn rõ), VS −0,008 [−0,030; 0,014] (không khác).
- **Kết luận dev: H1 không được ủng hộ** (B4 kém B3 có ý nghĩa về ES). Theo A1, dừng sửa B4.
- Giá trị gia tăng của thiết bị đeo so với C0 (tuổi, giới, BMI, độ dài REST):
  - B2 − C0, TST: Winkler −16,6 [−30,7; −2,9]; độ rộng −22,9 [−26,2; −19,4] phút.
  - B2 − C0, WASO: Winkler −12,4 [−28,2; 2,8]; độ rộng −5,8 [−9,1; −2,5] phút.
  - B0 (Actiware) − C0, TST: Winkler −4,1 [−18,6; 10,8]; WASO: +18,2 [−1,0; 39,5].
