# FREEZE — Lộ trình 2, pipeline chốt trước khi mở Test

**Ngày:** 01/12/2026. Viết sau khi hoàn tất phát triển trên Train (`DEV_LOG.md`, lần 1–2); tập Cal và Test chưa được dùng cho bất kỳ đánh giá nào.

## Lệnh đánh giá cuối (chạy đúng một lần)
```
python 08_route2_models.py --mode test --confirm-final --beta 0.1
```
Kết quả: `results/route2_test_beta0.1/`. Script tự kiểm tra hash phân vùng, đòi có file này, và từ chối chạy lại nếu kết quả đã tồn tại.

## Các lựa chọn được chốt trong giai đoạn dev
- **β = 0,1** cho B4, chọn theo amendment A1 (Energy Score thấp nhất trên lưới khai báo trước). Không đổi sau khi mở Test.
- Đầu vào chính: chỉ activity counts. Kênh ánh sáng chỉ là ablation (dev: κ 0,379 so với 0,386).
- Một seed (0) cho phân tích chính.

## Chi tiết triển khai chưa ghi trong bản prereg (làm rõ, không đổi giả thuyết)
1. Ma trận chuyển HMM, phân bố ban đầu và prior lớp ước lượng từ nhãn PSG của Train (không phải từ dự đoán out-of-fold).
2. Phát xạ HMM: (p / prior)^β với β = 0,1 (amendment A1).
3. Mô hình cấp đêm B2, B3 và logistic ngưỡng dùng đặc trưng tóm tắt activity của đêm cộng các tổng hợp của mô hình epoch (tổng xác suất ngủ, TST/WASO khi cắt ngưỡng 0,5, entropy trung bình), tính từ dự đoán out-of-fold trên Train. Không dùng tuổi, giới, BMI; các biến này chỉ có trong C0.
4. C0 = CQR (LightGBM phân vị) trên tuổi, giới, BMI và độ dài đoạn REST.
5. Phân bố dự báo cho Energy/Variogram Score của B3 và B0: dự báo điểm cộng toàn bộ vector phần dư (TST, WASO) của tập Cal. Mẫu B1/B4 sau khi co giãn được cắt ở 0.
6. Thêm các phép so ghép cặp B2 − C0 và B0 − C0 (Winkler và độ rộng khoảng, cho TST và WASO) làm phân tích phụ, khai báo ở đây trước khi mở Test.
7. Holm áp dụng cho bốn phép so H1; các phép so khác báo cáo khoảng tin cậy bootstrap không hiệu chỉnh.

## Dự báo từ dev (để đối chiếu, không phải giả thuyết mới)
- H1 nhiều khả năng không được ủng hộ: dev cho B4 kém B3 về Energy Score.
- H3 (độ rộng dùng được): dev cho mọi phương pháp > 200 phút với TST.

## Môi trường
Python; lightgbm 4.7.0 · scikit-learn 1.7.2 · numpy 2.2.6 · pandas 2.3.3 · scipy 1.15.3 (máy ảo kiểm tra; lần chạy chính thức dùng môi trường Windows của tác giả — ghi lại phiên bản khi chạy).

## SHA-256 tại thời điểm chốt
```
958e3f41f287ff832b67c1ce579ec16ccafee1abe74317b9543034391c0aac1d  01_extract_features.py
03b1faaddf3330f3dbbe8fdb18755991028c11e75852e2bded5abc8921c51d30  02_pilot_models.py
039506291680cbbf7394423d2263918e73fe50af5011d3bb542b2f9b80b675a0  03_audit_mesa.py
9f4b19c6316f09db71c8dcbcb79891f2d21815cbe0eff1fe1ffb90c7207bfea8  04_mesa_window_check.py
b696858c43e92a38b2a9e48d8a3bb1b10cb89d0fbb9556f7d60fbcfb267d0da2  05_make_split.py
677cb6a60fe21f6b0558bc45bdc867a47abc230d08f720e33007197a6f956b05  06_verify_split.py
c12a5c82ec374856645369e2d1d6e64d2c15a1b05fdcf70283adc0410ffc099e  07_prep_mesa.py
af2405b095cb4c5d562790c2004d5f9dca592b382c97492af69d546496c33b30  08_route2_models.py
540f381582edb32dd72b011277b1107ba98fee18845c62038d740fa264212c4c  PREREGISTRATION_route2_v1.md
9cea9db4b228494ce844508c2f203aeb8e185b0b21f7437ddd844a3a40991920  DEV_LOG.md
1f3d093ab33b90beba08ff18f15627c17edc72b5c9572cea3a00f111342bcb30  cache_mesa/index.csv
afb33f8c86bfc3c19c03457f47559c21244816305db74b7d9106bead92bdbfe0  splits/route2_split_v1.csv
```
