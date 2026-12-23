# dpd-lab — Distance Profile Distance hierarchy vs Gromov–Wasserstein, exact trên không gian nhỏ

Lab mô phỏng chính xác (thư viện chuẩn Python, số học `Fraction`) lấy cảm hứng từ
Hur–Khoo–Wang, *Distance Profile Distance Hierarchy for Gromov–Wasserstein*
(arXiv:2612.37398, nộp 22/12/2026). **Chỉ abstract được đọc**: định nghĩa dưới đây là
mô hình lab tự tái dựng tường minh, không phải định nghĩa hình thức của tác giả;
chứng minh hierarchy hội tụ về bilinear relaxation, tính metric của DPD bậc 2 trong
trường hợp tổng quát, PairDP matching và mọi thí nghiệm của tác giả **không** được
tái lập ở đây. Mọi con số trong README đều do benchmark của repo này tính ra.

## Mô hình lab

- Không gian: ma trận khoảng cách `n × n` thỏa tiên đề metric, độ đo đều, hai không
  gian cùng cỡ `n`.
- `GW(X,Y) = min_p (1/n²) Σ_{i,j} |X[i][j] − Y[p i][p j]|` trên các hoán vị `p`
  (coupling hoán vị; đây là định nghĩa dùng xuyên suốt lab).
- Profile bậc `k` của bộ điểm tham chiếu `t = (t₁,…,t_k)` là luật kinh nghiệm, theo
  điểm ngẫu nhiên đều `x`, của vector `(d(x,t₁),…,d(x,t_k))` trong `R^k` với metric
  nền L1.
- `DPD_k(X,Y) = min_p` trung bình trên mọi `n^k` bộ tham chiếu `t` của
  `W1(profile_X(t), profile_Y(p∘t))`, với `W1` exact qua thuật toán Hungarian
  (kiểm chứng bằng oracle liệt kê hoán vị và oracle sắp xếp 1 chiều).

Hai hệ quả chứng minh trực tiếp được trong mô hình này:

1. **Hierarchy chuẩn hoá không giảm và bị chặn bởi GW:**
   `DPD₁ ≤ DPD₂/2 ≤ DPD₃/3 ≤ … ≤ GW`. Vế phải: ghép các atom của profile theo chính
   `p` cho chi phí đúng `k·GW`-objective tại `p`. Vế trái: W1 của luật joint ít nhất
   bằng tổng W1 của `k+1` luật marginal (coupling tối ưu của joint cảm sinh coupling
   cho từng marginal), và mỗi profile bậc `k` xuất hiện đúng `k+1` lần khi lấy
   marginal của mọi bộ bậc `k+1`, nên `DPD_{k+1} ≥ (k+1)·DPD_k` tại mọi `p`.
2. **DPD₁ có thể bằng 0 giữa hai không gian không đẳng cấu** (ví dụ dưới), nên bậc 1
   không phải metric modulo đẳng cự; bậc 2 trong mọi census của lab thì phân biệt
   được (xem phát hiện 3), phù hợp định tính với khẳng định abstract về bậc 2 nhưng
   không phải chứng minh tổng quát.

## Phát hiện chính (số exact từ `benchmarks/bench.py`)

1. **Ví dụ mù của bậc 1:** `K_{3,3}` và lăng trụ tam giác (triangular prism) đều
   3-regular, đường kính 2, mọi điểm có cùng profile bậc 1 `{0,1,1,1,2,2}`, nên
   `DPD₁ = 0` trong khi `GW = 2/9` và hai không gian không đẳng cấu (một bên có tam
   giác, một bên không). Bậc 2 nhìn thấy ngay: `DPD₂ = 8/27`, chuẩn hoá
   `DPD_k/k = 0, 4/27, 4/27, 44/243` cho `k = 1..4`, tiến về `GW = 2/9` từ dưới.
2. **DPD₁ đã rất chặt trong census ngẫu nhiên, DPD₂/2 chặt hơn rõ:** tỉ lệ
   `DPD₁/GW` trung bình 0,906 (đồ thị n=5, 190 cặp), 0,882 (cây n=6), 0,869
   (đường thẳng n=6); `(DPD₂/2)/GW` trung bình 0,965 / 0,965 / 0,973, min 0,733.
   Không vi phạm tính đơn điệu chuẩn hoá nào (đúng như chứng minh marginal ở trên).
3. **Bậc 2 phân biệt đẳng cấu trong census:** 0 cặp không đẳng cấu nào có `DPD₂ = 0`
   trong 322 cặp census; ngược lại `DPD₁ = 0 < GW` cũng không xuất hiện trong census
   ngẫu nhiên — điểm mù của bậc 1 cần cấu trúc đối xứng cao như ví dụ 1, không phải
   hiện tượng generic.
4. **Họ cấu trúc: DPD₁ = GW đúng tuyệt đối ở 22/28 cặp** (cycle/path/star/complete/
   K33/prism/grid/line, n=6). Các cặp hụt đều chứa star hoặc cặp mù K33–prism:
   cycle–star tỉ lệ 0,700 → 0,850 ở bậc 2; path–star 0,812 → 0,917;
   prism–star 0,750 → 0,833; K33–prism 0 → 0,667. So với không gian complete,
   `DPD₁ = GW` và `DPD₂ = 2·GW` luôn đúng (profile hằng ép đẳng thức).
5. **Bất đẳng thức tam giác:** 0 vi phạm / 1.320 bộ ba cho cả GW, DPD₁, DPD₂
   (metric đồ thị n=5) — bằng chứng census, không phải chứng minh.
6. **Matching điểm:** trên lưới n=6 bị hoán vị + jitter, accuracy của profile
   matching bậc 1 chỉ 0,861 ngay cả khi không nhiễu (profile trùng nhau gây hòa),
   trong khi objective DPD₂ và GW khôi phục đúng 1,000 ở jitter 0 và 1/2;
   jitter 1: profile 0,403 / DPD₂ 0,556 / GW 0,653; jitter 2 (nhiễu phá cấu trúc):
   0,188 / 0,250 / 0,194 — DPD₂ nhỉnh hơn GW ở mức nhiễu cực lớn trong mẫu này
   (24 trial/mức, cần mẫu lớn hơn để kết luận). Trên cycle6 tự hoán vị, DPD₁ hòa
   cả 720 hoán vị còn DPD₂/GW hòa đúng 12 tự đẳng cấu.
7. **Nhiễu loạn:** scale cả hai không gian nhân đúng hệ số cho mọi đại lượng;
   outlier xa (100 → 5) và nhân đôi một điểm (pseudometric) đều cho
   `DPD₁ = DPD₂/2 = GW` đúng tuyệt đối trong các ví dụ đường thẳng đã kiểm —
   profile bậc 1 không bỏ sót gì khi cấu trúc là một chiều.
8. **Chi phí exact:** n=7, GW 0,021s / DPD₁ 0,030s / DPD₂ 0,768s trên máy này;
   DPD₂ đắt hơn GW khoảng một bậc độ lớn ở quy mô này vì ma trận W1 giữa
   `n²` profile cặp, dù đã khử trùng profile giống nhau và cache W1.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 8 bảng, ~2 phút trên máy chia sẻ CPU
```

Chỉ dùng thư viện chuẩn Python 3. Seed cố định trong benchmark và test.

## Giới hạn và hướng tiếp

- Chỉ độ đo đều, cùng cỡ `n`, coupling hoán vị; chưa có coupling tổng quát/LP,
  trọng số không đều, hay hai không gian khác cỡ.
- Chưa đọc toàn văn: định nghĩa DPD bậc k, chuẩn hoá, PairDP và điều kiện
  conditionally negative definite của tác giả chưa đối chiếu.
- Hướng v0.2: đọc toàn văn đối chiếu định nghĩa; coupling LP cho trọng số không
  đều; profile kernel nhiệt trên đồ thị; matching PairDP kiểu LP nới lỏng so với
  objective DPD₂ exact; census mọi metric đồ thị n=6 kiểm `DPD₂ = 0 ⟺` đẳng cấu;
  giới hạn `DPD_k/k` khi `k → ∞` trên họ cấu trúc.

## English summary

Exact small-space lab (stdlib Python, `Fraction` arithmetic) inspired by
Hur–Khoo–Wang, *Distance Profile Distance Hierarchy for Gromov–Wasserstein*
(arXiv:2612.37398; abstract only — definitions here are the lab's own explicit
reconstruction, and the authors' proofs/experiments are not reproduced).
For uniform metric spaces of equal size, `DPD_k` averages exact `W1` distances
between order-`k` distance-profile laws over reference tuples, minimised over
permutations. In this model the normalised hierarchy `DPD_k/k` is provably
nondecreasing and bounded above by GW (marginal argument). Headline example:
`K_{3,3}` vs the triangular prism has `DPD_1 = 0` but `GW = 2/9`, while
`DPD_2 = 8/27`. Across random censuses `DPD_1/GW` averages 0.87–0.91 and
`(DPD_2/2)/GW` averages 0.965–0.973, with no non-isomorphic pair at `DPD_2 = 0`;
profile-only matching is visibly weaker than the DPD₂ objective under jitter.

MIT License. Tác giả: Ly Ly.
