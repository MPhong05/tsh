# IMPLEMENTATION PLAN: Phylogenetic Tree Workbench (UPGMA vs. WPGMA vs. Neighbor-Joining)

## 1. Mục tiêu & Kiến trúc hệ thống

Xây dựng bộ công cụ nghiên cứu và trực quan hóa bằng Python phục vụ đề tài so sánh **UPGMA**, **WPGMA** và **Neighbor-Joining (NJ)** trên toàn bộ pipeline **A1–A8**.

* **Ngôn ngữ & Stack:** Python 3.11+, `numpy`, `pandas`, `scipy`, `biopython`, `streamlit`, `plotly`, `pytest`, `ruff`.
* **Nguyên tắc kiến trúc:**
* Tách biệt hoàn toàn **tầng lõi tính toán (`src/phylo/`)** khỏi **tầng giao diện (`app/`)**. Tuyệt đối không import `streamlit` hay `plotly` bên trong `src/phylo/`.
* Mọi thuật toán lõi (**p-distance, Jukes–Cantor, UPGMA, WPGMA, NJ, Robinson–Foulds, JC69 Simulator**) phải **tự cài đặt từ đầu**; `Biopython` và `SciPy` chỉ dùng cho đối chiếu kiểm thử (A4) và kiểm định thống kê (A8).
* Đảm bảo tái lập thí nghiệm bằng `numpy.random.Generator` với `seed` tường minh.
* Giao diện người dùng bằng tiếng Việt, hỗ trợ xuất biểu đồ vector (SVG/PNG) và bảng số liệu (CSV) để đưa thẳng vào báo cáo.



---

## 2. Cấu trúc thư mục dự án

```text
phylo-workbench/
├── PLAN.md
├── pyproject.toml                 # Khai báo dependencies, ruff & pytest config
├── data/
│   ├── samples/
│   │   ├── clock_equal.fasta      # Bộ mẫu tốc độ tiến hóa đồng đều
│   │   ├── non_clock_fast.fasta   # Bộ mẫu vi phạm đồng hồ phân tử (UPGMA sai, NJ đúng)
│   │   └── 16s_rrna_demo.fasta    # 8-12 chuỗi 16S rRNA đã gióng hàng (MSA)
│   └── results/                   # Nơi xuất CSV/JSON benchmark A5-A8
├── src/
│   └── phylo/
│       ├── __init__.py
│       ├── models.py              # Dataclasses: SequenceRecord, TreeNode, MergeStep, TreeResult
│       ├── io_fasta.py            # Đọc/làm sạch/chuẩn hóa FASTA, thống kê gap (A1)
│       ├── distance.py            # p-distance & Jukes-Cantor, xử lý gap & biên (A2)
│       ├── tree_utils.py          # Xuất Newick, unrooting, splits, ma trận patristic
│       ├── algorithms.py          # UPGMA, WPGMA, Neighbor-Joining kèm trace từng bước (A3)
│       ├── metrics.py             # Robinson-Foulds, nRF, đo perf_counter & tracemalloc (A6)
│       ├── simulator.py           # Sinh cây clock/non-clock & mô phỏng tiến hóa JC69 (A5)
│       └── benchmark.py           # Chạy quét lưới (n, L, sigma, R) & kiểm định Wilcoxon (A7-A8)
├── app/
│   ├── main.py                    # Entrypoint Streamlit (4 phân hệ)
│   ├── plotting.py                # Vẽ Plotly: Heatmap, Phylogram/Cladogram, Boxplot, Curves
│   └── components/
│       ├── tab_data.py            # Tab 1: Dữ liệu & Ma trận khoảng cách (A1-A2)
│       ├── tab_reconstruct.py     # Tab 2: Dựng cây, Step-by-step & Đối chiếu Biopython (A3-A4)
│       ├── tab_compare.py         # Tab 3: So sánh đối đầu 2 thuật toán (A6)
│       └── tab_simulation.py      # Tab 4: Phòng thí nghiệm mô phỏng & thống kê (A5, A7, A8)
└── tests/
    ├── test_distance.py           # Kiểm thử tính tay & biên p >= 0.75
    ├── test_algorithms.py         # Kiểm thử ví dụ tính tay & đối chiếu Biopython/SciPy (A4)
    ├── test_metrics.py            # Kiểm thử unrooting & Robinson-Foulds
    └── test_simulator.py          # Kiểm thử bảo toàn tính ultrametric / additive & seed

```

---

## 3. Đặc tả cấu trúc dữ liệu lõi (`src/phylo/models.py`)

Agent cần định nghĩa chặt chẽ các dataclass sau trước khi viết logic để mọi module giao tiếp nhất quán:

```python
from dataclasses import dataclass, field
import numpy as np

@dataclass
class SequenceRecord:
    id: str
    description: str
    sequence: str

@dataclass
class TreeNode:
    name: str
    children: list[tuple["TreeNode", float]] = field(default_factory=list)  # (child_node, branch_length)
    height: float = 0.0                                                     # dùng cho UPGMA/WPGMA
    is_leaf: bool = False

@dataclass
class MergeStep:
    step_index: int
    active_labels: list[str]
    distance_matrix: np.ndarray
    q_matrix: np.ndarray | None            # Chỉ có ở Neighbor-Joining
    merged_pair: tuple[str, str]
    new_node_label: str
    branch_lengths: tuple[float, float]
    formula_note: str                      # Diễn giải ngắn phép tính cho UI step-by-step

@dataclass
class TreeResult:
    algorithm: str                         # "UPGMA" | "WPGMA" | "NJ"
    root: TreeNode
    is_rooted: bool
    newick: str
    steps: list[MergeStep]
    runtime_ms: float
    peak_memory_kb: float

```

---

## 4. Lộ trình triển khai theo từng Phase

### Phase 1: Khởi tạo dự án & Tiền xử lý FASTA (A1)

* **Files cần tạo:** `pyproject.toml`, `src/phylo/models.py`, `src/phylo/io_fasta.py`, `data/samples/*.fasta`.
* **Yêu cầu chức năng:**
* Viết parser đọc file/chuỗi FASTA chuẩn, chuyển in hoa, kiểm tra các chuỗi sau gióng hàng có cùng độ dài.
* Cung cấp hàm làm sạch: cắt hai đầu thừa có tỷ lệ gap vượt ngưỡng (`trim_ends(records, max_gap_ratio=0.5)`), thống kê số chuỗi, độ dài gióng hàng, tỷ lệ ký tự `-` và ký tự mơ hồ (`N`, IUPAC).
* Tạo sẵn 3 bộ dữ liệu mẫu trong `data/samples/` (bao gồm 1 bộ tốc độ đều và 1 bộ có 1 nhánh tiến hóa nhanh khiến UPGMA gộp sai còn NJ gộp đúng).


* **Nghiệm thu:** Đọc sạch cả 3 file mẫu, báo lỗi rõ ràng khi FASTA sai định dạng hoặc lệch độ dài.

### Phase 2: Bộ máy tính khoảng cách di truyền (A2)

* **Files cần tạo:** `src/phylo/distance.py`, `tests/test_distance.py`.
* **Yêu cầu toán học & biên:**
* Hàm `compute_distance_matrix(records, metric="jc", gap_mode="pairwise", strict_jc=False)`:
* `gap_mode="pairwise"`: chỉ bỏ cột có `-` hoặc ký tự ngoài `{A, C, G, T}` ở từng cặp `(i, j)`.
* `gap_mode="complete"`: loại bỏ toàn bộ cột chứa ký tự ngoài `{A, C, G, T}` trên mọi chuỗi trước khi tính.
* `p-distance`: $p = n_{\text{diff}} / L_{\text{valid}}$. Nếu $L_{\text{valid}} = 0$, ném `ValueError`.
* `Jukes–Cantor`: $d_{\text{JC}} = -\frac{3}{4}\ln\left(1 - \frac{4}{3}p\right)$.


* **Xử lý trường hợp biên $p \ge 0.75$:** Khi `strict_jc=True` thì ném `ValueError`; khi `strict_jc=False` thì gán `np.nan` hoặc `np.inf` kèm danh sách cảnh báo (`warnings`) để UI hiển thị banner cảnh báo thay vì crash.
* Kết quả trả về ma trận đối xứng đường chéo 0, kèm metadata thống kê số cột hợp lệ và cảnh báo.


* **Nghiệm thu:** `pytest tests/test_distance.py` pass 100%, bao phủ chuỗi giống hệt ($p=0$), khác hoàn toàn ($p=1$), biên $p=0.75$, và so sánh pairwise vs. complete deletion.

### Phase 3: Tự cài đặt UPGMA, WPGMA, Neighbor-Joining & Newick (A3)

* **Files cần tạo:** `src/phylo/algorithms.py`, `src/phylo/tree_utils.py`.
* **Yêu cầu thuật toán:**
* **UPGMA:** Chọn cặp $(i, j)$ có $d(i, j)$ nhỏ nhất; $h(u) = d(i, j)/2$; nhánh xuống $i, j$ lần lượt là $h(u) - h(i)$ và $h(u) - h(j)$; cập nhật $d(u, k) = \frac{\vert{}i\vert{}d(i, k) + \vert{}j\vert{}d(j, k)}{\vert{}i\vert{} + \vert{}j\vert{}}$.
* **WPGMA:** Tương tự UPGMA nhưng cập nhật $d(u, k) = \frac{d(i, k) + d(j, k)}{2}$.
* **Neighbor-Joining:** Với $N$ lớn hơn 2:
* $r_i = \sum_{k=1}^{N} d(i, k)$
* $Q(i, j) = (N - 2) d(i, j) - r_i - r_j$
* $\delta(i, u) = \frac{1}{2} d(i, j) + \frac{r_i - r_j}{2(N - 2)}$, $\delta(j, u) = d(i, j) - \delta(i, u)$
* $d(u, k) = \frac{d(i, k) + d(j, k) - d(i, j)}{2}$
* Tùy chọn `clamp_negative_branches: bool = False` (mặc định giữ nguyên để khớp lý thuyết/Biopython, cho phép bật kẹp về 0 khi vẽ hình nếu cần).
* Khi còn 2 nút cuối $(x, y)$, nối trực tiếp với cạnh dài $d(x, y)$ và tạo cấu trúc cây không gốc chuẩn (nút gốc bậc 3 khi xuất Newick).


* Mỗi bước lặp phải ghi đầy đủ `MergeStep` (kèm bản sao ma trận $D$ và ma trận $Q$ ở bước đó).
* `tree_utils.py`:
* `to_newick(node, precision=6)`: xuất chuỗi Newick chuẩn kết thúc bằng `;`.
* `extract_unrooted_splits(root)`: quy cây có gốc về không gốc (loại bỏ nút gốc bậc 2, gộp hai nhánh con thành một cạnh duy nhất), trả về tập `frozenset` các bipartition không tầm thường (mỗi phía có ít nhất 2 lá).
* `patristic_distance_matrix(root, labels)`: tính lại khoảng cách giữa mọi cặp lá dọc theo các cạnh cây.




* **Nghiệm thu:** Chạy đúng trên ví dụ tính tay 4×4 (ultrametric và additive non-ultrametric), chuỗi Newick đọc được bởi `Bio.Phylo.read(StringIO(newick), "newick")`.

### Phase 4: Metric đánh giá & Kiểm định đối chiếu Biopython / SciPy (A4, A6)

* **Files cần tạo:** `src/phylo/metrics.py`, `tests/test_algorithms.py`, `tests/test_metrics.py`.
* **Yêu cầu chức năng:**
* `robinson_foulds(tree1, tree2)` trả về:
* `rf`: kích thước hiệu đối xứng giữa hai tập split không gốc.
* `max_rf`: tổng số split không tầm thường của hai cây.
* `nrf`: `rf / max_rf` (trả về `0.0` nếu `max_rf == 0`).
* `shared_splits`, `only_in_tree1`, `only_in_tree2` (phục vụ tô màu nhánh khác biệt trên UI).


* Wrapper `profile_algorithm(fn, *args, **kwargs)` đo thời gian bằng `time.perf_counter()` (ms) và bộ nhớ đỉnh bằng `tracemalloc` (KB).
* **Kiểm thử đối chiếu tự động (A4):**
* So sánh **UPGMA** và **NJ** tự cài với `Bio.Phylo.TreeConstruction.DistanceTreeConstructor` (kiểm tra `RF == 0` và sai số ma trận patristic nhỏ hơn `1e-6` trên ma trận không đồng hạng).
* So sánh **WPGMA** tự cài với `scipy.cluster.hierarchy.linkage(condensed_dm, method="weighted")` (lưu ý: `Biopython` không tích hợp sẵn WPGMA, nên dùng `SciPy` và ví dụ tính tay làm chuẩn đối chiếu).




* **Nghiệm thu:** Toàn bộ test đối chiếu với Biopython và SciPy đạt `PASSED`.

### Phase 5: Bộ mô phỏng tiến hóa JC69 & Thí nghiệm thống kê (A5, A7, A8)

* **Files cần tạo:** `src/phylo/simulator.py`, `src/phylo/benchmark.py`, `tests/test_simulator.py`.
* **Yêu cầu chức năng:**
* **Sinh cây thật $T_{\text{true}}$ (`generate_random_tree`):**
* Sinh cây nhị phân có gốc gồm $n$ lá (quá trình Yule / gộp ngẫu nhiên) có chiều cao đồng nhất $H$ (ultrametric — đồng hồ phân tử).
* Khi `sigma` lớn hơn 0 (vi phạm đồng hồ phân tử): nhân độ dài mỗi cạnh với hệ số tốc độ $s_e \sim \text{LogNormal}(0, \sigma^2)$ (chuẩn hóa trung bình về 1 để tổng độ dài cây ổn định).


* **Tiến hóa chuỗi DNA theo JC69 (`simulate_sequences`):**
* Sinh chuỗi tổ tiên độ dài $L$ đồng đều trên `{A, C, G, T}`.
* Duyệt từ gốc xuống lá; qua cạnh dài $t$, mỗi vị trí giữ nguyên với xác suất $P_{\text{same}} = \frac{1}{4} + \frac{3}{4} e^{-\frac{4}{3}t}$ và chuyển đều sang 1 trong 3 base còn lại với xác suất $\frac{1 - P_{\text{same}}}{3}$. Vector hóa hoàn toàn bằng NumPy để chạy nhanh khi $L$ lớn.


* **Batch Benchmark (`run_benchmark`):**
* Quét tham số theo danh sách `(n_taxa, seq_length, sigma)` với $R$ lần lặp mỗi cấu hình, dùng cùng bộ chuỗi mô phỏng cho cả 3 thuật toán (thiết kế ghép cặp).
* Tính các chỉ số tổng hợp: Mean, Std, Median, IQR của `nRF`, tỷ lệ tái dựng đúng tuyệt đối (`RF == 0`), runtime trung bình, bộ nhớ đỉnh trung bình.
* Chạy kiểm định ghép cặp phi tham số **Wilcoxon signed-rank test** (`scipy.stats.wilcoxon`) so sánh cặp (NJ vs. UPGMA, NJ vs. WPGMA, UPGMA vs. WPGMA). Xử lý an toàn trường hợp mọi hiệu số bằng 0 (tránh lỗi SciPy).




* **Nghiệm thu:** Khi `sigma = 0` và `L = 2000`, cả 3 thuật toán đạt `nRF` gần 0; khi `sigma = 1.0` và `L = 2000`, NJ đạt `nRF` thấp vượt trội so với UPGMA/WPGMA với p-value có ý nghĩa thống kê.

### Phase 6: Giao diện nghiên cứu tương tác (`app/`)

* **Files cần tạo:** `app/plotting.py`, `app/components/tab_*.py`, `app/main.py`.
* **Thiết kế bố cục 4 Tab trực quan bằng Streamlit + Plotly:**

| Tab | Phạm vi đề tài | Thành phần UI & Biểu đồ chính |
| --- | --- | --- |
| **1. Dữ liệu & Khoảng cách** | A1, A2 | Upload FASTA / chọn 3 mẫu sẵn; bảng thống kê gap & nút cắt đầu thừa; tùy chọn `p-distance` / `Jukes–Cantor` & `pairwise` / `complete`; cảnh báo biên $p \ge 0.75$; **Plotly Heatmap** tương tác + nút tải CSV ma trận. |
| **2. Dựng cây & Step-by-step** | A3, A4 | Chọn thuật toán; thanh trượt duyệt từng `MergeStep` (tô màu ô nhỏ nhất trên bảng $D$ và bảng $Q$, hiện công thức độ dài nhánh); **vẽ cây Plotly** hỗ trợ đổi chế độ **Phylogram / Cladogram** (zoom, hover xem độ dài nhánh, tải SVG/PNG); khung chuỗi **Newick** có nút copy; **huy hiệu kiểm định tự động với Biopython / SciPy** (hiện RF & sai số patristic). |
| **3. So sánh đối đầu** | A6 | Chọn 2 thuật toán đặt cây song song cạnh nhau; thẻ KPI (RF, nRF, tỷ lệ split trùng khớp, thời gian chạy, bộ nhớ đỉnh); bảng liệt kê các split giống/khác nhau sau khi quy về cây không gốc. |
| **4. Phòng thí nghiệm mô phỏng** | A5, A7, A8 | Panel cấu hình $n$, $L$, $\sigma$, $R$, `seed` và nút chạy thí nghiệm có thanh tiến trình; **Boxplot** so sánh nRF; **Line chart** độ chính xác theo $\sigma$ và $L$; **Line chart** thời gian/bộ nhớ theo $n$; bảng kết quả **Wilcoxon** + nút tải trọn bộ CSV kết quả. |

* **Lưu ý vẽ cây bằng Plotly (`app/plotting.py`):**
* Tự tính tọa độ `(x, y)` cho từng nút (layout hình chữ nhật vuông góc chuẩn phylogenetic tree): lá phân bố đều theo trục `y`, nút cha lấy `y` bằng trung bình `y` các con; trục `x` theo độ dài nhánh tích lũy (**Phylogram**) hoặc theo độ sâu bước nhảy căn đều đầu lá (**Cladogram**).
* Với cây không gốc của NJ: hỗ trợ thêm chế độ **Midpoint rooting** chỉ để hiển thị gọn trên layout chữ nhật (ghi chú rõ trên tiêu đề là chỉ để trực quan hóa, topology đánh giá vẫn là không gốc), hoặc vẽ thêm chế độ **Radial / Unrooted layout**.



---

## 5. Quy tắc vận hành dành cho Antigravity

Dán kèm khối lệnh này khi bắt đầu phiên làm việc với Antigravity:

```text
Hãy triển khai dự án theo đúng tài liệu PLAN.md. Tuân thủ nghiêm ngặt các quy tắc sau:
1. Làm lần lượt từng Phase từ Phase 1 đến Phase 6. Sau mỗi Phase, chạy `pytest` và `ruff check .` để xác nhận toàn bộ test và lint đều xanh trước khi sang Phase tiếp theo.
2. Không sử dụng hàm dựng cây của Biopython hoặc SciPy bên trong `src/phylo/algorithms.py` — chỉ dùng chúng trong `tests/` và khối kiểm định đối chiếu ở Tab 2.
3. Không sửa đổi hoặc bỏ qua test để né lỗi; nếu kết quả đối chiếu Biopython sai lệch (ví dụ do tie-breaking hoặc nhánh âm), phải phân tích nguyên nhân và ghi rõ quy ước xử lý.
4. Giữ code sạch, có type hints đầy đủ, docstring ngắn gọn, giao diện Streamlit hoàn toàn bằng tiếng Việt và không chứa dữ liệu giả cứng (hardcoded fake results).
5. Sau khi hoàn tất Phase 6, chạy thử `streamlit run app/main.py` để xác minh không có lỗi runtime khi chuyển qua lại cả 4 tab.

```
