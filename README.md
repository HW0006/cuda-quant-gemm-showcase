# quant-gemm (showcase)

A hand-written CUDA kernel for symmetric per-channel INT8 quantized matrix
multiplication (GEMM) — the primitive behind quantized LLM inference
(LLM.int8(), SmoothQuant, and similar). Full source is in a private
repository; this page summarizes the approach and results. Happy to walk
through the code live on a call.

## What it does

Matrix multiplication dominates the compute cost of every LLM forward pass.
This project speeds it up by quantizing both operands to INT8 (symmetric,
per-row/per-column scales), running the multiply in integer arithmetic, and
dequantizing the accumulator once at the end — cutting memory traffic ~4x
and using faster integer instructions than floating-point.

**Kernels:** a naive one-thread-per-output baseline, and a tiled kernel
using 32×32×32 shared-memory tiles plus the `__dp4a` intrinsic (4-wide int8
dot product with int32 accumulate, needs compute capability ≥ 6.1). The
tiled kernel stores B's tile transposed in shared memory so both operands
pack contiguously for `__dp4a`, keeping B's global load coalesced.

## Results

Verified on an NVIDIA A10 (compute capability 8.6, CUDA 12.8):

- **Correctness:** naive and tiled kernels agree exactly (same int32
  accumulation). Quantization error vs. an FP32 reference: ~3.6% relative,
  in line with standard INT8 quantization.
- **Throughput** (square GEMM, TOPS), benchmarked against cuBLAS:

| size | naive | tiled | cuBLAS |
|-----:|------:|------:|-------:|
| 512  | 1.73  | 5.30  | 15.20  |
| 1024 | 1.86  | 5.72  | 36.44  |
| 2048 | 1.69  | 5.95  | 49.31  |
| 4096 | 1.44  | 5.08  | 40.20  |

Tiling + `__dp4a` gives a consistent ~3x speedup over the naive kernel.
cuBLAS is still 5–10x ahead — it uses tensor-core (IMMA) paths this project
doesn't implement.

## Limitations / what's not here

- No tensor-core (`mma.sync`/IMMA) path — DP4A only.
- No register tiling (each thread computes one output element, not a tile).
- INT8 only, symmetric quantization only (no INT4, no zero-point).
- Verified on a single GPU architecture (sm_86).

---

# quant-gemm（展示頁）

一個手寫的 CUDA kernel，實作對稱式、逐通道（per-channel）INT8 量化矩陣乘法
（GEMM）——這是量化版大型語言模型推論（如 LLM.int8()、SmoothQuant 等）背後
的核心運算。完整原始碼放在私人儲存庫中，此頁僅摘要方法與結果；若有需要，
歡迎在通話中直接看程式碼。

## 這個專案在做什麼

矩陣乘法是每次 LLM 推論中計算成本最高的運算。這個專案把兩個運算元都量化
成 INT8（對稱式，逐列／逐欄各自的縮放係數），用整數運算相乘，最後只在結
尾做一次反量化——記憶體流量大約減少 4 倍，而且整數運算指令比浮點運算更快。

**Kernel 設計：** 一個「每個輸出一個執行緒」的簡單基準版本，以及一個使用
32×32×32 共享記憶體分塊（tiling）並搭配 `__dp4a` 指令（一次做 4 組 int8
內積並以 int32 累加，需要運算能力 ≥ 6.1）的優化版本。優化版本把 B 的分塊以
轉置方式存進共享記憶體，讓兩個運算元在記憶體中都是連續排列，方便打包給
`__dp4a` 使用，同時讓 B 的全域記憶體讀取保持合併存取（coalesced）。

## 結果

在 NVIDIA A10（運算能力 8.6，CUDA 12.8）上驗證：

- **正確性：** 基準版本與優化版本的結果完全一致（兩者的 int32 累加過程相
  同）。相較於 FP32 參考答案，量化誤差約為 3.6%，符合一般 INT8 量化的預期
  範圍。
- **運算效能**（方陣 GEMM，單位 TOPS），並與 cuBLAS 比較：

| 矩陣大小 | 基準版本 | 優化版本 | cuBLAS |
|-----:|------:|------:|-------:|
| 512  | 1.73  | 5.30  | 15.20  |
| 1024 | 1.86  | 5.72  | 36.44  |
| 2048 | 1.69  | 5.95  | 49.31  |
| 4096 | 1.44  | 5.08  | 40.20  |

分塊處理搭配 `__dp4a` 讓速度穩定提升約 3 倍，優於基準版本。cuBLAS 仍然快
上 5 到 10 倍——它使用了這個專案尚未實作的張量核心（tensor core／IMMA）
運算路徑。

## 限制／尚未涵蓋的部分

- 沒有張量核心（`mma.sync`／IMMA）路徑，只用了 DP4A。
- 沒有暫存器分塊（register tiling，每個執行緒目前只計算一個輸出值）。
- 僅支援 INT8、僅支援對稱量化（沒有 INT4，也沒有零點偏移）。
- 僅在單一 GPU 架構（sm_86）上驗證過。

## References / 參考資料

The kernels were written from scratch in this project. They build on the published work and tools below. Thank you to everyone listed here.
核心程式是在本專案中從零寫成，建立在以下已發表的研究與工具之上。感謝以下每一位作者。

- **INT8 quantized matrix multiply for LLMs:** Tim Dettmers, Mike Lewis, Younes Belkada and Luke Zettlemoyer (2022). *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale.* NeurIPS. https://arxiv.org/abs/2208.07339
- **Activation-aware INT8 quantization:** Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth and Song Han (2023). *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models.* ICML. https://arxiv.org/abs/2211.10438
- **Tools:** NVIDIA's CUDA Toolkit, the `__dp4a` intrinsic and cuBLAS (the speed baseline), documented in the NVIDIA CUDA C++ Programming Guide. https://docs.nvidia.com/cuda/cuda-c-programming-guide/

## Acknowledgements / 致謝

Built by Han Yu (Heidi) Wang in partnership with Claude (Anthropic).
由王涵宇與 Claude（Anthropic）共同打造。

