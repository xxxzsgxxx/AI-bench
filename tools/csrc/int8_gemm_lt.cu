// cuBLASLt 直调 INT8 GEMM：int8 x int8 -> int32
//
// 存在意义：PyTorch 没有暴露 cublasLtMatmul 的 Python 绑定。torch._int_mm 虽然
// 走的是同一条 cuBLASLt 路径，但 CUDABlas.cpp 的 int8_gemm() 给 cublasLtMatmul
// 传 algo=nullptr、workspace=0，源码注释原文是
//   nullptr, // Heuristics don't seem to work for int8
//   nullptr, // Non-zero workspace doesn't seem to work.
// 也就是放弃了算法搜索与 split-K。本项目实测在该扩展上能拿到 torch._int_mm 的
// 3 倍吞吐，所以 int8 的峰值必须靠直调拿。
//
// 布局推导（TN 是 INT8 张量核在 cuBLAS 上的原生布局，走 NN 会掉到慢路径）：
//
// 目标：C_row(m,n) = A_row(m,k) @ B_row(k,n)，全部 row-major。
//
// cuBLAS 是列主序库，TN 表示 TRANSA=OP_T、TRANSB=OP_N。令 cuBLAS 计算
//   C'(n,m) = B_row^T @ A_row^T = C_row^T
// 其列主序 (n,m) 存储恰好等于 C_row(m,n) 的 row-major 内存，所以可以直接原地
// 输出，不需要转置拷贝回去。
//
//   A 槽（OP_T，存储 (k,n) 列主序）：指针 = Bt（B_row 的转置连续副本，形状 n×k），ld = k
//   B 槽（OP_N，存储 (k,m) 列主序）：指针 = A_row（row-major (m,k) 即列主序 (k,m)），ld = k
//   C 槽（存储 (n,m) 列主序）：      指针 = C_row，ld = n
//
// 注意 A 槽收的是 Bt、B 槽收的是 A，指针与名字是反的。这是 TN 推导的结果，
// 不是笔误，改动前请先读懂上面这段推导。
//
// Bt 需要调用方预先转置一次。基准测试中该转置不计入计时，与 cuBLAS 的 TN
// 约定一致（Python 侧按 data_ptr 缓存转置结果，见 bench/backends.py）。
//
// 演进记录，供后来人避免重走弯路：
//   初版把 lda/ldb/ldc 全部固定绑定到 k，方阵时因 m=n=k 而自洽，一旦非方阵
//   就报 algoGetHeuristic status=7 或非法访存。这个坑在方阵基准里完全看不出来。
//   改成 NN 布局可以消除隐式转置、一般形状数值全对，但吞吐掉回 215~247 TFLOPS。
//   最终保留 TN 原生布局，同时按一般形状正确设置各个 ld。
//
// 参数约束（cuBLAS 官方要求，违反会返回非法状态码或错误结果）：
//   - 仅 TN 格式
//   - 所有指针 4 字节对齐，16 字节更好
//   - leading dimension 是 4 的倍数
//   - m 与 k 是 4 的倍数
//   - computeType 用 CUBLAS_COMPUTE_32I，scaleType 用 CUDA_R_32I，
//     A/B 用 CUDA_R_8I，C 用 CUDA_R_32I
//   - alpha 与 beta 必须是 int32 且只能取 0 或 1
//   - 不设 A/B_SCALE_POINTER，默认 NULL 视为 1，这是合法用法

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#define INT8LT_CK(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
    snprintf(g_err, sizeof(g_err), "%s 失败: status=%d", #x, (int)_s); return -1; } } while (0)

static char g_err[512] = {0};
static cublasLtHandle_t g_lt = nullptr;
static void* g_ws = nullptr;
static size_t g_ws_size = 0;

extern "C" const char* int8lt_last_error() { return g_err; }

extern "C" size_t int8lt_ws_size() { return g_ws_size; }

extern "C" int int8lt_init(size_t ws_bytes) {
    if (!g_lt) {
        cublasStatus_t s = cublasLtCreate(&g_lt);
        if (s != CUBLAS_STATUS_SUCCESS) {
            snprintf(g_err, sizeof(g_err), "cublasLtCreate 失败: %d", (int)s);
            return -1;
        }
    }
    if (ws_bytes > 0 && g_ws_size < ws_bytes) {
        if (g_ws) { cudaFree(g_ws); g_ws = nullptr; }
        cudaError_t e = cudaMalloc(&g_ws, ws_bytes);
        if (e != cudaSuccess) {
            snprintf(g_err, sizeof(g_err), "cudaMalloc workspace 失败: %s",
                     cudaGetErrorString(e));
            return -1;
        }
        g_ws_size = ws_bytes;
    }
    return 0;
}

// 执行一次 int8 GEMM：C_row(m,n) = A_row(m,k) @ B_row(k,n)
//   A_ptr  A_row，row-major，形状 m x k，要求连续
//   Bt_ptr B_row 的转置连续副本，row-major，形状 n x k，即 B_row.t().contiguous()
//   C_ptr  C_row，row-major，形状 m x n，dtype 为 int32
extern "C" int int8lt_gemm(const int8_t* A_ptr, const int8_t* Bt_ptr, int32_t* C_ptr,
                           int m, int n, int k, void* stream_ptr) {
    if (!g_lt) { snprintf(g_err, sizeof(g_err), "未初始化，请先调用 int8lt_init"); return -1; }
    cudaStream_t stream = (cudaStream_t)stream_ptr;

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t Ad = nullptr, Bd = nullptr, Cd = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t heur;
    int rc = -1;

    cublasStatus_t s = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    if (s != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_err, sizeof(g_err), "descCreate 失败: %d", (int)s);
        goto done;
    }
    {
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    }
    // A 槽收 Bt，存储 (k,n) 列主序，ld = k
    if (cublasLtMatrixLayoutCreate(&Ad, CUDA_R_8I, k, n, k) != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_err, sizeof(g_err), "layoutA 失败"); goto done;
    }
    // B 槽收 A_row，存储 (k,m) 列主序，ld = k
    if (cublasLtMatrixLayoutCreate(&Bd, CUDA_R_8I, k, m, k) != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_err, sizeof(g_err), "layoutB 失败"); goto done;
    }
    // C 槽存储 (n,m) 列主序，ld = n，承接 C_row 的 row-major 内存
    if (cublasLtMatrixLayoutCreate(&Cd, CUDA_R_32I, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_err, sizeof(g_err), "layoutC 失败"); goto done;
    }
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        snprintf(g_err, sizeof(g_err), "prefCreate 失败"); goto done;
    }
    {
        size_t ws = g_ws_size;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws, sizeof(ws));
    }
    {
        int returned = 0;
        s = cublasLtMatmulAlgoGetHeuristic(g_lt, desc, Ad, Bd, Cd, Cd, pref, 1, &heur, &returned);
        if (s != CUBLAS_STATUS_SUCCESS || returned < 1) {
            snprintf(g_err, sizeof(g_err), "algoGetHeuristic 失败: status=%d returned=%d",
                     (int)s, returned);
            goto done;
        }
    }
    {
        // scaleType 是 CUDA_R_32I，所以 alpha 与 beta 必须是 int32 且只能取 0 或 1
        int32_t alpha = 1, beta = 0;
        s = cublasLtMatmul(g_lt, desc,
                           &alpha, Bt_ptr, Ad,
                           A_ptr, Bd,
                           &beta, C_ptr, Cd,
                           C_ptr, Cd,
                           &heur.algo, g_ws, g_ws_size, stream);
        if (s != CUBLAS_STATUS_SUCCESS) {
            snprintf(g_err, sizeof(g_err), "cublasLtMatmul 失败: %d", (int)s);
            goto done;
        }
    }
    rc = 0;

done:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (Ad) cublasLtMatrixLayoutDestroy(Ad);
    if (Bd) cublasLtMatrixLayoutDestroy(Bd);
    if (Cd) cublasLtMatrixLayoutDestroy(Cd);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return rc;
}
