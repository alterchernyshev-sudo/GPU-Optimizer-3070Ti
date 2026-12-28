#ifndef GPUOPT_H
#define GPUOPT_H
#include <stdint.h>
#ifdef _WIN32
# ifdef GPUOPT_BUILD
#  define GPUOPT_API __declspec(dllexport)
# else
#  define GPUOPT_API __declspec(dllimport)
# endif
#else
# define GPUOPT_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef enum gpuopt_precision {
 GPUOPT_FP32=0, GPUOPT_TF32=1, GPUOPT_FP16=2, GPUOPT_BF16=3, GPUOPT_INT8=4
} gpuopt_precision;
typedef struct gpuopt_context gpuopt_context;
typedef struct gpuopt_result {
 double baseline_ms, selected_ms; /* median GPU time at initial calibration; not wall time */
 uint32_t algorithms_returned, algorithms_verified;
 uint32_t selected_index, cache_hit, tuning_skipped;
} gpuopt_result;
/* One context, one active call at a time. Device must remain current. Workspace <= 128 MiB.
 * Return 0 success; -1 error; -2 unsupported shape/precision (matmul only). Error text is thread-local, valid until next call. */
GPUOPT_API int gpuopt_create(uint64_t workspace_bytes, uint32_t max_candidates, gpuopt_context** out);
GPUOPT_API void gpuopt_destroy(gpuopt_context* ctx);
GPUOPT_API const char* gpuopt_last_error(void);
/* D=A*B, contiguous row-major GPU device buffers, non-overlapping; A[M,K], B[K,N], D[M,N].
 * FP32 and TF32: float in/out; FP16 and BF16: 16-bit input, float output;
 * INT8: signed int8 input, signed int32 output. Only beta=0, alpha=1.
 * Input data must already be ready on the GPU. Synchronous; D complete on return.
 * tune=0 runs the heuristic candidate (A); tune=1 tests candidates and caches the winner.
 * No persistent hardware changes. */
GPUOPT_API int gpuopt_matmul(gpuopt_context* ctx, gpuopt_precision precision,
 uint64_t m,uint64_t n,uint64_t k,const void* a,const void* b,void* d,int tune,
 gpuopt_result* result);
#ifdef __cplusplus
}
#endif
#endif
