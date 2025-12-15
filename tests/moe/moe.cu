#include "moe.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

// Global buffers
static float *x_gpu, *gate_gpu, *expert_bias_gpu, *output_gpu;
static float *router_logits_gpu;
// New buffers for GPU-based Top-K routing
static int *topk_indices_gpu;
static float *topk_weights_gpu;

// Expert weights pointers on device
static float **expert_w1_gpu, **expert_w2_gpu, **expert_w3_gpu;
static float **expert_w1_gpu_ptrs, **expert_w2_gpu_ptrs, **expert_w3_gpu_ptrs;
static int g_num_experts = 0;

// MoE configuration
static const float ROUTED_SCALING_FACTOR = 1.0f;
static const bool NORM_TOPK_PROB = true;
static const bool USE_EXPERT_BIAS = true;

// -------------------------------------------------------------------------
// Helper: SiLU
// -------------------------------------------------------------------------
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

// -------------------------------------------------------------------------
// Kernel 1: Compute Router Logits + TopK Selection + Normalization (Fused)
// -------------------------------------------------------------------------
// Logic:
// 1. Compute logits = x @ gate^T
// 2. Apply Sigmoid
// 3. Select Top-K experts
// 4. Normalize weights
// 5. Store indices and weights
__global__ void router_topk_kernel(const float *x, const float *gate, const float *bias,
                                   float *router_logits, int *topk_indices, float *topk_weights,
                                   int num_tokens, int hidden_size, int num_experts, int num_experts_per_tok) {
    // One thread per token
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (t < num_tokens) {
        // 1. Compute Logits & Sigmoid directly
        // We can't easily store all logits in registers if num_experts is large, 
        // but typically it's small (8, 64). We'll compute and scan on the fly.
        
        // Since we need to sort/select TopK, and num_experts is usually small (e.g. 8),
        // we can iterate. If num_experts is large, we might need shared memory, 
        // but for standard MoE (Mixtral/Grok), simple iteration is acceptable per thread.
        
        // Temporary arrays for finding TopK
        // Assumes num_experts is reasonably small (<= 64). 
        // For larger, this needs shared mem optimization.
        float local_scores[64]; 
        int local_indices[64];

        for (int e = 0; e < num_experts; e++) {
            float sum = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                sum += x[t * hidden_size + h] * gate[e * hidden_size + h];
            }
            // Router Logits
            router_logits[t * num_experts + e] = sum;
            
            // Sigmoid
            float prob = 1.0f / (1.0f + expf(-sum));
            
            // Add Bias if enabled
            if (USE_EXPERT_BIAS && bias != nullptr) {
                // Bias is added to the prob/score for selection, 
                // typically bias is added to logit before sigmoid in standard ML, 
                // but we follow the provided CPU reference logic: (prob + bias)
                prob += bias[e]; 
            }
            
            if (e < 64) {
                local_scores[e] = prob;
                local_indices[e] = e;
            }
        }

        // 2. Select Top-K (Bubble sort / Selection sort for small K)
        // Usually K=2, so simple swap is fastest.
        for (int k = 0; k < num_experts_per_tok; k++) {
            float max_val = -FLT_MAX;
            int max_idx = -1;
            int swap_pos = -1;
            
            // Find max in remaining unsorted
            for (int i = k; i < num_experts; i++) {
                if (local_scores[i] > max_val) {
                    max_val = local_scores[i];
                    max_idx = local_indices[i];
                    swap_pos = i;
                }
            }
            
            // Swap to position k
            if (swap_pos != -1) {
                float temp_score = local_scores[k];
                int temp_idx = local_indices[k];
                local_scores[k] = local_scores[swap_pos];
                local_indices[k] = local_indices[swap_pos];
                local_scores[swap_pos] = temp_score;
                local_indices[swap_pos] = temp_idx;
            }
        }

        // 3. Normalize Top-K Weights
        float sum_weights = 0.0f;
        // Re-calculate raw probability (without bias if bias was used only for selection, 
        // but usually we route with the value used for selection. 
        // Following original CPU code: it uses the `selected_weights` which came from `routing_weights` (pure sigmoid).
        // Let's retrieve pure sigmoid for the selected indices.
        
        for (int k = 0; k < num_experts_per_tok; k++) {
            int expert_idx = local_indices[k];
            float logit = router_logits[t * num_experts + expert_idx];
            float prob = 1.0f / (1.0f + expf(-logit));
            local_scores[k] = prob; // Overwrite with pure probability for normalization
            sum_weights += prob;
        }

        if (NORM_TOPK_PROB && sum_weights > 1e-6f) {
            for (int k = 0; k < num_experts_per_tok; k++) {
                local_scores[k] /= sum_weights;
            }
        }

        // 4. Write to global memory
        for (int k = 0; k < num_experts_per_tok; k++) {
            topk_indices[t * num_experts_per_tok + k] = local_indices[k];
            topk_weights[t * num_experts_per_tok + k] = local_scores[k] * ROUTED_SCALING_FACTOR;
        }
    }
}

// -------------------------------------------------------------------------
// Kernel 2: Batched Expert Execution
// -------------------------------------------------------------------------
// Grid: (num_tokens * num_experts_per_tok)
// Block: threads to handle hidden_dim parallelization (e.g., 256)
// This removes the CPU loop.
__global__ void moe_dispatch_kernel(const float *x, 
                                    const int *topk_indices, const float *topk_weights,
                                    float **w1_ptrs, float **w2_ptrs, float **w3_ptrs,
                                    float *output,
                                    int hidden_size, int expert_hidden_size, 
                                    int num_experts_per_tok) {
    // Each block handles ONE (Token, Expert) pair.
    int job_idx = blockIdx.x; 
    
    // Identify which token and which rank (1st expert, 2nd expert...) this job is for
    int token_idx = job_idx / num_experts_per_tok;
    int k_rank = job_idx % num_experts_per_tok;
    
    // 1. Get Expert ID and Weight
    int expert_idx = topk_indices[job_idx];
    float route_weight = topk_weights[job_idx];
    
    // Get pointers to this expert's weights
    const float *w1 = w1_ptrs[expert_idx];
    const float *w2 = w2_ptrs[expert_idx];
    const float *w3 = w3_ptrs[expert_idx];
    
    const float *x_token = x + token_idx * hidden_size;
    float *out_token = output + token_idx * hidden_size;

    // --------------------------------------------------------------------
    // Phase 1: Compute Hidden Layer (Up Projection) -> Expert_Hidden_Size
    // Gate = SiLU(x @ w1.T) * (x @ w3.T)
    // --------------------------------------------------------------------
    
    // Since expert_hidden_size is large, we loop over it with available threads.
    for (int idx = threadIdx.x; idx < expert_hidden_size; idx += blockDim.x) {
        float val_w1 = 0.0f;
        float val_w3 = 0.0f;
        
        // Dot product: row 'idx' of w1/w3 with x
        // Weights are typically stored [ExpertHidden, Hidden] row-major
        // So w1[idx * hidden_size + i]
        
        // Optimization: Unrolling this loop manually or relying on compiler
        for (int i = 0; i < hidden_size; i++) {
            float in_val = x_token[i];
            val_w1 += w1[idx * hidden_size + i] * in_val;
            val_w3 += w3[idx * hidden_size + i] * in_val;
        }
        
        float hidden_val = silu(val_w1) * val_w3;
        
        // ----------------------------------------------------------------
        // Phase 2: Compute Output Layer (Down Projection) -> Hidden_Size
        // Result += Hidden * w2
        // We can't write directly to global output yet because w2 is [Hidden, ExpertHidden]
        // We need to scatter-add or compute partials.
        // But here we are inside a thread handling 'idx' of hidden layer.
        // We can contribute to the final output.
        // BUT: Multiple threads will try to write to out_token[j].
        // ----------------------------------------------------------------
        
        // Strategy Change:
        // The above approach (Thread per ExpertHidden) makes Phase 2 hard (atomic contention).
        // Better Strategy for Phase 2: Thread per Output Dimension (HiddenSize).
    }
    
    // We need a barrier if we share data, but we don't effectively share here easily without shared mem.
    // Let's use the robust "Thread per Output Dim" approach for the whole calculation?
    // No, Phase 1 outputs 'expert_hidden_size' elements, Phase 2 outputs 'hidden_size'.
    
    // Let's stick to "Thread per Output Dim (Hidden Size)" because that's the final write target.
    // This avoids Atomics on the output, which is crucial for performance.
    
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        float sum_w2 = 0.0f;
        
        // To compute Output[h], we need the full dot product of W2[h, :] and Hidden_State[:].
        // This requires re-computing Hidden_State elements or loading them.
        // Recomputing is expensive.
        // Given constraints (single file, no cublas), let's loop carefully.
        
        for (int d = 0; d < expert_hidden_size; d++) {
            // We need Hidden_State[d] = SiLU(W1[d] @ x) * (W3[d] @ x)
            // This is extremely expensive to recompute for every output pixel.
            
            // --> We MUST compute Hidden_State first and store it in Shared Memory?
            // Shared memory size is limited (e.g. 48KB). Expert Hidden size is large (e.g. 1024-14336).
            // It might not fit.
            
            // Fallback: Use the previous approach (Atomic Add to Global).
            // It's slower than register reduction but faster than Recompute or CPU loop.
            // Let's optimize the Atomic approach.
        }
    }
    
    // Optimized Approach: Two-Pass or Shared Memory Blocking?
    // Let's use the Atomic Add approach but optimized.
    // Each thread computes ONE element of the intermediate hidden state, 
    // and then accumulates its contribution to ALL outputs? No, that's scatter.
    
    // Best "Simple" Kernel:
    // Thread block processes a chunk of Expert_Hidden_Size.
    // 1. Compute chunk of Hidden State.
    // 2. Multiply that chunk by corresponding W2 columns and atomicAdd to output.
    
    for (int d = threadIdx.x; d < expert_hidden_size; d += blockDim.x) {
        // 1. Compute Hidden[d]
        float val_w1 = 0.0f;
        float val_w3 = 0.0f;
        int row_offset = d * hidden_size;
        
        for (int i = 0; i < hidden_size; i++) {
            float xi = x_token[i];
            val_w1 += w1[row_offset + i] * xi;
            val_w3 += w3[row_offset + i] * xi;
        }
        float gate_out = silu(val_w1) * val_w3;
        
        // 2. Accumulate to Output (Projection)
        // W2 is [Hidden, ExpertHidden] (transposed usually?) 
        // Standard LLaMA W2 is [ExpertHidden, Hidden] in weights, but applied as H @ W2.
        // Let's check init: expert_w2 is allocated as [hidden_size * expert_hidden_size].
        // The original cpu reference: `w2[h * expert_hidden_size + d]`. 
        // This means W2 is row-major [Hidden, ExpertHidden].
        
        for (int h = 0; h < hidden_size; h++) {
            // w2 accessing: row h, col d
            float w2_val = w2[h * expert_hidden_size + d];
            float contribution = gate_out * w2_val * route_weight;
            
            atomicAdd(&out_token[h], contribution);
        }
    }
}


void moe_initialize(int batch, int seq_len, int hidden_size, int num_experts, 
                   int num_experts_per_tok, int expert_hidden_size,
                   float *gate, float **expert_w1, float **expert_w2, float **expert_w3, float *expert_bias) {
    g_num_experts = num_experts;
    int num_tokens = batch * seq_len;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, num_tokens * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&gate_gpu, num_experts * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&expert_bias_gpu, num_experts * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, num_tokens * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&router_logits_gpu, num_tokens * num_experts * sizeof(float)));
    
    // New allocations for GPU routing
    CHECK_CUDA(cudaMalloc(&topk_indices_gpu, num_tokens * num_experts_per_tok * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&topk_weights_gpu, num_tokens * num_experts_per_tok * sizeof(float)));
    
    // Allocate expert weights
    expert_w1_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w2_gpu = (float**)malloc(num_experts * sizeof(float*));
    expert_w3_gpu = (float**)malloc(num_experts * sizeof(float*));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMalloc(&expert_w1_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w2_gpu[i], hidden_size * expert_hidden_size * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&expert_w3_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
    }
    
    // Allocate device array of pointers
    CHECK_CUDA(cudaMalloc(&expert_w1_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w2_gpu_ptrs, num_experts * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&expert_w3_gpu_ptrs, num_experts * sizeof(float*)));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(gate_gpu, gate, num_experts * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_bias_gpu, expert_bias, num_experts * sizeof(float), cudaMemcpyHostToDevice));
    
    for (int i = 0; i < num_experts; i++) {
        CHECK_CUDA(cudaMemcpy(expert_w1_gpu[i], expert_w1[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w2_gpu[i], expert_w2[i], hidden_size * expert_hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(expert_w3_gpu[i], expert_w3[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    CHECK_CUDA(cudaMemcpy(expert_w1_gpu_ptrs, expert_w1_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w2_gpu_ptrs, expert_w2_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(expert_w3_gpu_ptrs, expert_w3_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
}

void moe(float *x, float *gate, float **expert_w1, float **expert_w2, float **expert_w3,
         float *expert_bias, float *output, int batch, int seq_len, int hidden_size, 
         int num_experts, int num_experts_per_tok, int expert_hidden_size) {
    
    int num_tokens = batch * seq_len;
    int threads_per_block = 256;
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, num_tokens * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    // Reset output buffer
    CHECK_CUDA(cudaMemset(output_gpu, 0, num_tokens * hidden_size * sizeof(float)));
    
    // Step 1: Compute router logits & Top-K on GPU
    int blocks_router = (num_tokens + threads_per_block - 1) / threads_per_block;
    
    router_topk_kernel<<<blocks_router, threads_per_block>>>(
        x_gpu, gate_gpu, expert_bias_gpu, 
        router_logits_gpu, topk_indices_gpu, topk_weights_gpu,
        num_tokens, hidden_size, num_experts, num_experts_per_tok
    );
    CHECK_CUDA(cudaGetLastError());

    // Step 2: Batched Expert Execution
    // Launch one block per (token, expert_slot) pair
    int total_jobs = num_tokens * num_experts_per_tok;
    
    moe_dispatch_kernel<<<total_jobs, threads_per_block>>>(
        x_gpu, topk_indices_gpu, topk_weights_gpu,
        expert_w1_gpu_ptrs, expert_w2_gpu_ptrs, expert_w3_gpu_ptrs,
        output_gpu,
        hidden_size, expert_hidden_size, num_experts_per_tok
    );
    CHECK_CUDA(cudaGetLastError());
    
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // Copy output back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, num_tokens * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void moe_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(gate_gpu));
    CHECK_CUDA(cudaFree(expert_bias_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    CHECK_CUDA(cudaFree(router_logits_gpu));
    CHECK_CUDA(cudaFree(topk_indices_gpu));
    CHECK_CUDA(cudaFree(topk_weights_gpu));
    
    for (int i = 0; i < g_num_experts; i++) {
        CHECK_CUDA(cudaFree(expert_w1_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w2_gpu[i]));
        CHECK_CUDA(cudaFree(expert_w3_gpu[i]));
    }
    
    CHECK_CUDA(cudaFree(expert_w1_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w2_gpu_ptrs));
    CHECK_CUDA(cudaFree(expert_w3_gpu_ptrs));
    
    free(expert_w1_gpu);
    free(expert_w2_gpu);
    free(expert_w3_gpu);
}
