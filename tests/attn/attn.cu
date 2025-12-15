#include "attn.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

#define CHECK_CUDA(call)                                              \
  do {                                                                \
    cudaError_t status_ = call;                                       \
    if (status_ != cudaSuccess) {                                     \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__, \
              cudaGetErrorString(status_));                           \
      exit(EXIT_FAILURE);                                             \
    }                                                                 \
  } while (0)

// CUDA Kernel: Q, K, V projection (optimized with shared memory tiling)
// x: [batch, seq_len, hidden_size]
// weight: [out_dim, hidden_size] (transposed)
// output: [batch, seq_len, out_dim]
#define TILE_SIZE 32
__global__ void matmul_kernel(const float *x, const float *weight, float *output,
                               int batch, int seq_len, int hidden_size, int out_dim) {
    __shared__ float tile_x[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_w[TILE_SIZE][TILE_SIZE];
    
    int batch_idx = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = 0.0f;
    
    // Process each batch separately
    if (batch_idx < batch) {
        int x_offset = batch_idx * seq_len * hidden_size;
        int out_offset = batch_idx * seq_len * out_dim;
        
        // Tile-based matrix multiplication
        for (int tile = 0; tile < (hidden_size + TILE_SIZE - 1) / TILE_SIZE; tile++) {
            // Load tile from x into shared memory: x[row][tile*TILE_SIZE + threadIdx.x]
            int x_col = tile * TILE_SIZE + threadIdx.x;
            int x_row = row;
            if (x_row < seq_len && x_col < hidden_size) {
                tile_x[threadIdx.y][threadIdx.x] = x[x_offset + x_row * hidden_size + x_col];
            } else {
                tile_x[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            // Load tile from weight into shared memory: weight[col][tile*TILE_SIZE + threadIdx.y]
            int w_row = col;
            int w_col = tile * TILE_SIZE + threadIdx.y;
            if (w_row < out_dim && w_col < hidden_size) {
                tile_w[threadIdx.y][threadIdx.x] = weight[w_row * hidden_size + w_col];
            } else {
                tile_w[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
            
            // Compute partial dot product: sum over k of tile_x[threadIdx.y][k] * tile_w[k][threadIdx.x]
            for (int k = 0; k < TILE_SIZE; k++) {
                sum += tile_x[threadIdx.y][k] * tile_w[k][threadIdx.x];
            }
            
            __syncthreads();
        }
        
        // Write result
        if (row < seq_len && col < out_dim) {
            output[out_offset + row * out_dim + col] = sum;
        }
    }
}

// CUDA Kernel: RMS Normalization
// input: [batch, seq_len, num_heads, head_dim]
// weight: [head_dim]
// output: [batch, seq_len, num_heads, head_dim]
__global__ void rms_norm_kernel(const float *input, const float *weight, float *output,
                                 int batch, int seq_len, int num_heads, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * num_heads;
    
    if (idx < total) {
        int b = idx / (seq_len * num_heads);
        int s = (idx / num_heads) % seq_len;
        int h = idx % num_heads;
        
        // Compute RMS
        float sum_sq = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            int input_idx = b * seq_len * num_heads * head_dim + 
                           s * num_heads * head_dim + h * head_dim + d;
            float val = input[input_idx];
            sum_sq += val * val;
        }
        float rms = sqrtf(sum_sq / head_dim + 1e-5f);
        
        // Normalize and scale
        for (int d = 0; d < head_dim; d++) {
            int input_idx = b * seq_len * num_heads * head_dim + 
                           s * num_heads * head_dim + h * head_dim + d;
            int output_idx = input_idx;
            output[output_idx] = (input[input_idx] / rms) * weight[d];
        }
    }
}

// CUDA Kernel: Apply RoPE and transpose
// input: [batch, seq_len, num_heads, head_dim]
// cos, sin: [seq_len, head_dim]
// output: [batch, num_heads, seq_len, head_dim]
__global__ void rope_transpose_kernel(const float *input, const float *cos, const float *sin,
                                       float *output, int batch, int seq_len, int num_heads, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * num_heads * seq_len * head_dim;
    
    if (idx < total) {
        int b = idx / (num_heads * seq_len * head_dim);
        int h = (idx / (seq_len * head_dim)) % num_heads;
        int s = (idx / head_dim) % seq_len;
        int d = idx % head_dim;
        
        int half_dim = head_dim / 2;
        int d_half = d % half_dim;
        
        // Get input indices
        int input_idx = b * seq_len * num_heads * head_dim + 
                       s * num_heads * head_dim + h * head_dim;
        
        float q1 = input[input_idx + d_half];
        float q2 = input[input_idx + d_half + half_dim];
        
        // Apply RoPE
        float cos_val = cos[s * head_dim + d_half];
        float sin_val = sin[s * head_dim + d_half];
        
        if (d < half_dim) {
            output[idx] = q1 * cos_val + (-q2) * sin_val;
        } else {
            cos_val = cos[s * head_dim + d];
            sin_val = sin[s * head_dim + d];
            output[idx] = q2 * cos_val + q1 * sin_val;
        }
    }
}

// CUDA Kernel: Repeat K, V for GQA
// k_input: [batch, num_kv_heads, seq_len, head_dim]
// v_input: [batch, seq_len, num_kv_heads, head_dim]
// k_output: [batch, num_heads, seq_len, head_dim]
// v_output: [batch, num_heads, seq_len, head_dim]
__global__ void repeat_kv_kernel(const float *k_input, const float *v_input,
                                  float *k_output, float *v_output,
                                  int batch, int seq_len, int num_heads, int num_kv_heads,
                                  int head_dim, int num_kv_groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * num_kv_heads * num_kv_groups * seq_len * head_dim;
    
    if (idx < total) {
        int b = idx / (num_kv_heads * num_kv_groups * seq_len * head_dim);
        int kv_h = (idx / (num_kv_groups * seq_len * head_dim)) % num_kv_heads;
        int r = (idx / (seq_len * head_dim)) % num_kv_groups;
        int s = (idx / head_dim) % seq_len;
        int d = idx % head_dim;
        
        int out_h = kv_h * num_kv_groups + r;
        
        int k_in_idx = b * num_kv_heads * seq_len * head_dim + 
                      kv_h * seq_len * head_dim + s * head_dim + d;
        int v_in_idx = b * seq_len * num_kv_heads * head_dim + 
                      s * num_kv_heads * head_dim + kv_h * head_dim + d;
        int out_idx = b * num_heads * seq_len * head_dim + 
                     out_h * seq_len * head_dim + s * head_dim + d;
        
        k_output[out_idx] = k_input[k_in_idx];
        v_output[out_idx] = v_input[v_in_idx];
    }
}

// CUDA Kernel: Compute Q @ K^T (optimized with shared memory)
// q: [batch, num_heads, seq_len, head_dim]
// k: [batch, num_heads, seq_len, head_dim]
// scores: [batch, num_heads, seq_len, seq_len]
#define QK_TILE_SIZE 16
// CUDA Kernel: Compute Q @ K^T (optimized with shared memory)
// q: [batch, num_heads, seq_len, head_dim]
// k: [batch, num_heads, seq_len, head_dim]
// scores: [batch, num_heads, seq_len, seq_len]
#define QK_TILE_SIZE 16
__global__ void qk_matmul_kernel(const float *q, const float *k, float *scores,
                                  int batch, int num_heads, int seq_len, int head_dim, float scale) {
    __shared__ float tile_q[QK_TILE_SIZE][QK_TILE_SIZE];
    __shared__ float tile_k[QK_TILE_SIZE][QK_TILE_SIZE];
    
    int head_batch_idx = blockIdx.z;
    int batch_idx = head_batch_idx / num_heads;
    int head_idx = head_batch_idx % num_heads;
    
    // row: 현재 블록이 계산할 Score의 행 (Q의 시퀀스 인덱스 i)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    // col: 현재 블록이 계산할 Score의 열 (K의 시퀀스 인덱스 j)
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (batch_idx < batch && head_idx < num_heads) {
        int base_offset = batch_idx * num_heads * seq_len * head_dim + 
                         head_idx * seq_len * head_dim;
        int scores_offset = batch_idx * num_heads * seq_len * seq_len + 
                          head_idx * seq_len * seq_len;
        
        float sum = 0.0f;
        
        // Process in tiles
        for (int tile = 0; tile < (head_dim + QK_TILE_SIZE - 1) / QK_TILE_SIZE; tile++) {
            // 1. Load Q tile: row-th row of Q
            // Q[row, tile_offset + tx]
            int q_col = tile * QK_TILE_SIZE + threadIdx.x;
            int q_row = row;
            if (q_row < seq_len && q_col < head_dim) {
                tile_q[threadIdx.y][threadIdx.x] = q[base_offset + q_row * head_dim + q_col];
            } else {
                tile_q[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            // 2. Load K tile: col-th row of K (Targeting K^T behavior)
            // 우리는 K[col, k] 값이 필요합니다. (col은 Score의 열 인덱스)
            // 이를 위해 스레드들이 협력하여 K의 부분 행렬을 로드합니다.
            // 로드할 K 행렬의 행: (blockIdx.x * blockDim.x) + threadIdx.y  <-- 수정됨 (ty 사용)
            // 로드할 K 행렬의 열: (tile * QK_TILE_SIZE) + threadIdx.x      <-- 수정됨 (tx 사용)
            
            int k_target_row = blockIdx.x * blockDim.x + threadIdx.y; // K의 seq_len 방향
            int k_target_col = tile * QK_TILE_SIZE + threadIdx.x;     // K의 head_dim 방향
            
            if (k_target_row < seq_len && k_target_col < head_dim) {
                // tile_k[y][x] 에 K[TargetRow][TargetCol] 저장
                tile_k[threadIdx.y][threadIdx.x] = k[base_offset + k_target_row * head_dim + k_target_col];
            } else {
                tile_k[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
            
            // 3. Compute partial dot product: Q[row] @ K[col]^T
            // Q값: tile_q[ty][k] (나의 행 i에 대한 값)
            // K값: tile_k[tx][k] (나의 열 j에 대한 값 -> 로드할 때 ty위치에 저장했으므로, 읽을 땐 tx를 써야 함)
            // 설명: 내가 계산하는 Score[i, j]에서 j는 나의 threadIdx.x와 관련됨.
            //       K타일을 로드할 때 tile_k[row_offset][col_offset] 형태로 저장했음.
            //       Score의 j번째 열에 해당하는 K 벡터는 tile_k의 j번째 행(Shared Mem 상)에 저장되어 있음.
            //       따라서 tile_k[threadIdx.x][k_idx]를 참조해야 함.
            
            for (int k_idx = 0; k_idx < QK_TILE_SIZE; k_idx++) {
                sum += tile_q[threadIdx.y][k_idx] * tile_k[threadIdx.x][k_idx];
            }
            
            __syncthreads();
        }
        
        // Write result
        if (row < seq_len && col < seq_len) {
            scores[scores_offset + row * seq_len + col] = sum * scale;
        }
    }
}

// CUDA Kernel: Apply causal mask
__global__ void causal_mask_kernel(float *scores, int batch, int num_heads, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * num_heads * seq_len * seq_len;
    
    if (idx < total) {
        int i = (idx / seq_len) % seq_len;
        int j = idx % seq_len;
        
        if (j > i) {
            scores[idx] = -INFINITY;
        }
    }
}

// CUDA Kernel: Softmax
__global__ void softmax_kernel(const float *scores, float *attn_weights,
                                int batch, int num_heads, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * num_heads * seq_len;
    
    if (idx < total) {
        int b = idx / (num_heads * seq_len);
        int h = (idx / seq_len) % num_heads;
        int i = idx % seq_len;
        
        // Find max
        float max_val = scores[b * num_heads * seq_len * seq_len + 
                              h * seq_len * seq_len + i * seq_len];
        for (int j = 1; j < seq_len; j++) {
            float val = scores[b * num_heads * seq_len * seq_len + 
                              h * seq_len * seq_len + i * seq_len + j];
            if (val > max_val) max_val = val;
        }
        
        // Compute exp and sum
        float sum = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            int score_idx = b * num_heads * seq_len * seq_len + 
                           h * seq_len * seq_len + i * seq_len + j;
            float val = expf(scores[score_idx] - max_val);
            attn_weights[score_idx] = val;
            sum += val;
        }
        
        // Normalize
        for (int j = 0; j < seq_len; j++) {
            int weight_idx = b * num_heads * seq_len * seq_len + 
                            h * seq_len * seq_len + i * seq_len + j;
            attn_weights[weight_idx] /= sum;
        }
    }
}

// CUDA Kernel: Attention @ V (optimized with shared memory)
// attn_weights: [batch, num_heads, seq_len, seq_len]
// v: [batch, num_heads, seq_len, head_dim]
// output: [batch, num_heads, seq_len, head_dim]
#define AV_TILE_SIZE 16
__global__ void attn_v_matmul_kernel(const float *attn_weights, const float *v, float *output,
                                      int batch, int num_heads, int seq_len, int head_dim) {
    __shared__ float tile_weights[AV_TILE_SIZE][AV_TILE_SIZE];
    __shared__ float tile_v[AV_TILE_SIZE][AV_TILE_SIZE];
    
    int head_batch_idx = blockIdx.z;
    int batch_idx = head_batch_idx / num_heads;
    int head_idx = head_batch_idx % num_heads;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (batch_idx < batch && head_idx < num_heads) {
        int weights_offset = batch_idx * num_heads * seq_len * seq_len + 
                           head_idx * seq_len * seq_len;
        int v_offset = batch_idx * num_heads * seq_len * head_dim + 
                      head_idx * seq_len * head_dim;
        int out_offset = batch_idx * num_heads * seq_len * head_dim + 
                        head_idx * seq_len * head_dim;
        
        float sum = 0.0f;
        
        // Process in tiles
        for (int tile = 0; tile < (seq_len + AV_TILE_SIZE - 1) / AV_TILE_SIZE; tile++) {
            // Load attention weights tile: row-th row
            int w_col = tile * AV_TILE_SIZE + threadIdx.x;
            int w_row = row;
            if (w_row < seq_len && w_col < seq_len) {
                tile_weights[threadIdx.y][threadIdx.x] = 
                    attn_weights[weights_offset + w_row * seq_len + w_col];
            } else {
                tile_weights[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            // Load V tile: tile-th row of V
            int v_col = col;
            int v_row = tile * AV_TILE_SIZE + threadIdx.y;
            if (v_row < seq_len && v_col < head_dim) {
                tile_v[threadIdx.y][threadIdx.x] = v[v_offset + v_row * head_dim + v_col];
            } else {
                tile_v[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
            
            // Compute partial dot product
            for (int k_idx = 0; k_idx < AV_TILE_SIZE; k_idx++) {
                sum += tile_weights[threadIdx.y][k_idx] * tile_v[k_idx][threadIdx.x];
            }
            
            __syncthreads();
        }
        
        // Write result
        if (row < seq_len && col < head_dim) {
            output[out_offset + row * head_dim + col] = sum;
        }
    }
}

// CUDA Kernel: Transpose attention output
// input: [batch, num_heads, seq_len, head_dim]
// output: [batch, seq_len, num_heads, head_dim]
__global__ void transpose_attn_out_kernel(const float *input, float *output,
                                           int batch, int num_heads, int seq_len, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * num_heads * head_dim;
    
    if (idx < total) {
        int b = idx / (seq_len * num_heads * head_dim);
        int s = (idx / (num_heads * head_dim)) % seq_len;
        int h = (idx / head_dim) % num_heads;
        int d = idx % head_dim;
        
        int in_idx = b * num_heads * seq_len * head_dim + 
                    h * seq_len * head_dim + s * head_dim + d;
        output[idx] = input[in_idx];
    }
}

static float *x_gpu, *cos_gpu, *sin_gpu;
static float *q_proj_gpu, *k_proj_gpu, *v_proj_gpu, *o_proj_gpu;
static float *q_norm_gpu, *k_norm_gpu, *output_gpu;
static float *q_proj_out_gpu, *k_proj_out_gpu, *v_proj_out_gpu;
static float *q_normed_gpu, *k_normed_gpu;
static float *q_transposed_gpu, *k_transposed_gpu, *k_repeated_gpu, *v_transposed_gpu;
static float *attn_scores_gpu, *attn_out_gpu, *attn_out_transposed_gpu;

void attn_initialize(int batch, int seq_len, int num_heads, int head_dim, int num_kv_heads,
                     float *cos, float *sin, float *q_proj, float *k_proj, 
                     float *v_proj, float *o_proj, float *q_norm, float *k_norm) {
    int hidden_size = num_heads * head_dim;
    
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&cos_gpu, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&sin_gpu, seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_proj_gpu, num_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&o_proj_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_norm_gpu, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_norm_gpu, head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&q_proj_out_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&q_normed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_normed_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
    
    CHECK_CUDA(cudaMalloc(&q_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_transposed_gpu, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_repeated_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_scores_gpu, batch * num_heads * seq_len * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&attn_out_transposed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(cos_gpu, cos, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(sin_gpu, sin, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(q_proj_gpu, q_proj, num_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(k_proj_gpu, k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(v_proj_gpu, v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(o_proj_gpu, o_proj, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(q_norm_gpu, q_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(k_norm_gpu, k_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
}

void attn(float *x, float *cos, float *sin, float *q_proj, float *k_proj, 
          float *v_proj, float *o_proj, float *q_norm, float *k_norm, 
          float *output, int batch, int seq_len, int num_heads, 
          int head_dim, int num_kv_heads) {
    
    int hidden_size = num_heads * head_dim;
    int num_kv_groups = num_heads / num_kv_heads;
    int threads_per_block = 256;
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // Step 1: Q, K, V projection (optimized with tiling)
    dim3 block_size_matmul(TILE_SIZE, TILE_SIZE);
    dim3 grid_size_q((num_heads * head_dim + TILE_SIZE - 1) / TILE_SIZE, 
                     (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
    dim3 grid_size_kv((num_kv_heads * head_dim + TILE_SIZE - 1) / TILE_SIZE, 
                      (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
    
    matmul_kernel<<<grid_size_q, block_size_matmul>>>(
        x_gpu, q_proj_gpu, q_proj_out_gpu, batch, seq_len, hidden_size, num_heads * head_dim);
    matmul_kernel<<<grid_size_kv, block_size_matmul>>>(
        x_gpu, k_proj_gpu, k_proj_out_gpu, batch, seq_len, hidden_size, num_kv_heads * head_dim);
    matmul_kernel<<<grid_size_kv, block_size_matmul>>>(
        x_gpu, v_proj_gpu, v_proj_out_gpu, batch, seq_len, hidden_size, num_kv_heads * head_dim);
    
    // Step 2: RMS Normalization
    int blocks_norm_q = (batch * seq_len * num_heads + threads_per_block - 1) / threads_per_block;
    int blocks_norm_kv = (batch * seq_len * num_kv_heads + threads_per_block - 1) / threads_per_block;
    
    rms_norm_kernel<<<blocks_norm_q, threads_per_block>>>(
        q_proj_out_gpu, q_norm_gpu, q_normed_gpu, batch, seq_len, num_heads, head_dim);
    rms_norm_kernel<<<blocks_norm_kv, threads_per_block>>>(
        k_proj_out_gpu, k_norm_gpu, k_normed_gpu, batch, seq_len, num_kv_heads, head_dim);
    
    // Step 3: Apply RoPE and transpose Q, K
    int blocks_rope_q = (batch * num_heads * seq_len * head_dim + threads_per_block - 1) / threads_per_block;
    int blocks_rope_k = (batch * num_kv_heads * seq_len * head_dim + threads_per_block - 1) / threads_per_block;
    
    rope_transpose_kernel<<<blocks_rope_q, threads_per_block>>>(
        q_normed_gpu, cos_gpu, sin_gpu, q_transposed_gpu, batch, seq_len, num_heads, head_dim);
    rope_transpose_kernel<<<blocks_rope_k, threads_per_block>>>(
        k_normed_gpu, cos_gpu, sin_gpu, k_transposed_gpu, batch, seq_len, num_kv_heads, head_dim);
    
    // Step 4: Repeat K, V for GQA
    int blocks_repeat = (batch * num_kv_heads * num_kv_groups * seq_len * head_dim + threads_per_block - 1) / threads_per_block;
    repeat_kv_kernel<<<blocks_repeat, threads_per_block>>>(
        k_transposed_gpu, v_proj_out_gpu, k_repeated_gpu, v_transposed_gpu,
        batch, seq_len, num_heads, num_kv_heads, head_dim, num_kv_groups);
    
    // Step 5: Compute Q @ K^T (optimized with tiling)
    float scale = 1.0f / sqrtf((float)head_dim);
    dim3 block_size_qk(QK_TILE_SIZE, QK_TILE_SIZE);
    int total_heads = batch * num_heads;
    dim3 grid_size_qk((seq_len + QK_TILE_SIZE - 1) / QK_TILE_SIZE, 
                      (seq_len + QK_TILE_SIZE - 1) / QK_TILE_SIZE, 
                      total_heads);
    qk_matmul_kernel<<<grid_size_qk, block_size_qk>>>(
        q_transposed_gpu, k_repeated_gpu, attn_scores_gpu, batch, num_heads, seq_len, head_dim, scale);
    
    // Step 6: Apply causal mask
    int blocks_qk = (batch * num_heads * seq_len * seq_len + threads_per_block - 1) / threads_per_block;
    causal_mask_kernel<<<blocks_qk, threads_per_block>>>(
        attn_scores_gpu, batch, num_heads, seq_len);
    
    // Step 7: Softmax
    int blocks_softmax = (batch * num_heads * seq_len + threads_per_block - 1) / threads_per_block;
    softmax_kernel<<<blocks_softmax, threads_per_block>>>(
        attn_scores_gpu, attn_scores_gpu, batch, num_heads, seq_len);
    
    // Step 8: Attention @ V (optimized with tiling)
    dim3 block_size_av(AV_TILE_SIZE, AV_TILE_SIZE);
    int total_heads_av = batch * num_heads;
    dim3 grid_size_av((head_dim + AV_TILE_SIZE - 1) / AV_TILE_SIZE,
                      (seq_len + AV_TILE_SIZE - 1) / AV_TILE_SIZE, 
                      total_heads_av);
    attn_v_matmul_kernel<<<grid_size_av, block_size_av>>>(
        attn_scores_gpu, v_transposed_gpu, attn_out_gpu, batch, num_heads, seq_len, head_dim);
    
    // Step 9: Transpose attention output
    int blocks_transpose = (batch * seq_len * num_heads * head_dim + threads_per_block - 1) / threads_per_block;
    transpose_attn_out_kernel<<<blocks_transpose, threads_per_block>>>(
        attn_out_gpu, attn_out_transposed_gpu, batch, num_heads, seq_len, head_dim);
    
    // Step 10: Output projection (optimized with tiling)
    dim3 grid_size_o((hidden_size + TILE_SIZE - 1) / TILE_SIZE, 
                     (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
    matmul_kernel<<<grid_size_o, block_size_matmul>>>(
        attn_out_transposed_gpu, o_proj_gpu, output_gpu, batch, seq_len, hidden_size, hidden_size);
    
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void attn_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(cos_gpu));
    CHECK_CUDA(cudaFree(sin_gpu));
    CHECK_CUDA(cudaFree(q_proj_gpu));
    CHECK_CUDA(cudaFree(k_proj_gpu));
    CHECK_CUDA(cudaFree(v_proj_gpu));
    CHECK_CUDA(cudaFree(o_proj_gpu));
    CHECK_CUDA(cudaFree(q_norm_gpu));
    CHECK_CUDA(cudaFree(k_norm_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    CHECK_CUDA(cudaFree(q_proj_out_gpu));
    CHECK_CUDA(cudaFree(k_proj_out_gpu));
    CHECK_CUDA(cudaFree(v_proj_out_gpu));
    CHECK_CUDA(cudaFree(q_normed_gpu));
    CHECK_CUDA(cudaFree(k_normed_gpu));
    CHECK_CUDA(cudaFree(q_transposed_gpu));
    CHECK_CUDA(cudaFree(k_transposed_gpu));
    CHECK_CUDA(cudaFree(k_repeated_gpu));
    CHECK_CUDA(cudaFree(v_transposed_gpu));
    CHECK_CUDA(cudaFree(attn_scores_gpu));
    CHECK_CUDA(cudaFree(attn_out_gpu));
    CHECK_CUDA(cudaFree(attn_out_transposed_gpu));
}
