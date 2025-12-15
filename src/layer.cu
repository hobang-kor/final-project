#include "layer.h"
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>

// ============================================================================
// Tensor Operations - Basic operations on tensors
// ============================================================================

namespace tensor_ops {

// Matrix operations
void matmul(const Tensor& a, const Tensor& b, Tensor& c) {
    // a: (m, k), b: (k, n), c: (m, n)
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(1);
    
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (size_t p = 0; p < k; p++) {
                sum += a.at(i, p) * b.at(p, j);
            }
            c.at(i, j) = sum;
        }
    }
}

void matmul_transposed(const Tensor& a, const Tensor& b, Tensor& c) {
    // a: (m, k), b: (n, k), c: (m, n)  [c = a @ b^T]
    size_t m = a.size(0);
    size_t k = a.size(1);
    size_t n = b.size(0);
    
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (size_t p = 0; p < k; p++) {
                sum += a.at(i, p) * b.at(j, p);
            }
            c.at(i, j) = sum;
        }
    }
}

// Element-wise operations
void add(const Tensor& a, const Tensor& b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] + b[i];
    }
}

void add_scalar(const Tensor& a, float b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] + b;
    }
}

void mul(const Tensor& a, const Tensor& b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] * b[i];
    }
}

void mul_scalar(const Tensor& a, float b, Tensor& c) {
    #pragma omp parallel for
    for (size_t i = 0; i < a.size(); i++) {
        c[i] = a[i] * b;
    }
}

// Activation functions
void sigmoid(const Tensor& x, Tensor& y) {
    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); i++) {
        y[i] = 1.0f / (1.0f + std::exp(-x[i]));
    }
}

void silu(const Tensor& x, Tensor& y) {
    #pragma omp parallel for
    for (size_t i = 0; i < x.size(); i++) {
        y[i] = x[i] / (1.0f + std::exp(-x[i]));
    }
}

void softmax(const Tensor& x, Tensor& y, int dim) {
    // For simplicity, assume dim=-1 (last dimension)
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t inner_size = x.size(-1);
    
    #pragma omp parallel for
    for (size_t i = 0; i < outer_size; i++) {
        // Find max for numerical stability
        float max_val = x[i * inner_size];
        for (size_t j = 1; j < inner_size; j++) {
            max_val = std::max(max_val, x[i * inner_size + j]);
        }
        
        // Compute exp and sum
        float sum = 0.0f;
        for (size_t j = 0; j < inner_size; j++) {
            y[i * inner_size + j] = std::exp(x[i * inner_size + j] - max_val);
            sum += y[i * inner_size + j];
        }
        
        // Normalize
        for (size_t j = 0; j < inner_size; j++) {
            y[i * inner_size + j] /= sum;
        }
    }
}

// Normalization
void rms_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& y) {
    size_t outer_size = 1;
    for (size_t i = 0; i < x.ndim() - 1; i++) {
        outer_size *= x.size(i);
    }
    size_t hidden_size = x.size(-1);
    
    #pragma omp parallel for
    for (size_t i = 0; i < outer_size; i++) {
        // Compute RMS
        float sum_sq = 0.0f;
        for (size_t j = 0; j < hidden_size; j++) {
            float val = x[i * hidden_size + j];
            sum_sq += val * val;
        }
        float rms = std::sqrt(sum_sq / hidden_size + eps);
        
        // Normalize and scale
        for (size_t j = 0; j < hidden_size; j++) {
            y[i * hidden_size + j] = (x[i * hidden_size + j] / rms) * weight[j];
        }
    }
}

// RoPE operations
void compute_rope_embeddings(size_t head_dim, size_t max_seq_len, float theta,
                             Tensor& cos, Tensor& sin) {
    // Compute frequency bands
    std::vector<float> inv_freq(head_dim / 2);
    for (size_t i = 0; i < head_dim / 2; i++) {
        inv_freq[i] = 1.0f / std::pow(theta, (float)(2 * i) / head_dim);
    }
    
    // Compute cos and sin for each position
    #pragma omp parallel for
    for (size_t pos = 0; pos < max_seq_len; pos++) {
        for (size_t i = 0; i < head_dim / 2; i++) {
            float angle = pos * inv_freq[i];
            cos.at(pos, i) = std::cos(angle);
            cos.at(pos, i + head_dim / 2) = std::cos(angle);
            sin.at(pos, i) = std::sin(angle);
            sin.at(pos, i + head_dim / 2) = std::sin(angle);
        }
    }
}

void apply_rotary_pos_emb(Tensor& q, Tensor& k, const Tensor& cos, const Tensor& sin) {
    // q: (batch, num_q_heads, seq_len, head_dim)
    // k: (batch, num_kv_heads, seq_len, head_dim)
    // cos, sin: (seq_len, head_dim)
    // 
    // Apply rotation: q_embed = (q * cos) + (rotate_half(q) * sin)
    // rotate_half: concat([-x2, x1]) where x1=x[..., :head_dim/2], x2=x[..., head_dim/2:]
    
    size_t batch = q.size(0);
    size_t num_q_heads = q.size(1);
    size_t num_kv_heads = k.size(1);
    size_t seq_len = q.size(2);
    size_t head_dim = q.size(3);
    size_t half_dim = head_dim / 2;
    
    // Rotate q
    #pragma omp parallel for collapse(4)
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < num_q_heads; h++) {
            for (size_t s = 0; s < seq_len; s++) {
                for (size_t d = 0; d < half_dim; d++) {
                    float q1 = q.at(b, h, s, d);                  // first half
                    float q2 = q.at(b, h, s, d + half_dim);       // second half
                    
                    // q_rotated = q * cos + rotate_half(q) * sin
                    // rotate_half(q) = [-q2, q1]
                    q.at(b, h, s, d) = q1 * cos.at(s, d) + (-q2) * sin.at(s, d);
                    q.at(b, h, s, d + half_dim) = q2 * cos.at(s, d + half_dim) + q1 * sin.at(s, d + half_dim);
                }
            }
        }
    }
    
    // Rotate k (separate loop with correct num_kv_heads)
    #pragma omp parallel for collapse(4)
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < num_kv_heads; h++) {
            for (size_t s = 0; s < seq_len; s++) {
                for (size_t d = 0; d < half_dim; d++) {
                    float k1 = k.at(b, h, s, d);
                    float k2 = k.at(b, h, s, d + half_dim);
                    
                    k.at(b, h, s, d) = k1 * cos.at(s, d) + (-k2) * sin.at(s, d);
                    k.at(b, h, s, d + half_dim) = k2 * cos.at(s, d + half_dim) + k1 * sin.at(s, d + half_dim);
                }
            }
        }
    }
}

// Grouped Query Attention operations
void repeat_kv(const Tensor& x, size_t n_rep, Tensor& y) {
    if (n_rep == 1) {
        std::memcpy(y.data(), x.data(), x.size() * sizeof(float));
        return;
    }
    
    // x: (batch, num_kv_heads, seq_len, head_dim)
    // y: (batch, num_kv_heads * n_rep, seq_len, head_dim)
    size_t batch = x.size(0);
    size_t num_kv_heads = x.size(1);
    size_t seq_len = x.size(2);
    size_t head_dim = x.size(3);
    
    #pragma omp parallel for collapse(4)
    for (size_t b = 0; b < batch; b++) {
        for (size_t h = 0; h < num_kv_heads; h++) {
            for (size_t r = 0; r < n_rep; r++) {
                for (size_t s = 0; s < seq_len; s++) {
                    size_t out_h = h * n_rep + r;
                    for (size_t d = 0; d < head_dim; d++) {
                        y.at(b, out_h, s, d) = x.at(b, h, s, d);
                    }
                }
            }
        }
    }
}

// Convolution operations
void causal_conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, Tensor& y) {
    // x: (batch, channels, seq_len) - Conv1d format
    // weight: (channels, 1, kernel_size) - grouped conv weights
    // bias: (channels) [optional]
    // y: (batch, channels, seq_len)
    
    size_t batch = x.size(0);
    size_t channels = x.size(1);
    size_t seq_len = x.size(2);
    size_t kernel_size = weight.size(2);
    
    // Allocate y if needed
    if (y.size() == 0) {
        y = Tensor({batch, channels, seq_len});
    }
    y.zero();
    
    #pragma omp parallel for collapse(3)
    for (size_t b = 0; b < batch; b++) {
        for (size_t c = 0; c < channels; c++) {
            for (size_t s = 0; s < seq_len; s++) {
                float sum = 0.0f;
                // PyTorch Conv1d with padding=kernel_size-1:
                // At output position s, uses input positions [s-(kernel_size-1), ..., s]
                // kernel[0] multiplies input[s-(kernel_size-1)] (oldest)
                // kernel[kernel_size-1] multiplies input[s] (current)
                for (size_t k = 0; k < kernel_size; k++) {
                    int input_pos = (int)s - ((int)kernel_size - 1) + (int)k;
                    if (input_pos >= 0) {
                        sum += x.at(b, c, input_pos) * weight.at(c, 0, k);
                    }
                }
                if (bias != nullptr) {
                    sum += (*bias)[c];
                }
                y.at(b, c, s) = sum;
            }
        }
    }
}

} // namespace tensor_ops

// ============================================================================
// Layer Implementations - Small building blocks
// ============================================================================

// RMSNorm implementation
RMSNorm::RMSNorm(const std::string& weight_file) {
    weight_ = Tensor::load_from_file(weight_file);
}

void RMSNorm::forward(const Tensor& x, Tensor& y) {
    tensor_ops::rms_norm(x, weight_, RMS_NORM_EPS, y);
}

// RotaryEmbedding implementation
RotaryEmbedding::RotaryEmbedding() : max_seq_len_(MAX_POSITION_EMBEDDINGS) {
    cos_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    sin_cached_ = Tensor({max_seq_len_, HEAD_DIM});
    tensor_ops::compute_rope_embeddings(HEAD_DIM, max_seq_len_, ROPE_THETA, 
                                       cos_cached_, sin_cached_);
}

void RotaryEmbedding::forward(size_t seq_len, Tensor& cos, Tensor& sin) {
    // Return cached values for the given sequence length
    // cos, sin should be: (seq_len, head_dim)
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < seq_len; i++) {
        for (size_t j = 0; j < HEAD_DIM; j++) {
            cos.at(i, j) = cos_cached_.at(i, j);
            sin.at(i, j) = sin_cached_.at(i, j);
        }
    }
}

// ============================================================================
// CUDA Kernels - Optimized GPU implementations from tests folder
// ============================================================================

// CUDA error checking macro
#define CHECK_CUDA_KERNEL(call)                                          \
  do {                                                                   \
    cudaError_t status_ = call;                                          \
    if (status_ != cudaSuccess) {                                        \
      fprintf(stderr, "CUDA error (%s:%d): %s\n", __FILE__, __LINE__,    \
              cudaGetErrorString(status_));                               \
      exit(EXIT_FAILURE);                                                \
    }                                                                    \
  } while (0)

// ============================================================================
// Attention CUDA Kernels
// ============================================================================

#define TILE_SIZE 32
#define QK_TILE_SIZE 16
#define AV_TILE_SIZE 16

// CUDA Kernel: Q, K, V projection (optimized with shared memory tiling)
__global__ void attn_matmul_kernel(const float *x, const float *weight, float *output,
                                     int batch, int seq_len, int hidden_size, int out_dim) {
    __shared__ float tile_x[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_w[TILE_SIZE][TILE_SIZE];
    
    int batch_idx = blockIdx.z;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = 0.0f;
    
    if (batch_idx < batch) {
        int x_offset = batch_idx * seq_len * hidden_size;
        int out_offset = batch_idx * seq_len * out_dim;
        
        for (int tile = 0; tile < (hidden_size + TILE_SIZE - 1) / TILE_SIZE; tile++) {
            int x_col = tile * TILE_SIZE + threadIdx.x;
            int x_row = row;
            if (x_row < seq_len && x_col < hidden_size) {
                tile_x[threadIdx.y][threadIdx.x] = x[x_offset + x_row * hidden_size + x_col];
            } else {
                tile_x[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            int w_row = col;
            int w_col = tile * TILE_SIZE + threadIdx.y;
            if (w_row < out_dim && w_col < hidden_size) {
                tile_w[threadIdx.y][threadIdx.x] = weight[w_row * hidden_size + w_col];
            } else {
                tile_w[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
            
            for (int k = 0; k < TILE_SIZE; k++) {
                sum += tile_x[threadIdx.y][k] * tile_w[k][threadIdx.x];
            }
            
            __syncthreads();
        }
        
        if (row < seq_len && col < out_dim) {
            output[out_offset + row * out_dim + col] = sum;
        }
    }
}

// CUDA Kernel: RMS Normalization
__global__ void attn_rms_norm_kernel(const float *input, const float *weight, float *output,
                                      int batch, int seq_len, int num_heads, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * num_heads;
    
    if (idx < total) {
        int b = idx / (seq_len * num_heads);
        int s = (idx / num_heads) % seq_len;
        int h = idx % num_heads;
        
        float sum_sq = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            int input_idx = b * seq_len * num_heads * head_dim + 
                           s * num_heads * head_dim + h * head_dim + d;
            float val = input[input_idx];
            sum_sq += val * val;
        }
        float rms = sqrtf(sum_sq / head_dim + 1e-5f);
        
        for (int d = 0; d < head_dim; d++) {
            int input_idx = b * seq_len * num_heads * head_dim + 
                           s * num_heads * head_dim + h * head_dim + d;
            output[input_idx] = (input[input_idx] / rms) * weight[d];
        }
    }
}

// CUDA Kernel: Apply RoPE and transpose
__global__ void attn_rope_transpose_kernel(const float *input, const float *cos, const float *sin,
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
        
        int input_idx = b * seq_len * num_heads * head_dim + 
                       s * num_heads * head_dim + h * head_dim;
        
        float q1 = input[input_idx + d_half];
        float q2 = input[input_idx + d_half + half_dim];
        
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
__global__ void attn_repeat_kv_kernel(const float *k_input, const float *v_input,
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
__global__ void attn_qk_matmul_kernel(const float *q, const float *k, float *scores,
                                       int batch, int num_heads, int seq_len, int head_dim, float scale) {
    __shared__ float tile_q[QK_TILE_SIZE][QK_TILE_SIZE];
    __shared__ float tile_k[QK_TILE_SIZE][QK_TILE_SIZE];
    
    int head_batch_idx = blockIdx.z;
    int batch_idx = head_batch_idx / num_heads;
    int head_idx = head_batch_idx % num_heads;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (batch_idx < batch && head_idx < num_heads) {
        int base_offset = batch_idx * num_heads * seq_len * head_dim + 
                         head_idx * seq_len * head_dim;
        int scores_offset = batch_idx * num_heads * seq_len * seq_len + 
                          head_idx * seq_len * seq_len;
        
        float sum = 0.0f;
        
        for (int tile = 0; tile < (head_dim + QK_TILE_SIZE - 1) / QK_TILE_SIZE; tile++) {
            int q_col = tile * QK_TILE_SIZE + threadIdx.x;
            int q_row = row;
            if (q_row < seq_len && q_col < head_dim) {
                tile_q[threadIdx.y][threadIdx.x] = q[base_offset + q_row * head_dim + q_col];
            } else {
                tile_q[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            int k_target_row = blockIdx.x * blockDim.x + threadIdx.y;
            int k_target_col = tile * QK_TILE_SIZE + threadIdx.x;
            
            if (k_target_row < seq_len && k_target_col < head_dim) {
                tile_k[threadIdx.y][threadIdx.x] = k[base_offset + k_target_row * head_dim + k_target_col];
            } else {
                tile_k[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
            
            for (int k_idx = 0; k_idx < QK_TILE_SIZE; k_idx++) {
                sum += tile_q[threadIdx.y][k_idx] * tile_k[threadIdx.x][k_idx];
            }
            
            __syncthreads();
        }
        
        if (row < seq_len && col < seq_len) {
            scores[scores_offset + row * seq_len + col] = sum * scale;
        }
    }
}

// CUDA Kernel: Apply causal mask
__global__ void attn_causal_mask_kernel(float *scores, int batch, int num_heads, int seq_len) {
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
__global__ void attn_softmax_kernel(const float *scores, float *attn_weights,
                                     int batch, int num_heads, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * num_heads * seq_len;
    
    if (idx < total) {
        int b = idx / (num_heads * seq_len);
        int h = (idx / seq_len) % num_heads;
        int i = idx % seq_len;
        
        float max_val = scores[b * num_heads * seq_len * seq_len + 
                              h * seq_len * seq_len + i * seq_len];
        for (int j = 1; j < seq_len; j++) {
            float val = scores[b * num_heads * seq_len * seq_len + 
                              h * seq_len * seq_len + i * seq_len + j];
            if (val > max_val) max_val = val;
        }
        
        float sum = 0.0f;
        for (int j = 0; j < seq_len; j++) {
            int score_idx = b * num_heads * seq_len * seq_len + 
                           h * seq_len * seq_len + i * seq_len + j;
            float val = expf(scores[score_idx] - max_val);
            attn_weights[score_idx] = val;
            sum += val;
        }
        
        for (int j = 0; j < seq_len; j++) {
            int weight_idx = b * num_heads * seq_len * seq_len + 
                            h * seq_len * seq_len + i * seq_len + j;
            attn_weights[weight_idx] /= sum;
        }
    }
}

// CUDA Kernel: Attention @ V (optimized with shared memory)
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
        
        for (int tile = 0; tile < (seq_len + AV_TILE_SIZE - 1) / AV_TILE_SIZE; tile++) {
            int w_col = tile * AV_TILE_SIZE + threadIdx.x;
            int w_row = row;
            if (w_row < seq_len && w_col < seq_len) {
                tile_weights[threadIdx.y][threadIdx.x] = 
                    attn_weights[weights_offset + w_row * seq_len + w_col];
            } else {
                tile_weights[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            int v_col = col;
            int v_row = tile * AV_TILE_SIZE + threadIdx.y;
            if (v_row < seq_len && v_col < head_dim) {
                tile_v[threadIdx.y][threadIdx.x] = v[v_offset + v_row * head_dim + v_col];
            } else {
                tile_v[threadIdx.y][threadIdx.x] = 0.0f;
            }
            
            __syncthreads();
            
            for (int k_idx = 0; k_idx < AV_TILE_SIZE; k_idx++) {
                sum += tile_weights[threadIdx.y][k_idx] * tile_v[k_idx][threadIdx.x];
            }
            
            __syncthreads();
        }
        
        if (row < seq_len && col < head_dim) {
            output[out_offset + row * head_dim + col] = sum;
        }
    }
}

// CUDA Kernel: Transpose attention output
__global__ void attn_transpose_out_kernel(const float *input, float *output,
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

// ============================================================================
// Convolution CUDA Kernels
// ============================================================================

// CUDA Kernel: Reshape and transpose
__global__ void conv_reshape_transpose_kernel(const float *input, float *output,
                                                int batch, int seq_len, int channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * channels;
    
    if (idx < total) {
        int b = idx / (seq_len * channels);
        int s = (idx / channels) % seq_len;
        int c = idx % channels;
        
        int in_idx = b * seq_len * channels + s * channels + c;
        int out_idx = b * channels * seq_len + c * seq_len + s;
        output[out_idx] = input[in_idx];
    }
}

// CUDA Kernel: Split into B, C, x_gate
__global__ void conv_split_kernel(const float *BCx, float *B, float *C, float *x_gate,
                                   int batch, int hidden_size, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden_size * seq_len;
    
    if (idx < total) {
        int b = idx / (hidden_size * seq_len);
        int h = (idx / seq_len) % hidden_size;
        int s = idx % seq_len;
        
        int BCx_idx = b * 3 * hidden_size * seq_len + h * seq_len + s;
        int B_idx = b * hidden_size * seq_len + h * seq_len + s;
        
        B[B_idx] = BCx[BCx_idx];
        C[B_idx] = BCx[BCx_idx + hidden_size * seq_len];
        x_gate[B_idx] = BCx[BCx_idx + 2 * hidden_size * seq_len];
    }
}

// CUDA Kernel: Element-wise multiplication
__global__ void conv_elementwise_mul_kernel(const float *a, const float *b, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = a[idx] * b[idx];
    }
}

// CUDA Kernel: Causal conv1d
__global__ void conv_causal_conv1d_kernel(const float *input, const float *weight, float *output,
                                           int batch, int hidden_size, int seq_len, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * hidden_size * seq_len;
    
    if (idx < total) {
        int b = idx / (hidden_size * seq_len);
        int c = (idx / seq_len) % hidden_size;
        int s = idx % seq_len;
        
        float sum = 0.0f;
        for (int k = 0; k < kernel_size; k++) {
            int input_pos = s - (kernel_size - 1) + k;
            if (input_pos >= 0) {
                int input_idx = b * hidden_size * seq_len + c * seq_len + input_pos;
                int weight_idx = c * kernel_size + k;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
        output[idx] = sum;
    }
}

// CUDA Kernel: Transpose (batch, hidden_size, seq_len) -> (batch, seq_len, hidden_size)
__global__ void conv_transpose_kernel(const float *input, float *output,
                                       int batch, int hidden_size, int seq_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq_len * hidden_size;
    
    if (idx < total) {
        int b = idx / (seq_len * hidden_size);
        int s = (idx / hidden_size) % seq_len;
        int h = idx % hidden_size;
        
        int in_idx = b * hidden_size * seq_len + h * seq_len + s;
        output[idx] = input[in_idx];
    }
}

// ============================================================================
// MoE CUDA Kernels
// ============================================================================

// Helper: SiLU
__device__ __forceinline__ float moe_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Kernel: Compute Router Logits + TopK Selection + Normalization (Fused)
__global__ void moe_router_topk_kernel(const float *x, const float *gate, const float *bias,
                                       float *router_logits, int *topk_indices, float *topk_weights,
                                       int num_tokens, int hidden_size, int num_experts, int num_experts_per_tok,
                                       bool use_expert_bias, bool norm_topk_prob, float routed_scaling_factor) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (t < num_tokens) {
        float local_scores[64]; 
        int local_indices[64];

        for (int e = 0; e < num_experts; e++) {
            float sum = 0.0f;
            for (int h = 0; h < hidden_size; h++) {
                sum += x[t * hidden_size + h] * gate[e * hidden_size + h];
            }
            router_logits[t * num_experts + e] = sum;
            
            float prob = 1.0f / (1.0f + expf(-sum));
            
            if (use_expert_bias && bias != nullptr) {
                prob += bias[e]; 
            }
            
            if (e < 64) {
                local_scores[e] = prob;
                local_indices[e] = e;
            }
        }

        for (int k = 0; k < num_experts_per_tok; k++) {
            float max_val = -FLT_MAX;
            int max_idx = -1;
            int swap_pos = -1;
            
            for (int i = k; i < num_experts; i++) {
                if (local_scores[i] > max_val) {
                    max_val = local_scores[i];
                    max_idx = local_indices[i];
                    swap_pos = i;
                }
            }
            
            if (swap_pos != -1) {
                float temp_score = local_scores[k];
                int temp_idx = local_indices[k];
                local_scores[k] = local_scores[swap_pos];
                local_indices[k] = local_indices[swap_pos];
                local_scores[swap_pos] = temp_score;
                local_indices[swap_pos] = temp_idx;
            }
        }

        float sum_weights = 0.0f;
        
        for (int k = 0; k < num_experts_per_tok; k++) {
            int expert_idx = local_indices[k];
            float logit = router_logits[t * num_experts + expert_idx];
            float prob = 1.0f / (1.0f + expf(-logit));
            local_scores[k] = prob;
            sum_weights += prob;
        }

        if (norm_topk_prob && sum_weights > 1e-6f) {
            for (int k = 0; k < num_experts_per_tok; k++) {
                local_scores[k] /= sum_weights;
            }
        }

        for (int k = 0; k < num_experts_per_tok; k++) {
            topk_indices[t * num_experts_per_tok + k] = local_indices[k];
            topk_weights[t * num_experts_per_tok + k] = local_scores[k] * routed_scaling_factor;
        }
    }
}

// Kernel: Batched Expert Execution
__global__ void moe_dispatch_kernel(const float *x, 
                                     const int *topk_indices, const float *topk_weights,
                                     float **w1_ptrs, float **w2_ptrs, float **w3_ptrs,
                                     float *output,
                                     int hidden_size, int expert_hidden_size, 
                                     int num_experts_per_tok) {
    int job_idx = blockIdx.x; 
    
    int token_idx = job_idx / num_experts_per_tok;
    int k_rank = job_idx % num_experts_per_tok;
    
    int expert_idx = topk_indices[job_idx];
    float route_weight = topk_weights[job_idx];
    
    const float *w1 = w1_ptrs[expert_idx];
    const float *w2 = w2_ptrs[expert_idx];
    const float *w3 = w3_ptrs[expert_idx];
    
    const float *x_token = x + token_idx * hidden_size;
    float *out_token = output + token_idx * hidden_size;

    for (int d = threadIdx.x; d < expert_hidden_size; d += blockDim.x) {
        float val_w1 = 0.0f;
        float val_w3 = 0.0f;
        int row_offset = d * hidden_size;
        
        for (int i = 0; i < hidden_size; i++) {
            float xi = x_token[i];
            val_w1 += w1[row_offset + i] * xi;
            val_w3 += w3[row_offset + i] * xi;
        }
        float gate_out = moe_silu(val_w1) * val_w3;
        
        for (int h = 0; h < hidden_size; h++) {
            float w2_val = w2[h * expert_hidden_size + d];
            float contribution = gate_out * w2_val * route_weight;
            
            atomicAdd(&out_token[h], contribution);
        }
    }
}

// ============================================================================
// CUDA Wrapper Functions - Interface for layer implementations
// ============================================================================

// Attention wrapper functions
namespace cuda_attn {
    // Per-layer GPU buffers (one per layer to avoid conflicts)
    struct AttnBuffers {
        float *x_gpu, *cos_gpu, *sin_gpu;
        float *q_proj_gpu, *k_proj_gpu, *v_proj_gpu, *o_proj_gpu;
        float *q_norm_gpu, *k_norm_gpu, *output_gpu;
        float *q_proj_out_gpu, *k_proj_out_gpu, *v_proj_out_gpu;
        float *q_normed_gpu, *k_normed_gpu;
        float *q_transposed_gpu, *k_transposed_gpu, *k_repeated_gpu, *v_transposed_gpu;
        float *attn_scores_gpu, *attn_out_gpu, *attn_out_transposed_gpu;
        bool initialized;
    };
    
    // Store buffers per layer (max 24 layers)
    static AttnBuffers buffers[24];
    
    void initialize(int layer_idx, int batch, int seq_len, int num_heads, int head_dim, int num_kv_heads,
                    float *cos, float *sin, float *q_proj, float *k_proj, 
                    float *v_proj, float *o_proj, float *q_norm, float *k_norm) {
        AttnBuffers& buf = buffers[layer_idx];
        if (buf.initialized) return;
        
        int hidden_size = num_heads * head_dim;
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.x_gpu, batch * seq_len * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.cos_gpu, seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.sin_gpu, seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.q_proj_gpu, num_heads * head_dim * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.k_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.v_proj_gpu, num_kv_heads * head_dim * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.o_proj_gpu, hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.q_norm_gpu, head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.k_norm_gpu, head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.output_gpu, batch * seq_len * hidden_size * sizeof(float)));
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.q_proj_out_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.k_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.v_proj_out_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.q_normed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.k_normed_gpu, batch * seq_len * num_kv_heads * head_dim * sizeof(float)));
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.q_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.k_transposed_gpu, batch * num_kv_heads * seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.k_repeated_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.v_transposed_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.attn_scores_gpu, batch * num_heads * seq_len * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.attn_out_gpu, batch * num_heads * seq_len * head_dim * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.attn_out_transposed_gpu, batch * seq_len * num_heads * head_dim * sizeof(float)));
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.cos_gpu, cos, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.sin_gpu, sin, seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.q_proj_gpu, q_proj, num_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.k_proj_gpu, k_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.v_proj_gpu, v_proj, num_kv_heads * head_dim * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.o_proj_gpu, o_proj, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.q_norm_gpu, q_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.k_norm_gpu, k_norm, head_dim * sizeof(float), cudaMemcpyHostToDevice));
        
        buf.initialized = true;
    }
    
    void forward(int layer_idx, float *x, float *cos, float *sin, float *q_proj, float *k_proj, 
                 float *v_proj, float *o_proj, float *q_norm, float *k_norm, 
                 float *output, int batch, int seq_len, int num_heads, 
                 int head_dim, int num_kv_heads) {
        AttnBuffers& buf = buffers[layer_idx];
        
        int hidden_size = num_heads * head_dim;
        int num_kv_groups = num_heads / num_kv_heads;
        int threads_per_block = 256;
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        
        dim3 block_size_matmul(TILE_SIZE, TILE_SIZE);
        dim3 grid_size_q((num_heads * head_dim + TILE_SIZE - 1) / TILE_SIZE, 
                         (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
        dim3 grid_size_kv((num_kv_heads * head_dim + TILE_SIZE - 1) / TILE_SIZE, 
                          (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
        
        attn_matmul_kernel<<<grid_size_q, block_size_matmul>>>(
            buf.x_gpu, buf.q_proj_gpu, buf.q_proj_out_gpu, batch, seq_len, hidden_size, num_heads * head_dim);
        attn_matmul_kernel<<<grid_size_kv, block_size_matmul>>>(
            buf.x_gpu, buf.k_proj_gpu, buf.k_proj_out_gpu, batch, seq_len, hidden_size, num_kv_heads * head_dim);
        attn_matmul_kernel<<<grid_size_kv, block_size_matmul>>>(
            buf.x_gpu, buf.v_proj_gpu, buf.v_proj_out_gpu, batch, seq_len, hidden_size, num_kv_heads * head_dim);
        
        int blocks_norm_q = (batch * seq_len * num_heads + threads_per_block - 1) / threads_per_block;
        int blocks_norm_kv = (batch * seq_len * num_kv_heads + threads_per_block - 1) / threads_per_block;
        
        attn_rms_norm_kernel<<<blocks_norm_q, threads_per_block>>>(
            buf.q_proj_out_gpu, buf.q_norm_gpu, buf.q_normed_gpu, batch, seq_len, num_heads, head_dim);
        attn_rms_norm_kernel<<<blocks_norm_kv, threads_per_block>>>(
            buf.k_proj_out_gpu, buf.k_norm_gpu, buf.k_normed_gpu, batch, seq_len, num_kv_heads, head_dim);
        
        int blocks_rope_q = (batch * num_heads * seq_len * head_dim + threads_per_block - 1) / threads_per_block;
        int blocks_rope_k = (batch * num_kv_heads * seq_len * head_dim + threads_per_block - 1) / threads_per_block;
        
        attn_rope_transpose_kernel<<<blocks_rope_q, threads_per_block>>>(
            buf.q_normed_gpu, buf.cos_gpu, buf.sin_gpu, buf.q_transposed_gpu, batch, seq_len, num_heads, head_dim);
        attn_rope_transpose_kernel<<<blocks_rope_k, threads_per_block>>>(
            buf.k_normed_gpu, buf.cos_gpu, buf.sin_gpu, buf.k_transposed_gpu, batch, seq_len, num_kv_heads, head_dim);
        
        int blocks_repeat = (batch * num_kv_heads * num_kv_groups * seq_len * head_dim + threads_per_block - 1) / threads_per_block;
        attn_repeat_kv_kernel<<<blocks_repeat, threads_per_block>>>(
            buf.k_transposed_gpu, buf.v_proj_out_gpu, buf.k_repeated_gpu, buf.v_transposed_gpu,
            batch, seq_len, num_heads, num_kv_heads, head_dim, num_kv_groups);
        
        float scale = 1.0f / sqrtf((float)head_dim);
        dim3 block_size_qk(QK_TILE_SIZE, QK_TILE_SIZE);
        int total_heads = batch * num_heads;
        dim3 grid_size_qk((seq_len + QK_TILE_SIZE - 1) / QK_TILE_SIZE, 
                          (seq_len + QK_TILE_SIZE - 1) / QK_TILE_SIZE, 
                          total_heads);
        attn_qk_matmul_kernel<<<grid_size_qk, block_size_qk>>>(
            buf.q_transposed_gpu, buf.k_repeated_gpu, buf.attn_scores_gpu, batch, num_heads, seq_len, head_dim, scale);
        
        int blocks_qk = (batch * num_heads * seq_len * seq_len + threads_per_block - 1) / threads_per_block;
        attn_causal_mask_kernel<<<blocks_qk, threads_per_block>>>(
            buf.attn_scores_gpu, batch, num_heads, seq_len);
        
        int blocks_softmax = (batch * num_heads * seq_len + threads_per_block - 1) / threads_per_block;
        attn_softmax_kernel<<<blocks_softmax, threads_per_block>>>(
            buf.attn_scores_gpu, buf.attn_scores_gpu, batch, num_heads, seq_len);
        
        dim3 block_size_av(AV_TILE_SIZE, AV_TILE_SIZE);
        int total_heads_av = batch * num_heads;
        dim3 grid_size_av((head_dim + AV_TILE_SIZE - 1) / AV_TILE_SIZE,
                          (seq_len + AV_TILE_SIZE - 1) / AV_TILE_SIZE, 
                          total_heads_av);
        attn_v_matmul_kernel<<<grid_size_av, block_size_av>>>(
            buf.attn_scores_gpu, buf.v_transposed_gpu, buf.attn_out_gpu, batch, num_heads, seq_len, head_dim);
        
        int blocks_transpose = (batch * seq_len * num_heads * head_dim + threads_per_block - 1) / threads_per_block;
        attn_transpose_out_kernel<<<blocks_transpose, threads_per_block>>>(
            buf.attn_out_gpu, buf.attn_out_transposed_gpu, batch, num_heads, seq_len, head_dim);
        
        dim3 grid_size_o((hidden_size + TILE_SIZE - 1) / TILE_SIZE, 
                         (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
        attn_matmul_kernel<<<grid_size_o, block_size_matmul>>>(
            buf.attn_out_transposed_gpu, buf.o_proj_gpu, buf.output_gpu, batch, seq_len, hidden_size, hidden_size);
        
        CHECK_CUDA_KERNEL(cudaDeviceSynchronize());
        CHECK_CUDA_KERNEL(cudaMemcpy(output, buf.output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

// Convolution wrapper functions
namespace cuda_conv {
    struct ConvBuffers {
        float *x_gpu, *conv_weight_gpu, *in_proj_weight_gpu, *out_proj_weight_gpu, *output_gpu;
        float *in_proj_out_gpu, *BCx_gpu;
        float *B_gpu, *C_gpu, *x_gate_gpu, *Bx_gpu;
        float *conv_out_gpu, *y_pre_gpu, *y_pre_transposed_gpu;
        bool initialized;
    };
    
    static ConvBuffers buffers[24];
    
    void initialize(int layer_idx, int batch, int seq_len, int hidden_size, int kernel_size,
                    float *conv_weight, float *in_proj_weight, float *out_proj_weight) {
        ConvBuffers& buf = buffers[layer_idx];
        if (buf.initialized) return;
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.x_gpu, batch * seq_len * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.conv_weight_gpu, hidden_size * kernel_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.in_proj_weight_gpu, 3 * hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.out_proj_weight_gpu, hidden_size * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.output_gpu, batch * seq_len * hidden_size * sizeof(float)));
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.in_proj_out_gpu, batch * seq_len * 3 * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.BCx_gpu, batch * 3 * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.B_gpu, batch * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.C_gpu, batch * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.x_gate_gpu, batch * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.Bx_gpu, batch * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.conv_out_gpu, batch * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.y_pre_gpu, batch * hidden_size * seq_len * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.y_pre_transposed_gpu, batch * seq_len * hidden_size * sizeof(float)));
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.conv_weight_gpu, conv_weight, hidden_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.in_proj_weight_gpu, in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.out_proj_weight_gpu, out_proj_weight, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        
        buf.initialized = true;
    }
    
    void forward(int layer_idx, float *x, float *conv_weight, float *in_proj_weight, float *out_proj_weight,
                 float *output, int batch, int seq_len, int hidden_size, int kernel_size) {
        ConvBuffers& buf = buffers[layer_idx];
        
        int threads_per_block = 256;
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        
        dim3 block_size_matmul(TILE_SIZE, TILE_SIZE);
        dim3 grid_size_in_proj((3 * hidden_size + TILE_SIZE - 1) / TILE_SIZE, 
                               (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
        attn_matmul_kernel<<<grid_size_in_proj, block_size_matmul>>>(
            buf.x_gpu, buf.in_proj_weight_gpu, buf.in_proj_out_gpu, batch, seq_len, hidden_size, 3 * hidden_size);
        
        int blocks_reshape = (batch * seq_len * 3 * hidden_size + threads_per_block - 1) / threads_per_block;
        conv_reshape_transpose_kernel<<<blocks_reshape, threads_per_block>>>(
            buf.in_proj_out_gpu, buf.BCx_gpu, batch, seq_len, 3 * hidden_size);
        
        int blocks_split = (batch * hidden_size * seq_len + threads_per_block - 1) / threads_per_block;
        conv_split_kernel<<<blocks_split, threads_per_block>>>(
            buf.BCx_gpu, buf.B_gpu, buf.C_gpu, buf.x_gate_gpu, batch, hidden_size, seq_len);
        
        int blocks_mul = (batch * hidden_size * seq_len + threads_per_block - 1) / threads_per_block;
        conv_elementwise_mul_kernel<<<blocks_mul, threads_per_block>>>(
            buf.B_gpu, buf.x_gate_gpu, buf.Bx_gpu, batch * hidden_size * seq_len);
        
        conv_causal_conv1d_kernel<<<blocks_mul, threads_per_block>>>(
            buf.Bx_gpu, buf.conv_weight_gpu, buf.conv_out_gpu, batch, hidden_size, seq_len, kernel_size);
        
        conv_elementwise_mul_kernel<<<blocks_mul, threads_per_block>>>(
            buf.C_gpu, buf.conv_out_gpu, buf.y_pre_gpu, batch * hidden_size * seq_len);
        
        int blocks_transpose = (batch * seq_len * hidden_size + threads_per_block - 1) / threads_per_block;
        conv_transpose_kernel<<<blocks_transpose, threads_per_block>>>(
            buf.y_pre_gpu, buf.y_pre_transposed_gpu, batch, hidden_size, seq_len);
        
        dim3 grid_size_out_proj((hidden_size + TILE_SIZE - 1) / TILE_SIZE, 
                                (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
        attn_matmul_kernel<<<grid_size_out_proj, block_size_matmul>>>(
            buf.y_pre_transposed_gpu, buf.out_proj_weight_gpu, buf.output_gpu, batch, seq_len, hidden_size, hidden_size);
        
        CHECK_CUDA_KERNEL(cudaDeviceSynchronize());
        CHECK_CUDA_KERNEL(cudaMemcpy(output, buf.output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

// MoE wrapper functions
namespace cuda_moe {
    struct MoeBuffers {
        float *x_gpu, *gate_gpu, *expert_bias_gpu, *output_gpu;
        float *router_logits_gpu;
        int *topk_indices_gpu;
        float *topk_weights_gpu;
        float **expert_w1_gpu, **expert_w2_gpu, **expert_w3_gpu;
        float **expert_w1_gpu_ptrs, **expert_w2_gpu_ptrs, **expert_w3_gpu_ptrs;
        int num_experts;
        bool initialized;
    };
    
    static MoeBuffers buffers[24];
    
    void initialize(int layer_idx, int batch, int seq_len, int hidden_size, int num_experts, 
                    int num_experts_per_tok, int expert_hidden_size,
                    float *gate, float **expert_w1, float **expert_w2, float **expert_w3, float *expert_bias) {
        MoeBuffers& buf = buffers[layer_idx];
        if (buf.initialized) return;
        
        buf.num_experts = num_experts;
        int num_tokens = batch * seq_len;
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.x_gpu, num_tokens * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.gate_gpu, num_experts * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_bias_gpu, num_experts * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.output_gpu, num_tokens * hidden_size * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.router_logits_gpu, num_tokens * num_experts * sizeof(float)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.topk_indices_gpu, num_tokens * num_experts_per_tok * sizeof(int)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.topk_weights_gpu, num_tokens * num_experts_per_tok * sizeof(float)));
        
        buf.expert_w1_gpu = (float**)malloc(num_experts * sizeof(float*));
        buf.expert_w2_gpu = (float**)malloc(num_experts * sizeof(float*));
        buf.expert_w3_gpu = (float**)malloc(num_experts * sizeof(float*));
        
        for (int i = 0; i < num_experts; i++) {
            CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_w1_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
            CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_w2_gpu[i], hidden_size * expert_hidden_size * sizeof(float)));
            CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_w3_gpu[i], expert_hidden_size * hidden_size * sizeof(float)));
        }
        
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_w1_gpu_ptrs, num_experts * sizeof(float*)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_w2_gpu_ptrs, num_experts * sizeof(float*)));
        CHECK_CUDA_KERNEL(cudaMalloc(&buf.expert_w3_gpu_ptrs, num_experts * sizeof(float*)));
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.gate_gpu, gate, num_experts * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_bias_gpu, expert_bias, num_experts * sizeof(float), cudaMemcpyHostToDevice));
        
        for (int i = 0; i < num_experts; i++) {
            CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_w1_gpu[i], expert_w1[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_w2_gpu[i], expert_w2[i], hidden_size * expert_hidden_size * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_w3_gpu[i], expert_w3[i], expert_hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        }
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_w1_gpu_ptrs, buf.expert_w1_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_w2_gpu_ptrs, buf.expert_w2_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.expert_w3_gpu_ptrs, buf.expert_w3_gpu, num_experts * sizeof(float*), cudaMemcpyHostToDevice));
        
        buf.initialized = true;
    }
    
    void forward(int layer_idx, float *x, float *gate, float **expert_w1, float **expert_w2, float **expert_w3,
                 float *expert_bias, float *output, int batch, int seq_len, int hidden_size, 
                 int num_experts, int num_experts_per_tok, int expert_hidden_size) {
        MoeBuffers& buf = buffers[layer_idx];
        
        int num_tokens = batch * seq_len;
        int threads_per_block = 256;
        
        CHECK_CUDA_KERNEL(cudaMemcpy(buf.x_gpu, x, num_tokens * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_KERNEL(cudaMemset(buf.output_gpu, 0, num_tokens * hidden_size * sizeof(float)));
        
        int blocks_router = (num_tokens + threads_per_block - 1) / threads_per_block;
        
        moe_router_topk_kernel<<<blocks_router, threads_per_block>>>(
            buf.x_gpu, buf.gate_gpu, buf.expert_bias_gpu, 
            buf.router_logits_gpu, buf.topk_indices_gpu, buf.topk_weights_gpu,
            num_tokens, hidden_size, num_experts, num_experts_per_tok,
            USE_EXPERT_BIAS, NORM_TOPK_PROB, ROUTED_SCALING_FACTOR);
        CHECK_CUDA_KERNEL(cudaGetLastError());
        
        int total_jobs = num_tokens * num_experts_per_tok;
        moe_dispatch_kernel<<<total_jobs, threads_per_block>>>(
            buf.x_gpu, buf.topk_indices_gpu, buf.topk_weights_gpu,
            buf.expert_w1_gpu_ptrs, buf.expert_w2_gpu_ptrs, buf.expert_w3_gpu_ptrs,
            buf.output_gpu,
            hidden_size, expert_hidden_size, num_experts_per_tok);
        CHECK_CUDA_KERNEL(cudaGetLastError());
        
        CHECK_CUDA_KERNEL(cudaDeviceSynchronize());
        CHECK_CUDA_KERNEL(cudaMemcpy(output, buf.output_gpu, num_tokens * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

