#include "conv.h"
#include "util.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

#define TILE_SIZE 32

static float *x_gpu, *conv_weight_gpu, *in_proj_weight_gpu, *out_proj_weight_gpu, *output_gpu;
static float *in_proj_out_gpu, *BCx_gpu;
static float *B_gpu, *C_gpu, *x_gate_gpu, *Bx_gpu;
static float *conv_out_gpu, *y_pre_gpu, *y_pre_transposed_gpu;

// CUDA Kernel: Matrix multiplication (reused from attn)
__global__ void matmul_kernel(const float *x, const float *weight, float *output,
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

// CUDA Kernel: Reshape and transpose
__global__ void reshape_transpose_kernel(const float *input, float *output,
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
__global__ void split_kernel(const float *BCx, float *B, float *C, float *x_gate,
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
__global__ void elementwise_mul_kernel(const float *a, const float *b, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = a[idx] * b[idx];
    }
}

// CUDA Kernel: Causal conv1d
__global__ void causal_conv1d_kernel(const float *input, const float *weight, float *output,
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
__global__ void transpose_kernel(const float *input, float *output,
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

void conv_initialize(int batch, int seq_len, int hidden_size, int kernel_size,
                     float *conv_weight, float *in_proj_weight, float *out_proj_weight) {
    CHECK_CUDA(cudaMalloc(&x_gpu, batch * seq_len * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_weight_gpu, hidden_size * kernel_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&in_proj_weight_gpu, 3 * hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&out_proj_weight_gpu, hidden_size * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&output_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    // Allocate intermediate buffers
    CHECK_CUDA(cudaMalloc(&in_proj_out_gpu, batch * seq_len * 3 * hidden_size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&BCx_gpu, batch * 3 * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&B_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&C_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&x_gate_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&Bx_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&conv_out_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_gpu, batch * hidden_size * seq_len * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&y_pre_transposed_gpu, batch * seq_len * hidden_size * sizeof(float)));
    
    // Copy static weights to GPU
    CHECK_CUDA(cudaMemcpy(conv_weight_gpu, conv_weight, hidden_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(in_proj_weight_gpu, in_proj_weight, 3 * hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(out_proj_weight_gpu, out_proj_weight, hidden_size * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
}

void conv(float *x, float *conv_weight, float *in_proj_weight, float *out_proj_weight,
          float *output, int batch, int seq_len, int hidden_size, int kernel_size) {
    
    int threads_per_block = 256;
    
    // Copy input data to GPU
    CHECK_CUDA(cudaMemcpy(x_gpu, x, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyHostToDevice));
    
    // Step 1: in_proj: (batch, seq_len, hidden_size) -> (batch, seq_len, 3*hidden_size)
    dim3 block_size_matmul(TILE_SIZE, TILE_SIZE);
    dim3 grid_size_in_proj((3 * hidden_size + TILE_SIZE - 1) / TILE_SIZE, 
                           (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
    matmul_kernel<<<grid_size_in_proj, block_size_matmul>>>(
        x_gpu, in_proj_weight_gpu, in_proj_out_gpu, batch, seq_len, hidden_size, 3 * hidden_size);
    
    // Step 2: Reshape and transpose to (batch, 3*hidden_size, seq_len)
    int blocks_reshape = (batch * seq_len * 3 * hidden_size + threads_per_block - 1) / threads_per_block;
    reshape_transpose_kernel<<<blocks_reshape, threads_per_block>>>(
        in_proj_out_gpu, BCx_gpu, batch, seq_len, 3 * hidden_size);
    
    // Step 3: Split into B, C, x_gate
    int blocks_split = (batch * hidden_size * seq_len + threads_per_block - 1) / threads_per_block;
    split_kernel<<<blocks_split, threads_per_block>>>(
        BCx_gpu, B_gpu, C_gpu, x_gate_gpu, batch, hidden_size, seq_len);
    
    // Step 4: Bx = B * x_gate (element-wise)
    int blocks_mul = (batch * hidden_size * seq_len + threads_per_block - 1) / threads_per_block;
    elementwise_mul_kernel<<<blocks_mul, threads_per_block>>>(
        B_gpu, x_gate_gpu, Bx_gpu, batch * hidden_size * seq_len);
    
    // Step 5: Apply causal conv1d on Bx
    causal_conv1d_kernel<<<blocks_mul, threads_per_block>>>(
        Bx_gpu, conv_weight_gpu, conv_out_gpu, batch, hidden_size, seq_len, kernel_size);
    
    // Step 6: y_pre = C * conv_out (element-wise)
    elementwise_mul_kernel<<<blocks_mul, threads_per_block>>>(
        C_gpu, conv_out_gpu, y_pre_gpu, batch * hidden_size * seq_len);
    
    // Step 7: Transpose back: (batch, hidden_size, seq_len) -> (batch, seq_len, hidden_size)
    int blocks_transpose = (batch * seq_len * hidden_size + threads_per_block - 1) / threads_per_block;
    transpose_kernel<<<blocks_transpose, threads_per_block>>>(
        y_pre_gpu, y_pre_transposed_gpu, batch, hidden_size, seq_len);
    
    // Step 8: out_proj: (batch, seq_len, hidden_size) -> (batch, seq_len, hidden_size)
    dim3 grid_size_out_proj((hidden_size + TILE_SIZE - 1) / TILE_SIZE, 
                            (seq_len + TILE_SIZE - 1) / TILE_SIZE, batch);
    matmul_kernel<<<grid_size_out_proj, block_size_matmul>>>(
        y_pre_transposed_gpu, out_proj_weight_gpu, output_gpu, batch, seq_len, hidden_size, hidden_size);
    
    CHECK_CUDA(cudaDeviceSynchronize());
    
    // Copy result back to host
    CHECK_CUDA(cudaMemcpy(output, output_gpu, batch * seq_len * hidden_size * sizeof(float), cudaMemcpyDeviceToHost));
}

void conv_finalize() {
    CHECK_CUDA(cudaFree(x_gpu));
    CHECK_CUDA(cudaFree(conv_weight_gpu));
    CHECK_CUDA(cudaFree(in_proj_weight_gpu));
    CHECK_CUDA(cudaFree(out_proj_weight_gpu));
    CHECK_CUDA(cudaFree(output_gpu));
    CHECK_CUDA(cudaFree(in_proj_out_gpu));
    CHECK_CUDA(cudaFree(BCx_gpu));
    CHECK_CUDA(cudaFree(B_gpu));
    CHECK_CUDA(cudaFree(C_gpu));
    CHECK_CUDA(cudaFree(x_gate_gpu));
    CHECK_CUDA(cudaFree(Bx_gpu));
    CHECK_CUDA(cudaFree(conv_out_gpu));
    CHECK_CUDA(cudaFree(y_pre_gpu));
    CHECK_CUDA(cudaFree(y_pre_transposed_gpu));
}
