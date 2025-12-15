#include "model.h"
#include "model_loader.h"
#include <mpi.h>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <random>
#include <cstring>
#include <vector>
#include <unordered_map>

// Forward declarations for CUDA kernel wrappers
namespace cuda_attn {
    void initialize(int layer_idx, int batch, int seq_len, int num_heads, int head_dim, int num_kv_heads,
                    float *cos, float *sin, float *q_proj, float *k_proj, 
                    float *v_proj, float *o_proj, float *q_norm, float *k_norm);
    void forward(int layer_idx, float *x, float *cos, float *sin, float *q_proj, float *k_proj, 
                 float *v_proj, float *o_proj, float *q_norm, float *k_norm, 
                 float *output, int batch, int seq_len, int num_heads, 
                 int head_dim, int num_kv_heads);
}

namespace cuda_conv {
    void initialize(int layer_idx, int batch, int seq_len, int hidden_size, int kernel_size,
                    float *conv_weight, float *in_proj_weight, float *out_proj_weight);
    void forward(int layer_idx, float *x, float *conv_weight, float *in_proj_weight, float *out_proj_weight,
                 float *output, int batch, int seq_len, int hidden_size, int kernel_size);
}

namespace cuda_moe {
    void initialize(int layer_idx, int batch, int seq_len, int hidden_size, int num_experts, 
                    int num_experts_per_tok, int expert_hidden_size,
                    float *gate, float **expert_w1, float **expert_w2, float **expert_w3, float *expert_bias);
    void forward(int layer_idx, float *x, float *gate, float **expert_w1, float **expert_w2, float **expert_w3,
                 float *expert_bias, float *output, int batch, int seq_len, int hidden_size, 
                 int num_experts, int num_experts_per_tok, int expert_hidden_size);
}

// Global model loader
std::unique_ptr<ModelLoader> g_model_loader;

// ============================================================================
// Large Block Implementations
// ============================================================================

// MLP implementation
MLP::MLP(const std::string& w1_file, const std::string& w2_file, const std::string& w3_file) {
    w1_ = Tensor::load_from_file(w1_file);
    w2_ = Tensor::load_from_file(w2_file);
    w3_ = Tensor::load_from_file(w3_file);
}

void MLP::forward(const Tensor& x, Tensor& y) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t intermediate_size = w1_.size(0);
    
    Tensor x_flat = x.view({batch * seq_len, hidden_size});
    
    Tensor gate({batch * seq_len, intermediate_size});
    tensor_ops::matmul_transposed(x_flat, w1_, gate);
    Tensor gate_silu({batch * seq_len, intermediate_size});
    tensor_ops::silu(gate, gate_silu);
    
    Tensor up({batch * seq_len, intermediate_size});
    tensor_ops::matmul_transposed(x_flat, w3_, up);
    
    Tensor hidden({batch * seq_len, intermediate_size});
    tensor_ops::mul(gate_silu, up, hidden);
    
    Tensor y_flat({batch * seq_len, hidden_size});
    tensor_ops::matmul_transposed(hidden, w2_, y_flat);
    
    if (y.size() == 0) {
        y = Tensor({batch, seq_len, hidden_size});
    }
    std::memcpy(y.data(), y_flat.data(), y.size() * sizeof(float));
}

// Helper struct to safely access private members of MLP
// This assumes standard C++ layout compatibility with the MLP class
struct MLP_Accessor {
    Tensor w1;
    Tensor w3;
    Tensor w2;
};

// Global map to store layer indices for SparseMoeBlock
static std::unordered_map<const SparseMoeBlock*, int> g_moe_layer_map;

SparseMoeBlock::SparseMoeBlock(int layer_idx) { // Removed initializer list
    g_moe_layer_map[this] = layer_idx;

    std::stringstream ss;
    ss << "layers." << layer_idx << ".feed_forward.gate.weight";
    gate_ = Tensor::load_from_file(ss.str());
    
    experts_.reserve(NUM_EXPERTS);
    for (size_t i = 0; i < NUM_EXPERTS; i++) {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.experts." << i << ".w3.weight";
        
        experts_.emplace_back(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
    
    if (USE_EXPERT_BIAS) {
        std::stringstream ss_bias;
        ss_bias << "layers." << layer_idx << ".feed_forward.expert_bias";
        expert_bias_ = Tensor::load_from_file(ss_bias.str());
    }
}

void SparseMoeBlock::forward(const Tensor& x, Tensor& y, Tensor& router_logits) {
    int layer_idx = g_moe_layer_map[this];

    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t expert_hidden_size = MOE_INTERMEDIATE_SIZE;

    if (y.size() == 0) {
        y = Tensor({batch, seq_len, hidden_size});
    }

    // Static buffers to hold pointers to expert weights
    static bool initialized[24] = {false};
    static std::vector<float*> w1_ptrs[24];
    static std::vector<float*> w2_ptrs[24];
    static std::vector<float*> w3_ptrs[24];

    if (!initialized[layer_idx]) {
        w1_ptrs[layer_idx].resize(NUM_EXPERTS);
        w2_ptrs[layer_idx].resize(NUM_EXPERTS);
        w3_ptrs[layer_idx].resize(NUM_EXPERTS);

        for (size_t i = 0; i < NUM_EXPERTS; i++) {
             // Safe access using layout struct
             MLP_Accessor* accessor = reinterpret_cast<MLP_Accessor*>(&experts_[i]);
             
             w1_ptrs[layer_idx][i] = accessor->w1.data();
             w3_ptrs[layer_idx][i] = accessor->w3.data();
             w2_ptrs[layer_idx][i] = accessor->w2.data();
        }

        cuda_moe::initialize(layer_idx, batch, seq_len, hidden_size, NUM_EXPERTS, 
                             NUM_EXPERTS_PER_TOK, expert_hidden_size,
                             gate_.data(), 
                             w1_ptrs[layer_idx].data(), 
                             w2_ptrs[layer_idx].data(), 
                             w3_ptrs[layer_idx].data(), 
                             expert_bias_.data());
        initialized[layer_idx] = true;
    }

    cuda_moe::forward(layer_idx, 
                      const_cast<float*>(x.data()), 
                      gate_.data(), 
                      w1_ptrs[layer_idx].data(), 
                      w2_ptrs[layer_idx].data(), 
                      w3_ptrs[layer_idx].data(), 
                      expert_bias_.data(),
                      y.data(), 
                      batch, seq_len, hidden_size, 
                      NUM_EXPERTS, NUM_EXPERTS_PER_TOK, expert_hidden_size);
}

// Attention implementation
Attention::Attention(int layer_idx) : layer_idx_(layer_idx) {
    std::stringstream ss_q, ss_k, ss_v, ss_o, ss_q_ln, ss_k_ln;
    ss_q << "layers." << layer_idx << ".self_attn.q_proj.weight";
    ss_k << "layers." << layer_idx << ".self_attn.k_proj.weight";
    ss_v << "layers." << layer_idx << ".self_attn.v_proj.weight";
    ss_o << "layers." << layer_idx << ".self_attn.out_proj.weight";
    ss_q_ln << "layers." << layer_idx << ".self_attn.q_layernorm.weight";
    ss_k_ln << "layers." << layer_idx << ".self_attn.k_layernorm.weight";
    
    q_proj_ = Tensor::load_from_file(ss_q.str());
    k_proj_ = Tensor::load_from_file(ss_k.str());
    v_proj_ = Tensor::load_from_file(ss_v.str());
    o_proj_ = Tensor::load_from_file(ss_o.str());
    
    q_layernorm_ = std::make_unique<RMSNorm>(ss_q_ln.str());
    k_layernorm_ = std::make_unique<RMSNorm>(ss_k_ln.str());
    
    q_norm_weight_ = Tensor::load_from_file(ss_q_ln.str());
    k_norm_weight_ = Tensor::load_from_file(ss_k_ln.str());
}

void Attention::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                       const Tensor* attention_mask, Tensor& output) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    
    static bool initialized[24] = {false};
    if (!initialized[layer_idx_]) {
        cuda_attn::initialize(layer_idx_, batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM, NUM_KEY_VALUE_HEADS,
                              const_cast<float*>(cos.data()), const_cast<float*>(sin.data()),
                              q_proj_.data(), k_proj_.data(), v_proj_.data(), o_proj_.data(),
                              q_norm_weight_.data(), k_norm_weight_.data());
        initialized[layer_idx_] = true;
    }
    
    if (output.size() == 0) {
        output = Tensor({batch, seq_len, hidden_size});
    }
    
    cuda_attn::forward(layer_idx_, 
                      const_cast<float*>(x.data()), 
                      const_cast<float*>(cos.data()), 
                      const_cast<float*>(sin.data()),
                      q_proj_.data(), k_proj_.data(), v_proj_.data(), o_proj_.data(),
                      q_norm_weight_.data(), k_norm_weight_.data(),
                      output.data(),
                      batch, seq_len, NUM_ATTENTION_HEADS, HEAD_DIM, NUM_KEY_VALUE_HEADS);
}

// ShortConv implementation
ShortConv::ShortConv(int layer_idx) : layer_idx_(layer_idx) {
    std::stringstream ss_conv, ss_in, ss_out;
    ss_conv << "layers." << layer_idx << ".conv.conv.weight";
    ss_in << "layers." << layer_idx << ".conv.in_proj.weight";
    ss_out << "layers." << layer_idx << ".conv.out_proj.weight";
    
    conv_weight_ = Tensor::load_from_file(ss_conv.str());
    in_proj_weight_ = Tensor::load_from_file(ss_in.str());
    out_proj_weight_ = Tensor::load_from_file(ss_out.str());
    
    if (USE_CONV_BIAS) {
        std::stringstream ss_conv_bias, ss_in_bias, ss_out_bias;
        ss_conv_bias << "layers." << layer_idx << ".conv.conv.bias";
        ss_in_bias << "layers." << layer_idx << ".conv.in_proj.bias";
        ss_out_bias << "layers." << layer_idx << ".conv.out_proj.bias";
        
        if (g_model_loader->has_tensor(ss_conv_bias.str())) {
            conv_bias_ = Tensor::load_from_file(ss_conv_bias.str());
        }
        if (g_model_loader->has_tensor(ss_in_bias.str())) {
            in_proj_bias_ = Tensor::load_from_file(ss_in_bias.str());
        }
        if (g_model_loader->has_tensor(ss_out_bias.str())) {
            out_proj_bias_ = Tensor::load_from_file(ss_out_bias.str());
        }
    }
}

void ShortConv::forward(const Tensor& x, Tensor& y) {
    size_t batch = x.size(0);
    size_t seq_len = x.size(1);
    size_t hidden_size = x.size(2);
    size_t kernel_size = CONV_L_CACHE;
    
    static bool initialized[24] = {false};
    if (!initialized[layer_idx_]) {
        cuda_conv::initialize(layer_idx_, batch, seq_len, hidden_size, kernel_size,
                              conv_weight_.data(), in_proj_weight_.data(), out_proj_weight_.data());
        initialized[layer_idx_] = true;
    }
    
    if (y.size() == 0) {
        y = Tensor({batch, seq_len, hidden_size});
    }
    
    cuda_conv::forward(layer_idx_,
                      const_cast<float*>(x.data()),
                      conv_weight_.data(), in_proj_weight_.data(), out_proj_weight_.data(),
                      y.data(),
                      batch, seq_len, hidden_size, kernel_size);
}

// DecoderLayer implementation
DecoderLayer::DecoderLayer(int layer_idx, bool is_attention_layer)
    : layer_idx_(layer_idx), is_attention_layer_(is_attention_layer) {
    
    std::stringstream ss_norm1, ss_norm2;
    ss_norm1 << "layers." << layer_idx << ".operator_norm.weight";
    ss_norm2 << "layers." << layer_idx << ".ffn_norm.weight";
    
    input_layernorm_ = std::make_unique<RMSNorm>(ss_norm1.str());
    post_attention_layernorm_ = std::make_unique<RMSNorm>(ss_norm2.str());
    
    if (is_attention_layer) {
        self_attn_ = std::make_unique<Attention>(layer_idx);
    } else {
        short_conv_ = std::make_unique<ShortConv>(layer_idx);
    }
    
    if (static_cast<size_t>(layer_idx) >= NUM_DENSE_LAYERS) {
        moe_block_ = std::make_unique<SparseMoeBlock>(layer_idx);
    } else {
        std::stringstream ss_w1, ss_w2, ss_w3;
        ss_w1 << "layers." << layer_idx << ".feed_forward.w1.weight";
        ss_w2 << "layers." << layer_idx << ".feed_forward.w2.weight";
        ss_w3 << "layers." << layer_idx << ".feed_forward.w3.weight";
        dense_mlp_ = std::make_unique<MLP>(ss_w1.str(), ss_w2.str(), ss_w3.str());
    }
}

void DecoderLayer::forward(const Tensor& x, const Tensor& cos, const Tensor& sin,
                          const Tensor* attention_mask, Tensor& output) {
    Tensor normed_input(x.shape());
    input_layernorm_->forward(x, normed_input);
    
    Tensor attn_output(x.shape());
    if (is_attention_layer_) {
        self_attn_->forward(normed_input, cos, sin, attention_mask, attn_output);
    } else {
        short_conv_->forward(normed_input, attn_output);
    }
    
    Tensor hidden_states(x.shape());
    tensor_ops::add(x, attn_output, hidden_states);
    
    Tensor normed_hidden(x.shape());
    post_attention_layernorm_->forward(hidden_states, normed_hidden);
    
    Tensor ffn_output;
    if (moe_block_) {
        Tensor router_logits;
        moe_block_->forward(normed_hidden, ffn_output, router_logits);
    } else {
        dense_mlp_->forward(normed_hidden, ffn_output);
    }
    
    tensor_ops::add(hidden_states, ffn_output, output);
}

// ============================================================================
// LFM2Model Implementation
// ============================================================================

LFM2Model::LFM2Model(const std::string& model_file, int pipeline_rank, int pipeline_size) 
    : pipeline_rank_(pipeline_rank), pipeline_size_(pipeline_size) {
    
    int mpi_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    
    gpu_id_ = pipeline_rank;
    CHECK_CUDA(cudaSetDevice(gpu_id_));
    
    size_t layers_per_stage = NUM_HIDDEN_LAYERS / pipeline_size;
    start_layer_idx_ = pipeline_rank * layers_per_stage;
    end_layer_idx_ = (pipeline_rank == pipeline_size - 1) ? NUM_HIDDEN_LAYERS : (pipeline_rank + 1) * layers_per_stage;
    
    if (mpi_rank == 0) {
        std::cout << "Loading LFM2-8B-A1B model from " << model_file << std::endl;
        std::cout << "Pipeline Parallelism: " << pipeline_size << " stages" << std::endl;
    }
    
    g_model_loader = std::make_unique<ModelLoader>(model_file);
    
    setup_pipeline();
    
    if (is_first_stage()) {
        load_embeddings();
    }
    
    load_layers();
    
    if (is_last_stage()) {
        load_output_layers();
    }
    
    if (is_first_stage()) {
        rotary_emb_ = std::make_unique<RotaryEmbedding>();
    }
    
    std::cout << "[MPI Rank " << mpi_rank << "] Model loaded successfully!" << std::endl;
}

void LFM2Model::load_embeddings() {
    std::cout << "Loading embeddings..." << std::endl;
    embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
    if (embed_tokens_.ndim() != 2) {
        std::cerr << "Error: embed_tokens_ should be 2D, but got " << embed_tokens_.ndim() << "D" << std::endl;
        exit(1);
    }
    if (embed_tokens_.size(0) != VOCAB_SIZE || embed_tokens_.size(1) != HIDDEN_SIZE) {
        std::cerr << "Error: embed_tokens_ shape mismatch. Expected (" << VOCAB_SIZE << ", " << HIDDEN_SIZE 
                  << "), but got (" << embed_tokens_.size(0) << ", " << embed_tokens_.size(1) << ")" << std::endl;
        exit(1);
    }
    std::cout << "Embeddings loaded successfully. Shape: (" << embed_tokens_.size(0) << ", " << embed_tokens_.size(1) << ")" << std::endl;
}

void LFM2Model::setup_pipeline() {
    // Basic setup only - keeping P2P setup in case needed later, but simplified
    if (pipeline_size_ > 1) {
        for (int i = 0; i < pipeline_size_; i++) {
            for (int j = 0; j < pipeline_size_; j++) {
                if (i != j) {
                    int can_access;
                    CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, i, j));
                    if (can_access) {
                        CHECK_CUDA(cudaSetDevice(i));
                        CHECK_CUDA(cudaDeviceEnablePeerAccess(j, 0));
                    }
                }
            }
        }
        CHECK_CUDA(cudaSetDevice(gpu_id_));
    }
    
    // Allocate unused buffers just to maintain state consistency if needed
    size_t max_buffer_size = MAX_POSITION_EMBEDDINGS * HIDDEN_SIZE * sizeof(float);
    CHECK_CUDA(cudaMalloc(&recv_buffer_gpu_, max_buffer_size));
    CHECK_CUDA(cudaMalloc(&send_buffer_gpu_, max_buffer_size));
}

void LFM2Model::load_layers() {
    size_t num_layers = end_layer_idx_ - start_layer_idx_;
    layers_.reserve(num_layers);
    
    for (size_t i = start_layer_idx_; i < end_layer_idx_; i++) {
        bool is_attention = (LAYER_TYPES[i] == 0);
        layers_.push_back(std::make_unique<DecoderLayer>(i, is_attention));
    }
}

void LFM2Model::load_output_layers() {
    norm_ = std::make_unique<RMSNorm>("embedding_norm.weight");
    if (g_model_loader->has_tensor("lm_head.weight")) {
        lm_head_ = Tensor::load_from_file("lm_head.weight");
        if (lm_head_.ndim() != 2) {
            std::cerr << "Error: lm_head_ should be 2D, but got " << lm_head_.ndim() << "D" << std::endl;
            exit(1);
        }
        if (lm_head_.size(0) != VOCAB_SIZE || lm_head_.size(1) != HIDDEN_SIZE) {
            std::cerr << "Error: lm_head_ shape mismatch. Expected (" << VOCAB_SIZE << ", " << HIDDEN_SIZE 
                      << "), but got (" << lm_head_.size(0) << ", " << lm_head_.size(1) << ")" << std::endl;
            exit(1);
        }
    } else {
        // If lm_head.weight doesn't exist, use embed_tokens
        // But embed_tokens is only loaded on first stage, so we need to load it here too
        embed_tokens_ = Tensor::load_from_file("embed_tokens.weight");
        if (embed_tokens_.ndim() != 2) {
            std::cerr << "Error: embed_tokens_ should be 2D, but got " << embed_tokens_.ndim() << "D" << std::endl;
            exit(1);
        }
        if (embed_tokens_.size(0) != VOCAB_SIZE || embed_tokens_.size(1) != HIDDEN_SIZE) {
            std::cerr << "Error: embed_tokens_ shape mismatch. Expected (" << VOCAB_SIZE << ", " << HIDDEN_SIZE 
                      << "), but got (" << embed_tokens_.size(0) << ", " << embed_tokens_.size(1) << ")" << std::endl;
            exit(1);
        }
        lm_head_ = embed_tokens_;
    }
    std::cout << "Output layers loaded successfully. lm_head_ shape: (" << lm_head_.size(0) << ", " << lm_head_.size(1) << ")" << std::endl;
}

// 수정: 데이터가 CPU에 있으므로 MPI를 통해 CPU 메모리에서 직접 통신합니다.
// P2P/GPU-Direct를 사용하지 않아 Segfault를 방지합니다.
void LFM2Model::send_to_next_stage(const Tensor& tensor) {
    if (is_last_stage()) return;
    
    // tensor.data() returns host pointer, so we can use standard MPI_Send
    MPI_Send(const_cast<float*>(tensor.data()), tensor.size(), MPI_FLOAT, 
             pipeline_rank_ + 1, 0, MPI_COMM_WORLD);
}

void LFM2Model::recv_from_prev_stage(Tensor& tensor) {
    if (is_first_stage()) return;
    
    // Receive directly into Tensor CPU memory
    MPI_Recv(tensor.data(), tensor.size(), MPI_FLOAT,
             pipeline_rank_ - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

void LFM2Model::forward(const std::vector<int>& input_ids, Tensor& logits) {
    CHECK_CUDA(cudaSetDevice(gpu_id_));
    
    size_t batch = 1;
    size_t seq_len;
    Tensor hidden_states;
    Tensor cos, sin;
    
    if (is_first_stage()) {
        seq_len = input_ids.size();
        hidden_states = Tensor({batch, seq_len, HIDDEN_SIZE});
        for (size_t i = 0; i < seq_len; i++) {
            int token_id = input_ids[i];
            if (token_id < 0 || static_cast<size_t>(token_id) >= VOCAB_SIZE) {
                std::cerr << "Error: token_id " << token_id << " is out of range [0, " << VOCAB_SIZE << ")" << std::endl;
                exit(1);
            }
            for (size_t j = 0; j < HIDDEN_SIZE; j++) {
                hidden_states.at(0, i, j) = embed_tokens_.at(token_id, j);
            }
        }
        
        cos = Tensor({seq_len, HEAD_DIM});
        sin = Tensor({seq_len, HEAD_DIM});
        rotary_emb_->forward(seq_len, cos, sin);
        
        // Send seq_len to next stage first (if not last stage)
        if (!is_last_stage()) {
            int seq_len_int = static_cast<int>(seq_len);
            MPI_Send(&seq_len_int, 1, MPI_INT, pipeline_rank_ + 1, 0, MPI_COMM_WORLD);
        }
    } else {
        // Receive seq_len from previous stage first
        int seq_len_int;
        MPI_Recv(&seq_len_int, 1, MPI_INT, pipeline_rank_ - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        seq_len = static_cast<size_t>(seq_len_int);
        
        hidden_states = Tensor({batch, seq_len, HIDDEN_SIZE});
        recv_from_prev_stage(hidden_states);
        
        cos = Tensor({seq_len, HEAD_DIM});
        sin = Tensor({seq_len, HEAD_DIM});
        recv_from_prev_stage(cos);
        recv_from_prev_stage(sin);
        
        // Forward seq_len to next stage if not last stage
        if (!is_last_stage()) {
            MPI_Send(&seq_len_int, 1, MPI_INT, pipeline_rank_ + 1, 0, MPI_COMM_WORLD);
        }
    }
    
    Tensor* attention_mask = nullptr;
    
    for (size_t i = 0; i < layers_.size(); i++) {
        Tensor output({batch, seq_len, HIDDEN_SIZE});
        layers_[i]->forward(hidden_states, cos, sin, attention_mask, output);
        hidden_states = output;
    }
    
    if (!is_last_stage()) {
        send_to_next_stage(hidden_states);
        // cos and sin are only needed for attention layers, but we send them anyway for consistency
        send_to_next_stage(cos);
        send_to_next_stage(sin);
        return; 
    }
    
    Tensor normed_output({batch, seq_len, HIDDEN_SIZE});
    norm_->forward(hidden_states, normed_output);
    
    Tensor last_hidden({batch, 1, HIDDEN_SIZE});
    for (size_t i = 0; i < HIDDEN_SIZE; i++) {
        last_hidden.at(0, 0, i) = normed_output.at(0, seq_len - 1, i);
    }
    
    Tensor last_hidden_flat = last_hidden.view({batch, HIDDEN_SIZE});
    logits = Tensor({batch, VOCAB_SIZE});
    tensor_ops::matmul_transposed(last_hidden_flat, lm_head_, logits);
}