#pragma once

#include "tensor.h"
#include "layer.h"
#include "config.h"
#include "model_loader.h"
#include <vector>
#include <memory>
#include <string>

// Global model loader (defined in model.cu)
extern std::unique_ptr<ModelLoader> g_model_loader;

class LFM2Model {
public:
    LFM2Model(const std::string& model_file, int pipeline_rank = 0, int pipeline_size = 1);
    
    // Forward pass
    void forward(const std::vector<int>& input_ids, Tensor& logits);
    
    // Pipeline Parallelism helpers
    int get_pipeline_rank() const { return pipeline_rank_; }
    int get_pipeline_size() const { return pipeline_size_; }
    bool is_first_stage() const { return pipeline_rank_ == 0; }
    bool is_last_stage() const { return pipeline_rank_ == pipeline_size_ - 1; }
    
private:
    std::unique_ptr<ModelLoader> loader_;
    
    // Pipeline Parallelism
    int pipeline_rank_;
    int pipeline_size_;
    int gpu_id_;
    size_t start_layer_idx_;
    size_t end_layer_idx_;
    
    // Embeddings (only on first stage)
    Tensor embed_tokens_;
    
    // Decoder layers (split across stages)
    std::vector<std::unique_ptr<DecoderLayer>> layers_;
    
    // Final norm (only on last stage)
    std::unique_ptr<RMSNorm> norm_;
    
    // LM head (only on last stage)
    Tensor lm_head_;
    
    // RoPE (computed on first stage, passed to others)
    std::unique_ptr<RotaryEmbedding> rotary_emb_;
    
    // GPU memory buffers for inter-stage communication
    float* recv_buffer_gpu_;
    float* send_buffer_gpu_;
    
    // Helper functions
    void load_embeddings();
    void load_layers();
    void load_output_layers();
    void setup_pipeline();
    
    // GPU communication
    void send_to_next_stage(const Tensor& tensor);
    void recv_from_prev_stage(Tensor& tensor);
};
