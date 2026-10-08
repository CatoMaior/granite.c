/**
 * @file forward.h
 * @brief Forward pass declaration for the Granite model
 *
 * This file contains the function declaration for performing a forward pass
 * through the Granite transformer model.
 */

#pragma once
#include "model.h"

#include <stddef.h>

/**
 * @brief Perform a forward pass for a sequence of tokens
 *
 * @param m Pointer to the Model structure containing all weights
 * @param cache Pointer to the KVCache
 * @param tokens Array of input token IDs [seq_len]
 * @param positions Array of token positions [seq_len]
 * @param seq_len Number of tokens to process
 * @param update_kv_cache If 1, append to the global KV cache. If 0, use read-only caching for drafting.
 * @param attention_mask Optional 2D causal/tree mask [seq_len * seq_len]. If NULL, standard causal mask is used.
 * @param top_k Number of top tokens to extract
 * @param out_topk_logits Output array for top-k logits [seq_len * top_k]
 * @param out_topk_indices Output array for top-k indices [seq_len * top_k]
 */
void forward_sequence(Model *m, KVCache *cache, 
                      int *tokens, int *positions, int seq_len, 
                      char update_kv_cache, 
                      int *attention_mask, 
                      int top_k, 
                      float *out_topk_logits, 
                      int *out_topk_indices);

/**
 * @brief Forward pass through a single layer's MLP (feed-forward) block for a sequence
 *
 * @param m Pointer to the Model structure
 * @param layer_idx Index of the layer
 * @param x Input/output sequence vector of size [seq_len * D_MODEL] (modified in-place)
 * @param seq_len Number of tokens in the sequence
 */
void forward_layer_mlp(Model *m, int layer_idx, float *x, int seq_len);

/**
 * @brief Forward pass through a single layer's attention block for a sequence
 *
 * @param m Pointer to the Model structure
 * @param cache Pointer to the KVCache
 * @param layer_idx Index of the layer
 * @param positions Array of token positions [seq_len]
 * @param seq_len Number of tokens in the sequence
 * @param update_kv_cache If 1, append computed K/V to global cache
 * @param attention_mask Optional 2D causal/tree mask [seq_len * seq_len]
 * @param x Input/output sequence vector of size [seq_len * D_MODEL] (modified in-place)
 */
void forward_layer_attn(Model *m, KVCache *cache, int layer_idx, 
                        int *positions, int seq_len, 
                        char update_kv_cache, 
                        int *attention_mask, 
                        float *x);

/**
 * @brief Apply rotary positional embeddings (RoPE) to query and key vectors for a given token position.
 *
 * Applies the RoPE rotation in-place to the provided per-head query and key vectors for the specified
 * token position. The feature dimension is treated as interleaved (even/odd) pairs and must be even.
 *
 * Steps:
 * 1. Apply RoPE to Q heads (16 heads)
 *    - For each pair (2i, 2i+1) up to ROPE_DIM, compute rotation coefficients (cos, sin)
 *    - Perform complex rotation: q_even' = q_even * cos - q_odd * sin, q_odd' = q_even * sin + q_odd * cos
 * 2. Apply RoPE to K/V heads (4 heads)
 *    - Same rotation process as for Q heads
 *
 * @param q Pointer to the query vector for a single token (modified in-place).
 * @param k Pointer to the key vector for a single token (modified in-place).
 * @param pos Token position (non-negative).
 */
void apply_rope_qk(float *q, float *k, int pos);

/**
 * @brief Initialize the global RoPE cache with precomputed cos/sin values
 *
 * This function must be called once at program startup before any forward passes.
 * It precomputes all cosine and sine values for rotary positional embeddings
 * to avoid expensive trigonometric operations during inference.
 */
void rope_cache_init(void);