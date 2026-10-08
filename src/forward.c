#include "forward.h"
#include "activations.h"
#include "math_utils.h"
#include "model.h"
#include <math.h>
#include <stdlib.h>
#include <stdlib.h>

/** @brief Global RoPE cache instance */
RopeCache g_rope_cache;

void rope_cache_init(void) {
    for (int pos = 0; pos < MAX_SEQ_LEN; ++pos) {
        for (int pair_index = 0; pair_index < ROPE_DIM / 2; ++pair_index) {
            // freq = base^(-2 * pair_index / ROPE_DIM)
            float exponent = -2.0f * (float)pair_index / (float)ROPE_DIM;
            float freq = powf(ROPE_BASE, exponent);
            float angle = (float)pos * freq;

            g_rope_cache.cos_cache[pos][pair_index] = cosf(angle);
            g_rope_cache.sin_cache[pos][pair_index] = sinf(angle);
        }
    }
}

void forward_sequence(Model *m, KVCache *cache, 
                      int *tokens, int *positions, int seq_len, 
                      char update_kv_cache, 
                      int *attention_mask, 
                      int top_k, 
                      float *out_topk_logits, 
                      int *out_topk_indices) {

    float *x = malloc(seq_len * D_MODEL * sizeof(float));
    float *x_norm = malloc(seq_len * D_MODEL * sizeof(float));

    // 1) embedding lookup
    for (int t = 0; t < seq_len; ++t) {
        int token_id = tokens[t];
        for (int i = 0; i < D_MODEL; ++i) {
            bf16_t w_bf16 = m->token_embd[token_id][i];
            float w = bf16_to_f32(w_bf16);
            x[t * D_MODEL + i] = w * EMBEDDING_SCALE;
        }
    }

    // 2) forward through layers
    for (int l = 0; l < N_LAYERS; ++l) {
        forward_layer_attn(m, cache, l, positions, seq_len, update_kv_cache, attention_mask, x);
        forward_layer_mlp(m, l, x, seq_len);
    }

    // 3) output norm & top-k logits extraction
    float *logits = malloc(VOCAB_SIZE * sizeof(float));
    
    for (int t = 0; t < seq_len; ++t) {
        float *x_t = x + t * D_MODEL;
        float *x_norm_t = x_norm + t * D_MODEL;
        
        rms_norm(x_norm_t, x_t, m->output_norm, D_MODEL, RMS_EPS);

        // Compute full logits for this token
        matvec_bf16(logits, (const bf16_t *)m->token_embd, x_norm_t, D_MODEL, VOCAB_SIZE);

        // Scale logits
        #pragma omp parallel for num_threads(MATVEC_THREADS)
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            logits[v] *= LOGIT_SCALE;
        }

        // Extract top-k
        for (int k = 0; k < top_k; ++k) {
            float max_val = -INFINITY;
            int max_idx = -1;
            for (int v = 0; v < VOCAB_SIZE; ++v) {
                if (logits[v] > max_val) {
                    max_val = logits[v];
                    max_idx = v;
                }
            }
            if (out_topk_logits != NULL) {
                out_topk_logits[t * top_k + k] = max_val;
            }
            if (out_topk_indices != NULL) {
                out_topk_indices[t * top_k + k] = max_idx;
            }
            if (max_idx != -1) {
                logits[max_idx] = -INFINITY; // Mask out to find the next max
            }
        }
    }

    free(logits);
    free(x_norm);
    free(x);
}

void forward_layer_mlp(Model *m, int layer_idx, float *x, int seq_len) {
    Layer *L = &(m->layers[layer_idx]);

    float *x_norm = malloc(seq_len * D_MODEL * sizeof(float));
    float *gate = malloc(seq_len * D_FF * sizeof(float));
    float *up = malloc(seq_len * D_FF * sizeof(float));
    float *hidden = malloc(seq_len * D_FF * sizeof(float));
    float *mlp_out = malloc(seq_len * D_MODEL * sizeof(float));

    // 1) RMSNorm
    for (int t = 0; t < seq_len; ++t) {
        float *x_t = x + t * D_MODEL;
        float *x_norm_t = x_norm + t * D_MODEL;
        rms_norm(x_norm_t, x_t, L->ffn_norm, D_MODEL, RMS_EPS);
    }

    // 2) gate and up projections
    matmul_bf16(gate, (const bf16_t *)L->w_gate, x_norm, seq_len, D_MODEL, D_FF);
    matmul_bf16(up, (const bf16_t *)L->w_up, x_norm, seq_len, D_MODEL, D_FF);

    // 3) SwiGLU activation
    for (int t = 0; t < seq_len; ++t) {
        float *gate_t = gate + t * D_FF;
        float *up_t = up + t * D_FF;
        float *hidden_t = hidden + t * D_FF;
        swiglu(hidden_t, gate_t, up_t, D_FF);
    }

    // 4) Down projection
    matmul_bf16(mlp_out, (const bf16_t *)L->w_down, hidden, seq_len, D_FF, D_MODEL);

    // 5) Residual
    for (int t = 0; t < seq_len; ++t) {
        float *x_t = x + t * D_MODEL;
        float *mlp_out_t = mlp_out + t * D_MODEL;
        for (int i = 0; i < D_MODEL; ++i) {
            x_t[i] += mlp_out_t[i] * RESIDUAL_SCALE;
        }
    }

    free(x_norm);
    free(gate);
    free(up);
    free(hidden);
    free(mlp_out);
}

void forward_layer_attn(Model *m, KVCache *cache, int layer_idx, 
                        int *positions, int seq_len, 
                        char update_kv_cache, 
                        int *attention_mask, 
                        float *x) {
    Layer *L = &(m->layers[layer_idx]);

    float *q_seq = malloc(seq_len * D_MODEL * sizeof(float));
    float *k_seq = malloc(seq_len * (N_KV_HEADS * HEAD_DIM) * sizeof(float));
    float *v_seq = malloc(seq_len * (N_KV_HEADS * HEAD_DIM) * sizeof(float));
    float *attn_out = malloc(seq_len * D_MODEL * sizeof(float));

    float *x_norm = malloc(seq_len * D_MODEL * sizeof(float));
    for (int t = 0; t < seq_len; ++t) {
        float *x_t = x + t * D_MODEL;
        float *x_norm_t = x_norm + t * D_MODEL;
        rms_norm(x_norm_t, x_t, L->attn_norm, D_MODEL, RMS_EPS);
    }

    matmul_bf16(q_seq, (const bf16_t *)L->w_q, x_norm, seq_len, D_MODEL, D_MODEL);
    matmul_bf16(k_seq, (const bf16_t *)L->w_k, x_norm, seq_len, D_MODEL, N_KV_HEADS * HEAD_DIM);
    matmul_bf16(v_seq, (const bf16_t *)L->w_v, x_norm, seq_len, D_MODEL, N_KV_HEADS * HEAD_DIM);

    free(x_norm);

    for (int t = 0; t < seq_len; ++t) {
        float *q_t = q_seq + t * D_MODEL;
        float *k_t = k_seq + t * (N_KV_HEADS * HEAD_DIM);
        float *v_t = v_seq + t * (N_KV_HEADS * HEAD_DIM);

        apply_rope_qk(q_t, k_t, positions[t]);

        if (update_kv_cache && positions[t] < MAX_SEQ_LEN) {
            int pos = positions[t];
            for (int kv_h = 0; kv_h < N_KV_HEADS; ++kv_h) {
                for (int i = 0; i < HEAD_DIM; ++i) {
                    cache->key_cache[layer_idx][kv_h][pos][i] = k_t[kv_h * HEAD_DIM + i];
                    cache->value_cache[layer_idx][kv_h][pos][i] = v_t[kv_h * HEAD_DIM + i];
                }
            }
        }
        
        for (int i = 0; i < D_MODEL; ++i) {
            attn_out[t * D_MODEL + i] = 0.0f;
        }
    }

    for (int h = 0; h < N_HEADS; ++h) {
        int q_offset = h * HEAD_DIM;
        int n_rep = N_HEADS / N_KV_HEADS;
        int kv_head = h / n_rep;

        for (int t = 0; t < seq_len; ++t) {
            int pos = positions[t];
            float *scores = malloc((pos + seq_len) * sizeof(float));
            int num_scores = 0;
            float *q_t = q_seq + t * D_MODEL + q_offset;
            
            // 1) Attention to cache (past verified tokens)
            for (int past_t = 0; past_t < pos; ++past_t) {
                float *k_past = cache->key_cache[layer_idx][kv_head][past_t];
                float s = 0.0f;
                for (int i = 0; i < HEAD_DIM; ++i) {
                    s += q_t[i] * k_past[i];
                }
                scores[num_scores++] = s * ATTENTION_SCALE;
            }

            // 2) Attention to current sequence
            for (int seq_j = 0; seq_j < seq_len; ++seq_j) {
                char can_attend = 0;
                if (attention_mask != NULL) {
                    can_attend = (attention_mask[t * seq_len + seq_j] == 1);
                } else {
                    can_attend = (seq_j <= t); // standard causal mask
                }

                if (can_attend) {
                    float *k_j = k_seq + seq_j * (N_KV_HEADS * HEAD_DIM) + (kv_head * HEAD_DIM);
                    float s = 0.0f;
                    for (int i = 0; i < HEAD_DIM; ++i) {
                        s += q_t[i] * k_j[i];
                    }
                    scores[num_scores++] = s * ATTENTION_SCALE;
                } else {
                    scores[num_scores++] = -INFINITY;
                }
            }

            softmax_inplace(scores, num_scores);

            float head_out[HEAD_DIM] = {0};
            int score_idx = 0;

            // V from cache
            for (int past_t = 0; past_t < pos; ++past_t) {
                float weight = scores[score_idx++];
                float *v_past = cache->value_cache[layer_idx][kv_head][past_t];
                for (int i = 0; i < HEAD_DIM; ++i) {
                    head_out[i] += weight * v_past[i];
                }
            }

            // V from sequence
            for (int seq_j = 0; seq_j < seq_len; ++seq_j) {
                float weight = scores[score_idx++];
                if (weight > 0.0f) {
                    float *v_j = v_seq + seq_j * (N_KV_HEADS * HEAD_DIM) + (kv_head * HEAD_DIM);
                    for (int i = 0; i < HEAD_DIM; ++i) {
                        head_out[i] += weight * v_j[i];
                    }
                }
            }

            float *attn_out_t = attn_out + t * D_MODEL;
            for (int i = 0; i < HEAD_DIM; ++i) {
                attn_out_t[q_offset + i] = head_out[i];
            }
            
            free(scores);
        }
    }

    // Output projection & Residual
    float *proj_out = malloc(seq_len * D_MODEL * sizeof(float));
    matmul_bf16(proj_out, (const bf16_t *)L->w_o, attn_out, seq_len, D_MODEL, D_MODEL);

    for (int t = 0; t < seq_len; ++t) {
        float *x_t = x + t * D_MODEL;
        float *proj_out_t = proj_out + t * D_MODEL;
        for (int i = 0; i < D_MODEL; ++i) {
            x_t[i] += proj_out_t[i] * RESIDUAL_SCALE;
        }
    }
    
    free(proj_out);

    free(attn_out);
    free(v_seq);
    free(k_seq);
    free(q_seq);
}

void apply_rope_qk(float *q, float *k, int pos) {
    // Limit case
    if (ROPE_DIM > HEAD_DIM) return;

    // Precondition: pos >= 0 && pos < MAX_SEQ_LEN

    // Get precomputed cos/sin for this position
    const float *cos_pos = g_rope_cache.cos_cache[pos];
    const float *sin_pos = g_rope_cache.sin_cache[pos];

    // 1) Apply RoPE to Q heads (16 heads)
    for (int h = 0; h < N_HEADS; ++h) {
        float *qh = q + h * HEAD_DIM;

        // pairs (2i, 2i+1) up to ROPE_DIM
        for (int i = 0; i < ROPE_DIM; i += 2) {
            int pair_index = i / 2;
            float c = cos_pos[pair_index];
            float s = sin_pos[pair_index];

            float x0 = qh[i];
            float x1 = qh[i + 1];

            qh[i] = x0 * c - x1 * s;
            qh[i + 1] = x0 * s + x1 * c;
        }
    }

    // 2) Apply RoPE to K/V heads (4 heads)
    for (int h = 0; h < N_KV_HEADS; ++h) {
        float *kh = k + h * HEAD_DIM;

        for (int i = 0; i < ROPE_DIM; i += 2) {
            int pair_index = i / 2;
            float c = cos_pos[pair_index];
            float s = sin_pos[pair_index];

            float x0 = kh[i];
            float x1 = kh[i + 1];

            kh[i] = x0 * c - x1 * s;
            kh[i + 1] = x0 * s + x1 * c;
        }
    }
}
