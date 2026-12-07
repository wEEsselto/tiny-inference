#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>   // size_t

typedef struct {
    int dim;          // 288
    int hidden_dim;   // 768
    int n_layers;     // 6
    int n_heads;      // 6
    int n_kv_heads;   // 6
    int vocab_size;   // 32000
    int max_seq_len;  // 256
} Config;

typedef struct {                // shapes as in export_model.py
    float *tok_embeddings;      // (vocab_size, dim)
    float *attention_norm;      // (n_layers, dim)
    float *wq;                  // (n_layers, dim, dim)
    float *wk;                  // (n_layers, kv_dim, dim)
    float *wv;                  // (n_layers, kv_dim, dim)
    float *wo;                  // (n_layers, dim, dim)
    float *ffn_norm;            // (n_layers, dim)
    float *w1;                  // (n_layers, hidden_dim, dim)
    float *w2;                  // (n_layers, dim, hidden_dim)
    float *w3;                  // (n_layers, hidden_dim, dim)
    float *norm;                // (dim)
} Weights;

typedef struct {
    Config config;
    Weights weights;
    float *data;        // the one buffer holding all weights
    size_t n_floats;    // its length
} Model;

int  model_load(Model *m, const char *path);   // returns 0 on success
void model_free(Model *m);

#endif