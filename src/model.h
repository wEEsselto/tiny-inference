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
    float *tok_embeddings;      // (vocab_size, dim)   also the classifier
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

// Activations and KV cache. Allocated once; forward() never allocates.
typedef struct {
    float *x;           // (dim)        residual stream: the token's running representation
    float *xb;          // (dim)        normed x / attention output, before wo
    float *xb2;         // (dim)        output of wo or w2, added back to x
    float *hb;          // (hidden)     FFN: w1 branch, then silu(w1 x) * w3 x
    float *hb2;         // (hidden)     FFN: w3 branch
    float *q;           // (dim)        query of the current token
    float *att;         // (n_heads, max_seq_len)  attention scores, one row per head
    float *logits;      // (vocab_size)
    float *key_cache;   // (n_layers, max_seq_len, kv_dim)
    float *value_cache; // (n_layers, max_seq_len, kv_dim)
} RunState;

int  model_load(Model *m, const char *path);   // returns 0 on success
void model_free(Model *m);

int  runstate_init(RunState *s, const Config *c);   // returns 0 on success
void runstate_free(RunState *s);

// Full forward pass for one token at position pos (0-based).
// Writes k, v of this token into the cache and returns the logits (s->logits).
// Positions must be fed in order 0, 1, 2, ... since attention reads the cache.
float *forward(const Model *m, RunState *s, int token, int pos);

// The pieces forward() is made of. Public so tests can check intermediates.
void embed(const Model *m, RunState *s, int token);                  // x = embedding row
void attention_block(const Model *m, RunState *s, int layer, int pos);  // x += attn(norm(x))
void ffn_block(const Model *m, RunState *s, int layer);              // x += ffn(norm(x))
float *classify(const Model *m, RunState *s);                        // logits = E @ norm(x)

#endif
