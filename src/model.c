#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
#include "ops.h"

#define HEADER_SIZE 64

// Close the file, print a message, return -1. Keeps every error path short.
static int fail(FILE *f, const char *msg) {
    fprintf(stderr, "model_load: %s\n", msg);
    if (f) fclose(f);
    return -1;
}

// Number of floats in the weight section; must match export_model.py.
static size_t count_floats(const Config *c) {
    size_t dim    = c->dim;
    size_t hidden = c->hidden_dim;
    size_t L      = c->n_layers;
    size_t kv_dim = (size_t)c->n_kv_heads * c->dim / c->n_heads;

    return (size_t)c->vocab_size * dim   // tok_embeddings
         + L * dim                       // attention_norm
         + L * dim * dim                 // wq
         + 2 * L * kv_dim * dim          // wk, wv
         + L * dim * dim                 // wo
         + L * dim                       // ffn_norm
         + 3 * L * hidden * dim          // w1, w2, w3
         + dim;                          // norm
}

int model_load(Model *m, const char *path) {
    memset(m, 0, sizeof(*m));   // start from a clean, all-zero Model

    // --- header ---
    FILE *f = fopen(path, "rb");
    if (!f) return fail(NULL, "cannot open file");

    char magic[4];
    if (fread(magic, 1, 4, f) != 4)        return fail(f, "file too short");
    if (memcmp(magic, "TINY", 4) != 0)      return fail(f, "bad magic (not a tiny-inference model)");

    int version;
    if (fread(&version, sizeof(int), 1, f) != 1) return fail(f, "file too short");
    if (version != 1)                            return fail(f, "unsupported version");

    // Config is 7 ints in the same order as the file header
    if (fread(&m->config, sizeof(int), 7, f) != 7) return fail(f, "file too short");

    // --- weights: one buffer ---
    if (fseek(f, HEADER_SIZE, SEEK_SET) != 0) return fail(f, "seek failed");

    m->n_floats = count_floats(&m->config);
    m->data = malloc(m->n_floats * sizeof(float));
    if (!m->data) return fail(f, "out of memory");

    if (fread(m->data, sizeof(float), m->n_floats, f) != m->n_floats) {
        free(m->data);
        m->data = NULL;
        return fail(f, "file shorter than the config says");
    }
    fclose(f);

    // --- point each weight into the buffer, in file order ---
    Config  *c = &m->config;
    Weights *w = &m->weights;
    size_t dim    = c->dim;
    size_t hidden = c->hidden_dim;
    size_t L      = c->n_layers;
    size_t kv_dim = (size_t)c->n_kv_heads * c->dim / c->n_heads;

    float *p = m->data;
    w->tok_embeddings = p;  p += (size_t)c->vocab_size * dim;
    w->attention_norm = p;  p += L * dim;
    w->wq             = p;  p += L * dim * dim;
    w->wk             = p;  p += L * kv_dim * dim;
    w->wv             = p;  p += L * kv_dim * dim;
    w->wo             = p;  p += L * dim * dim;
    w->ffn_norm       = p;  p += L * dim;
    w->w1             = p;  p += L * hidden * dim;
    w->w2             = p;  p += L * dim * hidden;
    w->w3             = p;  p += L * hidden * dim;
    w->norm           = p;  p += dim;

    assert(p == m->data + m->n_floats);   // used exactly every float
    return 0;
}

void model_free(Model *m) {
    free(m->data);
    m->data = NULL;
}

// ------------------------------------------------------------------ run state

int runstate_init(RunState *s, const Config *c) {
    size_t kv_dim = (size_t)c->n_kv_heads * c->dim / c->n_heads;
    size_t cache  = (size_t)c->n_layers * c->max_seq_len * kv_dim;

    // calloc = malloc + zero fill. Zeroed caches make bugs reproducible.
    s->x           = calloc(c->dim, sizeof(float));
    s->xb          = calloc(c->dim, sizeof(float));
    s->xb2         = calloc(c->dim, sizeof(float));
    s->hb          = calloc(c->hidden_dim, sizeof(float));
    s->hb2         = calloc(c->hidden_dim, sizeof(float));
    s->q           = calloc(c->dim, sizeof(float));
    s->att         = calloc((size_t)c->n_heads * c->max_seq_len, sizeof(float));
    s->logits      = calloc(c->vocab_size, sizeof(float));
    s->key_cache   = calloc(cache, sizeof(float));
    s->value_cache = calloc(cache, sizeof(float));

    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->att ||
        !s->logits || !s->key_cache || !s->value_cache) {
        fprintf(stderr, "runstate_init: out of memory\n");
        runstate_free(s);
        return -1;
    }
    return 0;
}

void runstate_free(RunState *s) {
    free(s->x);   free(s->xb);  free(s->xb2); free(s->hb); free(s->hb2);
    free(s->q);   free(s->att); free(s->logits);
    free(s->key_cache); free(s->value_cache);
    memset(s, 0, sizeof(*s));
}

// ------------------------------------------------------------------ forward pass

void embed(const Model *m, RunState *s, int token) {
    int dim = m->config.dim;
    memcpy(s->x, m->weights.tok_embeddings + (size_t)token * dim, dim * sizeof(float));
}

void attention_block(const Model *m, RunState *s, int l, int pos) {
    const Config  *c = &m->config;
    const Weights *w = &m->weights;
    int dim       = c->dim;
    int head_size = dim / c->n_heads;
    int kv_dim    = c->n_kv_heads * head_size;
    int kv_mul    = c->n_heads / c->n_kv_heads;   // query heads per kv head (1 here: no GQA)
    int seq       = c->max_seq_len;

    // 1. normalize
    rmsnorm(s->xb, s->x, w->attention_norm + (size_t)l * dim, dim);

    // 2. q, k, v. k and v go straight into the cache slot of (layer l, position pos).
    size_t layer_off = (size_t)l * seq * kv_dim;
    float *k = s->key_cache   + layer_off + (size_t)pos * kv_dim;
    float *v = s->value_cache + layer_off + (size_t)pos * kv_dim;
    matmul(s->q, w->wq + (size_t)l * dim * dim,    s->xb, dim,    dim);
    matmul(k,    w->wk + (size_t)l * kv_dim * dim, s->xb, kv_dim, dim);
    matmul(v,    w->wv + (size_t)l * kv_dim * dim, s->xb, kv_dim, dim);

    // 3. rotary position embedding on q and k (not v)
    rope(s->q, c->n_heads,    head_size, pos);
    rope(k,    c->n_kv_heads, head_size, pos);

    // 4. attention, head by head, over positions 0..pos (causal: nothing after pos exists yet)
    float scale = 1.0f / sqrtf((float)head_size);
    for (int h = 0; h < c->n_heads; h++) {
        const float *qh  = s->q + h * head_size;
        float       *att = s->att + (size_t)h * seq;
        int          kvh = h / kv_mul;                   // which kv head this query head reads

        // 4a. score of every past position t: q . k_t / sqrt(head_size)
        for (int t = 0; t <= pos; t++) {
            const float *kt = s->key_cache + layer_off + (size_t)t * kv_dim + kvh * head_size;
            float dot = 0.0f;
            for (int i = 0; i < head_size; i++) dot += qh[i] * kt[i];
            att[t] = dot * scale;
        }

        // 4b. scores -> weights
        softmax(att, pos + 1);

        // 4c. weighted sum of the values, written into this head's slice of xb
        float *out = s->xb + h * head_size;
        memset(out, 0, head_size * sizeof(float));
        for (int t = 0; t <= pos; t++) {
            const float *vt = s->value_cache + layer_off + (size_t)t * kv_dim + kvh * head_size;
            for (int i = 0; i < head_size; i++) out[i] += att[t] * vt[i];
        }
    }

    // 5. output projection and residual connection
    matmul(s->xb2, w->wo + (size_t)l * dim * dim, s->xb, dim, dim);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
}

void ffn_block(const Model *m, RunState *s, int l) {
    const Config  *c = &m->config;
    const Weights *w = &m->weights;
    int dim = c->dim, hidden = c->hidden_dim;

    // x += w2 @ (silu(w1 @ norm(x)) * (w3 @ norm(x)))
    rmsnorm(s->xb, s->x, w->ffn_norm + (size_t)l * dim, dim);
    matmul(s->hb,  w->w1 + (size_t)l * hidden * dim, s->xb, hidden, dim);
    matmul(s->hb2, w->w3 + (size_t)l * hidden * dim, s->xb, hidden, dim);
    swiglu(s->hb, s->hb2, hidden);
    matmul(s->xb2, w->w2 + (size_t)l * dim * hidden, s->hb, dim, hidden);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];
}

float *classify(const Model *m, RunState *s) {
    const Config *c = &m->config;
    rmsnorm(s->x, s->x, m->weights.norm, c->dim);   // in place is fine: x is read before written
    // weight tying: the classifier is the embedding matrix (vocab_size, dim)
    matmul(s->logits, m->weights.tok_embeddings, s->x, c->vocab_size, c->dim);
    return s->logits;
}

float *forward(const Model *m, RunState *s, int token, int pos) {
    embed(m, s, token);
    for (int l = 0; l < m->config.n_layers; l++) {
        attention_block(m, s, l, pos);
        ffn_block(m, s, l);
    }
    return classify(m, s);
}
