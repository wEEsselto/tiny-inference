#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"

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