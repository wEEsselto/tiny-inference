#include <stdio.h>
#include "model.h"

int main(int argc, char **argv) {
    // 1. check arguments
    if (argc != 2) {
        fprintf(stderr, "usage: %s <model.bin>\n", argv[0]);
        return 1;
    }

    // 2. load
    Model m;
    if (model_load(&m, argv[1]) != 0) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }

    // 3. print the config
    printf("dim: %d\n", m.config.dim);
    printf("hidden_dim: %d\n", m.config.hidden_dim);
    printf("n_layers: %d\n", m.config.n_layers);
    printf("n_heads: %d\n", m.config.n_heads);
    printf("n_kv_heads: %d\n", m.config.n_kv_heads);
    printf("vocab_size: %d\n", m.config.vocab_size);
    printf("max_seq_len: %d\n", m.config.max_seq_len);

    //spot checks
    Weights *w = &m.weights;
    int d = m.config.dim, h = m.config.hidden_dim;
    size_t b = ((size_t)5*d + (d-1)) * h;   // w2, layer 5, last row
    printf("floats: %zu\n", m.n_floats);
    printf("emb   %.6f %.6f %.6f\n", w->tok_embeddings[0], w->tok_embeddings[1], w->tok_embeddings[2]);
    printf("wq    %.6f %.6f %.6f\n", w->wq[(3*d+5)*d], w->wq[(3*d+5)*d+1], w->wq[(3*d+5)*d+2]);
    printf("w2    %.6f %.6f %.6f\n", w->w2[b+h-3], w->w2[b+h-2], w->w2[b+h-1]);
    printf("norm  %.6f %.6f %.6f\n", w->norm[d-3], w->norm[d-2], w->norm[d-1]);

    // 4. clean up
    model_free(&m);
    return 0;
}