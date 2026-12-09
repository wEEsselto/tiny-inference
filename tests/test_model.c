// The whole engine against the PyTorch reference (ref/model, from tools/export_ref.py):
//   1. tokenizer: encode the prompt
//   2. layer 0 piece by piece at every prompt position (embedding, q, k, v, attention, FFN)
//   3. forward(): logits at the last prompt position
//   4. greedy generation: 50 token ids and the decoded text

#include <string.h>
#include "../src/model.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"
#include "test_util.h"

#define PROMPT  "Once upon a time"
#define N_GEN   50
#define REF     "ref/model/"

int main(void) {
    int ok = 1;
    printf("test_model\n");

    Model m;
    Tokenizer tok;
    RunState s;
    if (model_load(&m, "models/model.bin") != 0 || tokenizer_load(&tok, "models/tok.bin") != 0) return 2;
    const Config *c = &m.config;
    int dim = c->dim;

    // ---- 1. tokenizer
    int ids[64];
    int n_prompt = tokenizer_encode(&tok, PROMPT, 1, ids, 64);
    int *want_ids = load_ints(REF "prompt_ids.bin", 5);
    if (n_prompt != 5) { printf("  encode: got %d tokens, want 5  FAIL\n", n_prompt); ok = 0; }
    else ok &= check_ints("encode(prompt)", ids, want_ids, 5);
    free(want_ids);

    // ---- 2. layer 0, position by position. Each position reads the cache of the earlier ones.
    float *emb   = load_floats(REF "emb.bin",         5 * dim);
    float *q0    = load_floats(REF "q0.bin",          5 * dim);
    float *k0    = load_floats(REF "k0.bin",          5 * dim);
    float *v0    = load_floats(REF "v0.bin",          5 * dim);
    float *attn0 = load_floats(REF "after_attn0.bin", 5 * dim);
    float *out0  = load_floats(REF "layer0_out.bin",  5 * dim);

    if (runstate_init(&s, c) != 0) return 2;
    int ok0 = 1;
    float err_emb = 0, err_q = 0, err_k = 0, err_v = 0, err_attn = 0, err_out = 0;
    // collect the worst error per tensor over all 5 positions, print once
    #define WORST(var, got, want) do { for (int i = 0; i < dim; i++) { \
        float e = fabsf((got)[i] - (want)[i]); \
        if (isnan(e)) var = INFINITY; else if (e > var) var = e; } } while (0)
    for (int pos = 0; pos < 5; pos++) {
        size_t row = (size_t)pos * dim;
        float *k = s.key_cache   + (size_t)pos * dim;   // layer 0 slot of this position
        float *v = s.value_cache + (size_t)pos * dim;
        embed(&m, &s, ids[pos]);                 WORST(err_emb, s.x, emb + row);
        attention_block(&m, &s, 0, pos);         WORST(err_q, s.q, q0 + row);
                                                 WORST(err_k, k, k0 + row);
                                                 WORST(err_v, v, v0 + row);
                                                 WORST(err_attn, s.x, attn0 + row);
        ffn_block(&m, &s, 0);                    WORST(err_out, s.x, out0 + row);
    }
    #define REPORT(name, err, tol) do { int p = (err) <= (tol); ok0 &= p; \
        printf("  %-24s max_err %.2e (tol %.0e)  %s\n", name, err, tol, p ? "PASS" : "FAIL"); } while (0)
    REPORT("layer0 embedding",  err_emb,  0.0f);
    REPORT("layer0 q (roped)",  err_q,    1e-4f);
    REPORT("layer0 k (roped)",  err_k,    1e-4f);
    REPORT("layer0 v",          err_v,    1e-4f);
    REPORT("layer0 after attn", err_attn, 1e-4f);
    REPORT("layer0 output",     err_out,  1e-4f);
    ok &= ok0;
    runstate_free(&s);
    free(emb); free(q0); free(k0); free(v0); free(attn0); free(out0);

    // ---- 3. full forward over the prompt, logits at the last position
    float *want_logits = load_floats(REF "logits.bin", c->vocab_size);
    if (runstate_init(&s, c) != 0) return 2;
    float *logits = NULL;
    for (int pos = 0; pos < n_prompt; pos++) logits = forward(&m, &s, ids[pos], pos);
    ok &= check_close("logits (last position)", logits, want_logits, c->vocab_size, 1e-4f);
    free(want_logits);

    // ---- 4. greedy generation, continuing from the same state
    int gen[N_GEN];
    int token = sample_argmax(logits, c->vocab_size);
    for (int i = 0; i < N_GEN; i++) {
        gen[i] = token;
        if (i + 1 < N_GEN) token = sample_argmax(forward(&m, &s, token, n_prompt + i), c->vocab_size);
    }
    int *want_gen = load_ints(REF "greedy_ids.bin", N_GEN);
    ok &= check_ints("greedy ids", gen, want_gen, N_GEN);
    free(want_gen);

    // decoded text = prompt + generation, as SentencePiece decodes it
    char text[4096] = "";
    int all[64 + N_GEN], n_all = 0;
    for (int i = 0; i < n_prompt; i++) all[n_all++] = ids[i];
    for (int i = 0; i < N_GEN; i++)    all[n_all++] = gen[i];
    for (int i = 1; i < n_all; i++)
        strncat(text, tokenizer_decode(&tok, all[i - 1], all[i]), sizeof(text) - strlen(text) - 1);

    FILE *f = fopen(REF "greedy_text.txt", "r");
    char want_text[4096] = "";
    if (f) { size_t n = fread(want_text, 1, sizeof(want_text) - 1, f); want_text[n] = '\0'; fclose(f); }
    int text_ok = strcmp(text, want_text) == 0;
    printf("  %-24s %s\n", "decoded text", text_ok ? "PASS" : "FAIL");
    if (!text_ok) printf("    got:  %s\n    want: %s\n", text, want_text);
    ok &= text_ok;

    runstate_free(&s);
    tokenizer_free(&tok);
    model_free(&m);
    printf(ok ? "test_model: all passed\n" : "test_model: FAILED\n");
    return ok ? 0 : 1;
}
