#define _POSIX_C_SOURCE 199309L   // for clock_gettime under -std=c11

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "usage: %s [options]\n"
        "  -m <path>   model      (default models/model.bin)\n"
        "  -t <path>   tokenizer  (default models/tok.bin)\n"
        "  -p <text>   prompt     (default \"Once upon a time\")\n"
        "  -n <int>    tokens to generate (default 256, capped by the context length)\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = "models/model.bin";
    const char *tok_path   = "models/tok.bin";
    const char *prompt     = "Once upon a time";
    int n_new              = 256;

    // options come in pairs: -x value
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc || argv[i][0] != '-' || strlen(argv[i]) != 2) { usage(argv[0]); return 1; }
        switch (argv[i][1]) {
            case 'm': model_path = argv[i + 1]; break;
            case 't': tok_path   = argv[i + 1]; break;
            case 'p': prompt     = argv[i + 1]; break;
            case 'n': n_new      = atoi(argv[i + 1]); break;
            default:  usage(argv[0]); return 1;
        }
    }

    Model m;
    Tokenizer tok;
    RunState s;
    if (model_load(&m, model_path) != 0) return 1;
    if (tokenizer_load(&tok, tok_path) != 0) { model_free(&m); return 1; }
    if (runstate_init(&s, &m.config) != 0) { tokenizer_free(&tok); model_free(&m); return 1; }

    // encode the prompt
    int max_ids = (int)strlen(prompt) + 3;
    int *ids = malloc(max_ids * sizeof(int));
    int n_prompt = ids ? tokenizer_encode(&tok, prompt, 1, ids, max_ids) : -1;
    if (n_prompt < 1) {
        fprintf(stderr, "could not encode the prompt\n");
        free(ids); runstate_free(&s); tokenizer_free(&tok); model_free(&m);
        return 1;
    }

    // Generation loop. Position pos processes `token` and predicts the next one.
    // While pos is inside the prompt, the "prediction" is just the next prompt token
    // (prefill); after that it is the argmax of the logits (decode).
    int seq_len = m.config.max_seq_len;
    int token = ids[0], generated = 0, n_forward = 0;
    double t_start = now_seconds();

    for (int pos = 0; pos < seq_len && generated < n_new; pos++) {
        float *logits = forward(&m, &s, token, pos);
        n_forward++;

        int next;
        if (pos < n_prompt - 1) {
            next = ids[pos + 1];
        } else {
            next = sample_argmax(logits, m.config.vocab_size);
            generated++;
            if (next == TOKEN_BOS || next == TOKEN_EOS) break;
        }

        printf("%s", tokenizer_decode(&tok, token, next));
        fflush(stdout);   // show each token as soon as it exists
        token = next;
    }
    printf("\n");
    fflush(stdout);   // finish the story before the stats line on stderr

    double t_end = now_seconds();
    // rough number only; phase 2 measures prefill and decode separately
    fprintf(stderr, "prompt %d tokens, generated %d tokens, %.1f tok/s overall\n",
            n_prompt, generated, n_forward / (t_end - t_start));

    free(ids);
    runstate_free(&s);
    tokenizer_free(&tok);
    model_free(&m);
    return 0;
}
