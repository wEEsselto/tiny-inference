// Benchmark binary. Three modes, each prints key=value lines on stdout
// (read by bench/run.py) and a short human summary on stderr.
//
//   ./build/bench speed    [-P 64] [-N 128] [-R 5]   prefill and decode tok/s, peak memory
//   ./build/bench accuracy [-w FILE | -r FILE]       perplexity on bench/eval.txt, top-1 agreement
//   ./build/bench energy   [-s 10]                  decode nonstop for s seconds (power is
//                                                   measured outside, by run.py + powermetrics)
// Common options: -m model.bin  -t tok.bin  -e eval.txt

#define _XOPEN_SOURCE 700   // clock_gettime + getrusage under -std=c11
#ifdef __APPLE__
#define _DARWIN_C_SOURCE    // macOS hides ru_maxrss under plain _XOPEN_SOURCE
#endif

#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include "../src/model.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"

#define MAX_STORIES 32

typedef struct {
    Model m;
    Tokenizer tok;
    RunState s;
} Engine;

// ------------------------------------------------------------------ helpers

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// sorts v in place
static double median(double *v, int n) {
    qsort(v, n, sizeof(double), compare_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double peak_memory_mb(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return ru.ru_maxrss / (1024.0 * 1024.0);   // macOS reports bytes
#else
    return ru.ru_maxrss / 1024.0;              // Linux reports kilobytes
#endif
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (!buf || fread(buf, 1, n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    buf[n] = '\0';
    fclose(f);
    return buf;
}

// Split text in place at lines "===". Returns the number of stories.
static int split_stories(char *text, char **stories, int max) {
    int n = 0;
    char *p = text;
    while (p && *p && n < max) {
        char *sep = strstr(p, "\n===\n");
        if (sep) *sep = '\0';
        size_t len = strlen(p);
        while (len > 0 && (p[len - 1] == '\n' || p[len - 1] == ' ')) p[--len] = '\0';
        if (len > 0) stories[n++] = p;
        p = sep ? sep + 5 : NULL;
    }
    return n;
}

// BOS + tokens of text, cut to the context length. Caller frees.
static int *encode(Engine *e, const char *text, int *n_out) {
    int max = (int)strlen(text) + 3;
    int *ids = malloc(max * sizeof(int));
    int n = ids ? tokenizer_encode(&e->tok, text, 1, ids, max) : -1;
    if (n < 2) { free(ids); return NULL; }
    if (n > e->m.config.max_seq_len) n = e->m.config.max_seq_len;
    *n_out = n;
    return ids;
}

// Note on the KV cache: no reset is needed between runs. Position pos only reads
// cache rows 0..pos, and a run always writes them in order before reading them.

// ------------------------------------------------------------------ modes

static int mode_speed(Engine *e, const char *first_story, int P, int N, int R) {
    const Config *c = &e->m.config;
    int n;
    int *ids = encode(e, first_story, &n);
    if (!ids) return 1;
    if (P > n) P = n;
    if (P + N > c->max_seq_len) N = c->max_seq_len - P;

    double *prefill = malloc(R * sizeof(double));
    double *decode  = malloc(R * sizeof(double));

    for (int run = -1; run < R; run++) {          // run -1 is a warm-up, not counted
        double t0 = now_seconds();
        float *logits = NULL;
        for (int pos = 0; pos < P; pos++) logits = forward(&e->m, &e->s, ids[pos], pos);
        double t1 = now_seconds();

        int token = sample_argmax(logits, c->vocab_size);
        for (int i = 0; i < N; i++) {
            logits = forward(&e->m, &e->s, token, P + i);
            token = sample_argmax(logits, c->vocab_size);
        }
        double t2 = now_seconds();

        if (run >= 0) {
            prefill[run] = P / (t1 - t0);
            decode[run]  = N / (t2 - t1);
        }
    }

    // min/max before median(), which sorts
    double dmin = decode[0], dmax = decode[0];
    for (int i = 1; i < R; i++) { if (decode[i] < dmin) dmin = decode[i]; if (decode[i] > dmax) dmax = decode[i]; }
    double pmed = median(prefill, R), dmed = median(decode, R);
    double mem = peak_memory_mb();

    printf("prompt_tokens=%d\ngen_tokens=%d\nruns=%d\n", P, N, R);
    printf("prefill_tok_s=%.2f\ndecode_tok_s=%.2f\ndecode_min=%.2f\ndecode_max=%.2f\n", pmed, dmed, dmin, dmax);
    printf("peak_mb=%.1f\n", mem);
    fprintf(stderr, "speed: prefill %.1f tok/s, decode %.1f tok/s (min %.1f, max %.1f, spread %.1f%%), "
                    "peak %.1f MB  [P=%d N=%d R=%d]\n",
            pmed, dmed, dmin, dmax, 100.0 * (dmax - dmin) / dmed, mem, P, N, R);

    free(ids); free(prefill); free(decode);
    return 0;
}

static int mode_accuracy(Engine *e, char **stories, int n_stories, const char *write_path, const char *ref_path) {
    const Config *c = &e->m.config;
    int cap = n_stories * c->max_seq_len;
    int *top1 = malloc(cap * sizeof(int));
    double nll = 0.0;
    int count = 0;

    for (int k = 0; k < n_stories; k++) {
        int n;
        int *ids = encode(e, stories[k], &n);
        if (!ids) continue;
        for (int pos = 0; pos + 1 < n; pos++) {
            float *logits = forward(&e->m, &e->s, ids[pos], pos);
            // -log softmax(logits)[next] = logsumexp(logits) - logits[next], in double
            float max = logits[0];
            for (int i = 1; i < c->vocab_size; i++) if (logits[i] > max) max = logits[i];
            double sum = 0.0;
            for (int i = 0; i < c->vocab_size; i++) sum += exp((double)logits[i] - max);
            nll += (max + log(sum)) - logits[ids[pos + 1]];
            top1[count++] = sample_argmax(logits, c->vocab_size);
        }
        free(ids);
    }
    double ppl = exp(nll / count);
    printf("eval_tokens=%d\nppl=%.4f\n", count, ppl);
    fprintf(stderr, "accuracy: perplexity %.4f over %d tokens", ppl, count);

    if (write_path) {
        FILE *f = fopen(write_path, "wb");
        if (f) { fwrite(top1, sizeof(int), count, f); fclose(f); }
        fprintf(stderr, ", wrote top-1 reference to %s", write_path);
    }
    if (ref_path) {
        FILE *f = fopen(ref_path, "rb");
        int *ref = malloc(cap * sizeof(int));
        int n_ref = f ? (int)fread(ref, sizeof(int), cap, f) : 0;
        if (f) fclose(f);
        if (n_ref != count) {
            fprintf(stderr, "\n%s has %d entries, expected %d (eval text changed? delete it and rerun the baseline)\n",
                    ref_path, n_ref, count);
        } else {
            int same = 0;
            for (int i = 0; i < count; i++) same += top1[i] == ref[i];
            printf("top1_agree=%.4f\n", (double)same / count);
            fprintf(stderr, ", top-1 agreement with fp32 %.2f%%", 100.0 * same / count);
        }
        free(ref);
    }
    fprintf(stderr, "\n");
    free(top1);
    return 0;
}

// Set by SIGINT/SIGTERM, so run.py can end an energy run early and still get the numbers.
static volatile sig_atomic_t stop_requested = 0;
static void request_stop(int sig) { (void)sig; stop_requested = 1; }

static int mode_energy(Engine *e, double seconds) {
    const Config *c = &e->m.config;
    int token = TOKEN_BOS, pos = 0;
    long tokens = 0;
    signal(SIGINT, request_stop);
    signal(SIGTERM, request_stop);
    double t0 = now_seconds(), t = t0;
    while (t - t0 < seconds && !stop_requested) {
        float *logits = forward(&e->m, &e->s, token, pos);
        token = sample_argmax(logits, c->vocab_size);
        tokens++;
        pos++;
        if (pos == c->max_seq_len || token == TOKEN_BOS || token == TOKEN_EOS) {
            pos = 0;                // start a new story, the cache is simply overwritten
            token = TOKEN_BOS;
        }
        t = now_seconds();
    }
    printf("energy_tokens=%ld\nenergy_seconds=%.3f\n", tokens, t - t0);
    fprintf(stderr, "energy: %ld tokens in %.2f s (%.1f tok/s)\n", tokens, t - t0, tokens / (t - t0));
    return 0;
}

// ------------------------------------------------------------------ main

static void usage(void) {
    fprintf(stderr,
        "usage: bench speed    [-P prompt_tokens=64] [-N gen_tokens=128] [-R runs=5]\n"
        "       bench accuracy [-w write_top1.bin | -r ref_top1.bin]\n"
        "       bench energy   [-s seconds=10]   (SIGINT/SIGTERM end it early)\n"
        "common: -m models/model.bin  -t models/tok.bin  -e bench/eval.txt\n");
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    const char *mode = argv[1];
    const char *model_path = "models/model.bin", *tok_path = "models/tok.bin", *eval_path = "bench/eval.txt";
    const char *write_path = NULL, *ref_path = NULL;
    int P = 64, N = 128, R = 5;
    double seconds = 10.0;

    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc || argv[i][0] != '-' || strlen(argv[i]) != 2) { usage(); return 1; }
        const char *v = argv[i + 1];
        switch (argv[i][1]) {
            case 'm': model_path = v; break;
            case 't': tok_path = v; break;
            case 'e': eval_path = v; break;
            case 'w': write_path = v; break;
            case 'r': ref_path = v; break;
            case 'P': P = atoi(v); break;
            case 'N': N = atoi(v); break;
            case 'R': R = atoi(v); break;
            case 's': seconds = atof(v); break;
            default: usage(); return 1;
        }
    }
    if (R < 1 || P < 1 || N < 1) { usage(); return 1; }

    Engine e;
    if (model_load(&e.m, model_path) != 0) return 1;
    if (tokenizer_load(&e.tok, tok_path) != 0) return 1;
    if (runstate_init(&e.s, &e.m.config) != 0) return 1;

    char *text = read_file(eval_path);
    char *stories[MAX_STORIES];
    int n_stories = text ? split_stories(text, stories, MAX_STORIES) : 0;
    if (n_stories == 0) { fprintf(stderr, "no text in %s\n", eval_path); return 1; }

    int rc;
    if      (strcmp(mode, "speed") == 0)    rc = mode_speed(&e, stories[0], P, N, R);
    else if (strcmp(mode, "accuracy") == 0) rc = mode_accuracy(&e, stories, n_stories, write_path, ref_path);
    else if (strcmp(mode, "energy") == 0)   rc = mode_energy(&e, seconds);
    else { usage(); rc = 1; }

    free(text);
    runstate_free(&e.s);
    tokenizer_free(&e.tok);
    model_free(&e.m);
    return rc;
}
