#ifndef TEST_UTIL_H
#define TEST_UTIL_H

// Small helpers shared by the tests. Header-only (static inline functions) to keep the
// Makefile simple. Reference files are raw little-endian arrays from tools/export_ref.py.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

// Load n items of `size` bytes from a raw file. Exits on any error (fine for tests).
static inline void *load_raw(const char *path, size_t n, size_t size) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s (run `make data` first?)\n", path); exit(2); }
    void *buf = malloc(n * size);
    if (!buf || fread(buf, size, n, f) != n) { fprintf(stderr, "cannot read %s\n", path); exit(2); }
    fclose(f);
    return buf;
}
static inline float *load_floats(const char *path, size_t n) { return load_raw(path, n, sizeof(float)); }
static inline int   *load_ints(const char *path, size_t n)   { return load_raw(path, n, sizeof(int)); }

// Print max abs error and PASS/FAIL. Returns 1 on pass.
static inline int check_close(const char *name, const float *got, const float *want, int n, float tol) {
    float max_err = 0.0f;
    int has_nan = 0;
    for (int i = 0; i < n; i++) {
        float err = fabsf(got[i] - want[i]);
        if (isnan(err)) has_nan = 1;
        else if (err > max_err) max_err = err;
    }
    int ok = !has_nan && max_err <= tol;
    printf("  %-24s max_err %.2e (tol %.0e)%s  %s\n", name, max_err, tol,
           has_nan ? " NaN!" : "", ok ? "PASS" : "FAIL");
    return ok;
}

static inline int check_ints(const char *name, const int *got, const int *want, int n) {
    for (int i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            printf("  %-24s first mismatch at %d: got %d, want %d  FAIL\n", name, i, got[i], want[i]);
            return 0;
        }
    }
    printf("  %-24s %d/%d equal  PASS\n", name, n, n);
    return 1;
}

#endif
