// Each op against PyTorch on random inputs (ref/ops, from tools/export_ref.py).

#include <string.h>
#include "../src/ops.h"
#include "test_util.h"

#define DIM     288
#define HIDDEN  768
#define N_HEADS 6

int main(void) {
    int ok = 1;
    printf("test_ops\n");

    {   // rmsnorm
        float *x = load_floats("ref/ops/rmsnorm_x.bin", DIM);
        float *w = load_floats("ref/ops/rmsnorm_w.bin", DIM);
        float *want = load_floats("ref/ops/rmsnorm_out.bin", DIM);
        float out[DIM];
        rmsnorm(out, x, w, DIM);
        ok &= check_close("rmsnorm", out, want, DIM, 1e-5f);
        free(x); free(w); free(want);
    }
    {   // matmul (768 x 288, like w1)
        float *W = load_floats("ref/ops/matmul_W.bin", (size_t)HIDDEN * DIM);
        float *x = load_floats("ref/ops/matmul_x.bin", DIM);
        float *want = load_floats("ref/ops/matmul_out.bin", HIDDEN);
        float out[HIDDEN];
        matmul(out, W, x, HIDDEN, DIM);
        ok &= check_close("matmul", out, want, HIDDEN, 1e-4f);   // 288-term sums: more rounding
        free(W); free(x); free(want);
    }
    {   // softmax (in place)
        float *x = load_floats("ref/ops/softmax_x.bin", 37);
        float *want = load_floats("ref/ops/softmax_out.bin", 37);
        softmax(x, 37);
        ok &= check_close("softmax", x, want, 37, 1e-6f);
        free(x); free(want);
    }
    {   // rope (in place, all heads of one vector, position 7)
        float *x = load_floats("ref/ops/rope_x.bin", DIM);
        float *want = load_floats("ref/ops/rope_out.bin", DIM);
        rope(x, N_HEADS, DIM / N_HEADS, 7);
        ok &= check_close("rope", x, want, DIM, 1e-5f);
        free(x); free(want);
    }
    {   // swiglu (in place on a)
        float *a = load_floats("ref/ops/swiglu_a.bin", HIDDEN);
        float *b = load_floats("ref/ops/swiglu_b.bin", HIDDEN);
        float *want = load_floats("ref/ops/swiglu_out.bin", HIDDEN);
        swiglu(a, b, HIDDEN);
        ok &= check_close("swiglu", a, want, HIDDEN, 1e-5f);
        free(a); free(b); free(want);
    }

    printf(ok ? "test_ops: all passed\n" : "test_ops: FAILED\n");
    return ok ? 0 : 1;
}
