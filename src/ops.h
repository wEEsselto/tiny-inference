#ifndef OPS_H
#define OPS_H

// The math kernels of the transformer. Pure functions on float arrays:
// no globals, no allocation. These are the targets of phase 3 (NEON, threads, int8).

// out = x / sqrt(mean(x^2) + 1e-5) * w                  all length n
void rmsnorm(float *out, const float *x, const float *w, int n);

// out = W @ x     W: (rows, cols) row-major, x: (cols), out: (rows)
void matmul(float *out, const float *W, const float *x, int rows, int cols);

// in place: x = exp(x - max) / sum(exp(x - max))         length n
void softmax(float *x, int n);

// in place: rotate neighbor pairs (x[2i], x[2i+1]) of every head by pos * freq_i,
// freq_i = 10000^(-2i / head_size). x holds n_heads * head_size floats.
void rope(float *x, int n_heads, int head_size, int pos);

// in place: a = silu(a) * b,  silu(v) = v / (1 + exp(-v))   length n
void swiglu(float *a, const float *b, int n);

#endif
