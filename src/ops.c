#include <stddef.h>
#include <math.h>
#include "ops.h"

void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / sqrtf(ss / n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

void matmul(float *out, const float *W, const float *x, int rows, int cols) {
    // One dot product per output row. W is read strictly in memory order:
    // row i is W[i*cols .. i*cols + cols-1]. This loop is ~90% of the runtime.
    for (int i = 0; i < rows; i++) {
        const float *row = W + (size_t)i * cols;
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += row[j] * x[j];
        out[i] = sum;
    }
}

void softmax(float *x, int n) {
    // Subtracting the max does not change the result but keeps expf from overflowing.
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

void rope(float *x, int n_heads, int head_size, int pos) {
    for (int h = 0; h < n_heads; h++) {
        float *v = x + h * head_size;
        for (int i = 0; i < head_size; i += 2) {
            float freq  = 1.0f / powf(10000.0f, (float)i / head_size);
            float angle = pos * freq;
            float c = cosf(angle), s = sinf(angle);
            float a = v[i], b = v[i + 1];
            v[i]     = a * c - b * s;
            v[i + 1] = a * s + b * c;
        }
    }
}

void swiglu(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) {
        float v = a[i];
        a[i] = v / (1.0f + expf(-v)) * b[i];
    }
}
