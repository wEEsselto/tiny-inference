#ifndef SAMPLER_H
#define SAMPLER_H

// Greedy sampling: the index of the largest logit.
int sample_argmax(const float *logits, int n);

#endif
