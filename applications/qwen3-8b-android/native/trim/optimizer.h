#pragma once
// Reconstruct the B side of state 1 from just the clipped FP32 gradient.
static float alpha1, bias1;
static inline float rebuild(float g, float &a, float &v) {
    a = 0.f + .1f * (g - 0.f);
    v = .95f * 0.f + .05f * g * g;
    return 0.f - alpha1 * a / (sqrtf(v) / bias1 + 1.e-8f);
}
static inline float currentB(int k) {
    if (!step)
        return theta[k];
    float a, v;
    return rebuild(theta[k], a, v);
}
static void contractState() {
    for (int i = 0; i < L; i++)
        for (int z = 0; z < 7; z++) {
            int k = param[i][z].b;
            for (int end = k + 8 * dimOut[z]; k < end; k++) {
                float a, v, t = rebuild(grad[k], a, v);
                check(!memcmp(&t, theta + k, 4) && !memcmp(&a, first + k, 4) &&
                      !memcmp(&v, second + k, 4));
                theta[k] = grad[k];
            }
        }
    check(!madvise(grad, 4 * NP, MADV_DONTNEED));
    check(!madvise(first, 4 * NP, MADV_DONTNEED));
    check(!madvise(second, 4 * NP, MADV_DONTNEED));
}
static void expandState() {
    for (int i = 0; i < L; i++)
        for (int z = 0; z < 7; z++) {
            int k = param[i][z].b;
            for (int end = k + 8 * dimOut[z]; k < end; k++)
                theta[k] = rebuild(theta[k], first[k], second[k]);
        }
}
