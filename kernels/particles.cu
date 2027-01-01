// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Soft dots and streaks, accumulated without order and composited once, with a depth test.

struct Particle {
    float x, y, z, radius, alpha, r, g, b, dx, dy;
};

struct Splat {
    u64 image, depth, particles, cover, paint;
    int count, w, h, soft;
    float bias;
};

extern "C" __global__ void splat_clear(const Splat* S) {
    u64 i = blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = (u64)S->w * S->h;
    if (i >= n) return;
    ((float*)S->cover)[i] = 0.0f;
    write3((float*)S->paint, i, splat3(0.0f));
}

extern "C" __global__ void splat_add(const Splat* S) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= S->count) return;
    const Particle q = ((const Particle*)S->particles)[id];
    int w = S->w, h = S->h;
    if (!(q.z > 0.1f && q.x > -60.0f && q.x < w + 60.0f && q.y > -60.0f && q.y < h + 60.0f && q.alpha > 0.004f)) return;
    float reach = q.radius * (S->soft ? 3.0f : 2.0f);
    float big = fmaxf(reach + 2.0f, fmaxf(fabsf(q.dx), fabsf(q.dy)) + reach + 2.0f);
    int hi = big <= 6.0f ? 6 : big <= 12.0f ? 12 : big <= 24.0f ? 24 : big <= 48.0f ? 48 : 96;
    int half = hi / 2 + 1;
    const float* depth = (const float*)S->depth;
    float* cover = (float*)S->cover;
    float* paint = (float*)S->paint;
    for (int oy = -half; oy <= half; oy++) {
        for (int ox = -half; ox <= half; ox++) {
            float px = floorf(q.x) + ox, py = floorf(q.y) + oy;
            if (!(px >= 0.0f && px < w && py >= 0.0f && py < h)) continue;
            float qx = px + 0.5f - q.x, qy = py + 0.5f - q.y;
            float k = clampf((qx * q.dx + qy * q.dy) / (q.dx * q.dx + q.dy * q.dy + 1e-6f), -0.5f, 0.5f);
            float dist = sqrtf(sq(qx - k * q.dx) + sq(qy - k * q.dy));
            float a = S->soft ? expf(-sq(dist / (q.radius * 0.9f + 0.2f)) * 1.6f) * q.alpha
                              : clamp01(q.radius + 0.5f - dist) * q.alpha;
            if (!(a > 0.003f)) continue;
            u64 i = (u64)(int)py * w + (int)px;
            if (!(q.z < depth[i] + S->bias)) continue;
            atomicAdd(&cover[i], a);
            atomicAdd(&paint[3 * i], q.r * a);
            atomicAdd(&paint[3 * i + 1], q.g * a);
            atomicAdd(&paint[3 * i + 2], q.b * a);
        }
    }
}

extern "C" __global__ void splat_over(const Splat* S) {
    u64 i = blockIdx.x * blockDim.x + threadIdx.x;
    u64 n = (u64)S->w * S->h;
    if (i >= n) return;
    float c = ((const float*)S->cover)[i];
    if (c <= 0.0f) return;
    float opacity = 1.0f - expf(-c);
    float* image = (float*)S->image;
    v3 out = read3(image, i) * (1.0f - opacity) + read3((const float*)S->paint, i) * (opacity / fmaxf(c, 1e-6f));
    write3(image, i, out);
}
