// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Shared math, noise and camera code of every kernel. Compiled at start-up with NVRTC.
typedef unsigned long long u64;
typedef unsigned int u32;

struct v3 { float x, y, z; };
__device__ inline v3 mk(float x, float y, float z) { v3 r = {x, y, z}; return r; }
__device__ inline v3 splat3(float a) { return mk(a, a, a); }
__device__ inline v3 operator+(v3 a, v3 b) { return mk(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline v3 operator-(v3 a, v3 b) { return mk(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline v3 operator*(v3 a, v3 b) { return mk(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ inline v3 operator*(v3 a, float k) { return mk(a.x * k, a.y * k, a.z * k); }
__device__ inline v3 operator*(float k, v3 a) { return a * k; }
__device__ inline v3 operator+(v3 a, float k) { return mk(a.x + k, a.y + k, a.z + k); }
__device__ inline float dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline float length(v3 a) { return sqrtf(dot(a, a)); }
__device__ inline v3 unit(v3 a) { return a * (1.0f / fmaxf(length(a), 1e-8f)); }
__device__ inline v3 mix(v3 a, v3 b, float k) { return a * (1.0f - k) + b * k; }
__device__ inline float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__device__ inline float clamp01(float x) { return clampf(x, 0.0f, 1.0f); }
__device__ inline float step(float e0, float e1, float x) {
    float k = clamp01((x - e0) / (e1 - e0));
    return k * k * (3.0f - 2.0f * k);
}
__device__ inline float sq(float x) { return x * x; }

// Value noise in [0, 1] over a 512 x 512 lattice.
__device__ inline float noise(const float* lattice, float x, float y) {
    float xf = floorf(x), yf = floorf(y);
    float fx = x - xf, fy = y - yf;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    int xi = (int)((long long)xf & 511), yi = (int)((long long)yf & 511);
    int x1 = (xi + 1) & 511, y1 = (yi + 1) & 511;
    float a = lattice[yi * 512 + xi] * (1.0f - fx) + lattice[yi * 512 + x1] * fx;
    float b = lattice[y1 * 512 + xi] * (1.0f - fx) + lattice[y1 * 512 + x1] * fx;
    return a * (1.0f - fy) + b * fy;
}

__device__ inline float fbm(const float* lattice, float x, float y, int octaves, float gain = 0.5f) {
    float total = 0.0f, amp = 0.5f, norm = 0.0f;
    for (int i = 0; i < octaves; i++) {
        total += amp * noise(lattice, x + 17.3f * i, y + 5.1f * i);
        norm += amp;
        x *= 2.03f;
        y *= 2.03f;
        amp *= gain;
    }
    return total / norm;
}

// Pinhole camera: world axes x east, y up, z south.
struct Camera {
    float eye[3], forward[3], right[3], up[3];
    float focal;
};
__device__ inline v3 load3(const float* p) { return mk(p[0], p[1], p[2]); }
__device__ inline v3 ray(const Camera& c, int px, int py, int w, int h) {
    float x = (px + 0.5f) - w / 2.0f;
    float y = h / 2.0f - (py + 0.5f);
    return unit(load3(c.forward) * c.focal + load3(c.right) * x + load3(c.up) * y);
}

__device__ inline v3 read3(const float* p, u64 i) { return mk(p[3 * i], p[3 * i + 1], p[3 * i + 2]); }
__device__ inline void write3(float* p, u64 i, v3 c) {
    p[3 * i] = c.x;
    p[3 * i + 1] = c.y;
    p[3 * i + 2] = c.z;
}
