// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Bloom, filmic curve, colour grade, vignette, grain and the 8-bit overlays (labels, plates).

struct Bloom {
    u64 image, small_a, small_b, out;
    int w, h, sw, sh, first;
    float exposure, threshold, pad;
};

// Mean over each low-resolution cell of what lies above `threshold`: 0.9 keeps the highlights, 0 the whole image.
extern "C" __global__ void bloom_down(const Bloom* B) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= B->sw || y >= B->sh) return;
    int x0 = (int)((long long)x * B->w / B->sw), x1 = (int)(((long long)(x + 1) * B->w + B->sw - 1) / B->sw);
    int y0 = (int)((long long)y * B->h / B->sh), y1 = (int)(((long long)(y + 1) * B->h + B->sh - 1) / B->sh);
    const float* image = (const float*)B->image;
    v3 sum = splat3(0.0f);
    for (int j = y0; j < y1; j++)
        for (int i = x0; i < x1; i++) {
            v3 c = read3(image, (u64)j * B->w + i) * B->exposure;
            sum = sum + mk(fmaxf(c.x - B->threshold, 0.0f), fmaxf(c.y - B->threshold, 0.0f), fmaxf(c.z - B->threshold, 0.0f));
        }
    write3((float*)B->small_a, (u64)y * B->sw + x, sum * (1.0f / ((x1 - x0) * (y1 - y0))));
}

__device__ inline float tap(int k) { return k == 2 ? 6.0f / 16.0f : (k == 1 || k == 3) ? 4.0f / 16.0f : 1.0f / 16.0f; }

extern "C" __global__ void bloom_blur_x(const Bloom* B) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= B->sw || y >= B->sh) return;
    v3 sum = splat3(0.0f);
    for (int k = 0; k < 5; k++) sum = sum + read3((const float*)B->small_a, (u64)y * B->sw + min(max(x + k - 2, 0), B->sw - 1)) * tap(k);
    write3((float*)B->small_b, (u64)y * B->sw + x, sum);
}

extern "C" __global__ void bloom_blur_y(const Bloom* B) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= B->sw || y >= B->sh) return;
    v3 sum = splat3(0.0f);
    for (int k = 0; k < 5; k++) sum = sum + read3((const float*)B->small_b, (u64)min(max(y + k - 2, 0), B->sh - 1) * B->sw + x) * tap(k);
    write3((float*)B->small_a, (u64)y * B->sw + x, sum);
}

// Bilinear up-sampling (pixel centres aligned) added to `out`; `first` overwrites it.
extern "C" __global__ void bloom_up(const Bloom* B) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= B->w || y >= B->h) return;
    float sx = fmaxf((x + 0.5f) * ((float)B->sw / B->w) - 0.5f, 0.0f);
    float sy = fmaxf((y + 0.5f) * ((float)B->sh / B->h) - 0.5f, 0.0f);
    int x0 = (int)sx, y0 = (int)sy;
    int x1 = min(x0 + 1, B->sw - 1), y1 = min(y0 + 1, B->sh - 1);
    float fx = sx - x0, fy = sy - y0;
    const float* s = (const float*)B->small_a;
    v3 c = (read3(s, (u64)y0 * B->sw + x0) * (1.0f - fx) + read3(s, (u64)y0 * B->sw + x1) * fx) * (1.0f - fy) +
           (read3(s, (u64)y1 * B->sw + x0) * (1.0f - fx) + read3(s, (u64)y1 * B->sw + x1) * fx) * fy;
    u64 i = (u64)y * B->w + x;
    float* out = (float*)B->out;
    write3(out, i, B->first ? c : read3(out, i) + c);
}

struct Grade {
    u64 image, bloom, frame;  // frame: w*h*3 bytes
    int w, h;
    u32 seed;
    float exposure, bloom_amount, saturation, contrast, vignette, grain, lift, fade;
    float shadow[3], light[3], film, fringe;
};

// Film response: channels lean on each other, so strong colours pale towards white as they brighten instead of
// clipping. Matrices and curve fit of AgX (Troy Sobotka; fit by Benjamin Wrensch).
__device__ inline void film_curve(float v[3]) {
    const float in[9] = {0.842479f, 0.078434f, 0.079224f, 0.042328f, 0.878469f, 0.079166f, 0.042376f, 0.078434f, 0.879143f};
    const float out[9] = {1.196879f, -0.098021f, -0.099030f, -0.052897f, 1.151903f, -0.098961f, -0.052972f, -0.098043f, 1.151074f};
    float w[3];
    for (int k = 0; k < 3; k++) {
        float s = in[3 * k] * v[0] + in[3 * k + 1] * v[1] + in[3 * k + 2] * v[2];
        s = clamp01((log2f(fmaxf(s, 1e-10f)) + 12.47393f) / 16.5f);
        float s2 = s * s, s4 = s2 * s2;
        w[k] = 15.5f * s4 * s2 - 40.14f * s4 * s + 31.96f * s4 - 6.868f * s2 * s + 0.4298f * s2 + 0.1191f * s - 0.00232f;
    }
    for (int k = 0; k < 3; k++) v[k] = clamp01(out[3 * k] * w[0] + out[3 * k + 1] * w[1] + out[3 * k + 2] * w[2]);
}


__device__ inline u32 mix32(u32 x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// A seeded standard normal value per grain cell.
__device__ inline float gauss(u32 seed, int x, int y) {
    u32 a = mix32(seed ^ mix32((u32)x * 73856093u ^ mix32((u32)y)));
    u32 b = mix32(a + 0x9e3779b9u);
    float u1 = ((a >> 8) + 1) * (1.0f / 16777216.0f), u2 = (b >> 8) * (1.0f / 16777216.0f);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

// Light at a place between pixels.
__device__ inline v3 between(const Grade* G, float x, float y) {
    x = clampf(x, 0.0f, G->w - 1.001f); y = clampf(y, 0.0f, G->h - 1.001f);
    int x0 = (int)x, y0 = (int)y;
    const float* image = (const float*)G->image;
    u64 i = (u64)y0 * G->w + x0;
    float fx = x - x0, fy = y - y0;
    return mix(mix(read3(image, i), read3(image, i + 1), fx), mix(read3(image, i + G->w), read3(image, i + G->w + 1), fx), fy);
}

extern "C" __global__ void grade(const Grade* G) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= G->w || y >= G->h) return;
    u64 i = (u64)y * G->w + x;
    v3 c = read3((const float*)G->image, i);
    if (G->fringe != 0.0f) {
        // A lens draws red a little larger than blue, more so towards the corners.
        float dx = (x - 0.5f * G->w) / (0.5f * G->w), dy = (y - 0.5f * G->h) / (0.5f * G->w);
        float far = G->fringe * (dx * dx + dy * dy);
        c.x = between(G, x - dx * far, y - dy * far).x;
        c.z = between(G, x + dx * far, y + dy * far).z;
    }
    c = c * G->exposure;
    if (G->bloom_amount != 0.0f) c = c * (G->film != 0.0f ? 1.0f - G->bloom_amount : 1.0f) + read3((const float*)G->bloom, i) * G->bloom_amount;
    float v[3] = {c.x, c.y, c.z};
    if (G->film != 0.0f) film_curve(v);
    // ACES fitted curve, then display gamma.
    else for (int k = 0; k < 3; k++) {
        float s = v[k];
        s = (s * (2.51f * s + 0.03f)) / (s * (2.43f * s + 0.59f) + 0.14f);
        v[k] = powf(clamp01(s), 1.0f / 2.2f);
    }
    float luma = v[0] * 0.2126f + v[1] * 0.7152f + v[2] * 0.0722f;
    float t = step(0.05f, 0.75f, luma);
    float xx = -1.0f + 2.0f * x / (G->w - 1), yy = -1.0f + 2.0f * y / (G->h - 1);
    float r = sqrtf(xx * xx * 0.85f + yy * yy * 0.7f);
    float dark = 1.0f - G->vignette * step(0.45f, 1.35f, r);
    float noise_value = 0.0f;
    if (G->grain != 0.0f) {
        int sw = G->w / 2, sh = G->h / 2;
        float sx = fmaxf((x + 0.5f) * ((float)sw / G->w) - 0.5f, 0.0f);
        float sy = fmaxf((y + 0.5f) * ((float)sh / G->h) - 0.5f, 0.0f);
        int x0 = (int)sx, y0 = (int)sy;
        int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
        float fx = sx - x0, fy = sy - y0;
        noise_value = (gauss(G->seed, x0, y0) * (1.0f - fx) + gauss(G->seed, x1, y0) * fx) * (1.0f - fy) +
                      (gauss(G->seed, x0, y1) * (1.0f - fx) + gauss(G->seed, x1, y1) * fx) * fy;
    }
    unsigned char* frame = (unsigned char*)G->frame;
    for (int k = 0; k < 3; k++) {
        float s = luma + (v[k] - luma) * G->saturation;
        s = s * (G->shadow[k] * (1.0f - t) + G->light[k] * t);
        s = (s - 0.45f) * G->contrast + 0.45f + G->lift * (1.0f - s);
        s = s * dark;
        if (G->grain != 0.0f) s = s + G->grain * noise_value * (1.0f - luma * 0.6f);
        frame[3 * i + k] = (unsigned char)(clamp01(s * G->fade) * 255.0f + 0.5f);
    }
}

// A label (ink and soft shadow coverage) composited on the finished 8-bit frame.
struct Stamp {
    u64 frame, mark, wide;  // wide: the 16-bit frame, or 0; mark: mw*mh*2 floats
    int w, h, x, y, mw, mh;
    float alpha, color[3];
    int lo, hi;
    float highlight[3];
};

extern "C" __global__ void stamp(const Stamp* S) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= S->mw || j >= S->mh) return;
    int x = S->x + i, y = S->y + j;
    if (x < 0 || x >= S->w || y < 0 || y >= S->h) return;
    const float* mark = (const float*)S->mark + 2 * ((u64)j * S->mw + i);
    float ink = mark[0] * S->alpha, shadow = mark[1] * S->alpha * 0.75f;
    unsigned char* p = (unsigned char*)S->frame + 3 * ((u64)y * S->w + x);
    const float* tone = i >= S->lo && i < S->hi ? S->highlight : S->color;
    for (int k = 0; k < 3; k++) {
        float c = p[k];
        c = c * (1.0f - shadow);
        c = c * (1.0f - ink) + tone[k] * ink;
        p[k] = (unsigned char)clampf(c, 0.0f, 255.0f);
    }
    if (S->wide) {
        unsigned short* q = (unsigned short*)S->wide + 3 * ((u64)y * S->w + x);
        for (int k = 0; k < 3; k++) q[k] = (unsigned short)clampf(q[k] * (1.0f - shadow) * (1.0f - ink) + tone[k] * 257.0f * ink, 0.0f, 65535.0f);
    }
}

// Darkens a soft-edged patch so that light text reads over bright ground.
struct Plate {
    u64 frame, wide;
    int w, h, x0, y0, x1, y1;
    float cx, cy, rx, ry, strength, edge;
};

extern "C" __global__ void plate(const Plate* P) {
    int x = P->x0 + blockIdx.x * blockDim.x + threadIdx.x, y = P->y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->x1 || y >= P->y1) return;
    float dx = (x - P->cx) / P->rx, dy = (y - P->cy) / P->ry;
    float shade = 1.0f - P->strength * expf(-(powf(fabsf(dx), P->edge) * 0.7f + powf(fabsf(dy), P->edge) * 0.7f));
    unsigned char* p = (unsigned char*)P->frame + 3 * ((u64)y * P->w + x);
    for (int k = 0; k < 3; k++) p[k] = (unsigned char)((float)p[k] * shade);
    if (P->wide) {
        unsigned short* q = (unsigned short*)P->wide + 3 * ((u64)y * P->w + x);
        for (int k = 0; k < 3; k++) q[k] = (unsigned short)((float)q[k] * shade);
    }
}

struct Fill {
    u64 frame, wide;
    int w, h, x, y, fw, fh;
    float alpha, color[3];
};

// A flat rectangle over the finished frame.
extern "C" __global__ void fill(const Fill* F) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int x = F->x + i, y = F->y + j;
    if (i >= F->fw || j >= F->fh || x < 0 || y < 0 || x >= F->w || y >= F->h) return;
    unsigned char* p = (unsigned char*)F->frame + 3ull * ((u64)y * F->w + x);
    for (int k = 0; k < 3; k++) p[k] = (unsigned char)clampf(p[k] * (1.0f - F->alpha) + F->color[k] * F->alpha, 0.0f, 255.0f);
    if (F->wide) {
        unsigned short* q = (unsigned short*)F->wide + 3ull * ((u64)y * F->w + x);
        for (int k = 0; k < 3; k++) q[k] = (unsigned short)clampf(q[k] * (1.0f - F->alpha) + F->color[k] * 257.0f * F->alpha, 0.0f, 65535.0f);
    }
}
