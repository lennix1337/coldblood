// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Talking-head compositing: a stretch of a picture drawn into a rounded rectangle, and caption words.
// Both write the finished 8-bit frame (and the 16-bit master when there is one). Include after common.cu.

// Blends `c` (0..255) over one pixel.
__device__ inline void put(u64 frame, u64 wide, u64 at, v3 c, float a) {
    unsigned char* p = (unsigned char*)frame + 3 * at;
    v3 under = mk(p[0], p[1], p[2]);
    v3 out = mix(under, c, a);
    p[0] = (unsigned char)clampf(out.x + 0.5f, 0.0f, 255.0f);
    p[1] = (unsigned char)clampf(out.y + 0.5f, 0.0f, 255.0f);
    p[2] = (unsigned char)clampf(out.z + 0.5f, 0.0f, 255.0f);
    if (wide) {
        unsigned short* q = (unsigned short*)wide + 3 * at;
        v3 o = mix(mk(q[0], q[1], q[2]), c * 257.0f, a);
        q[0] = (unsigned short)clampf(o.x, 0.0f, 65535.0f);
        q[1] = (unsigned short)clampf(o.y, 0.0f, 65535.0f);
        q[2] = (unsigned short)clampf(o.z, 0.0f, 65535.0f);
    }
}

// Signed distance to a rounded rectangle: negative inside.
__device__ inline float rounded(float x, float y, float cx, float cy, float hw, float hh, float r) {
    float qx = fabsf(x - cx) - (hw - r), qy = fabsf(y - cy) - (hh - r);
    float ox = fmaxf(qx, 0.0f), oy = fmaxf(qy, 0.0f);
    return sqrtf(ox * ox + oy * oy) + fminf(fmaxf(qx, qy), 0.0f) - r;
}

struct Picture {
    u64 frame, wide, src;
    int w, h, sw, sh;
    float sx0, sy0, sx1, sy1;  // the stretch of the source, in its pixels
    float dx0, dy0, dx1, dy1;  // where it goes on the frame
    float radius, opacity, border, shadow;
    float gain[3], colour[3];  // `colour` fills a picture without source, and the border
    float grain, seed, blur, dim;
};

__device__ inline v3 texel(const unsigned short* s, int sw, int sh, float x, float y) {
    x = clampf(x - 0.5f, 0.0f, sw - 1.0f);
    y = clampf(y - 0.5f, 0.0f, sh - 1.0f);
    int x0 = (int)x, y0 = (int)y;
    int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
    float fx = x - x0, fy = y - y0;
    const unsigned short* a = s + 4 * ((u64)y0 * sw + x0);
    const unsigned short* b = s + 4 * ((u64)y0 * sw + x1);
    const unsigned short* c = s + 4 * ((u64)y1 * sw + x0);
    const unsigned short* d = s + 4 * ((u64)y1 * sw + x1);
    v3 top = mix(mk(a[0], a[1], a[2]), mk(b[0], b[1], b[2]), fx);
    v3 low = mix(mk(c[0], c[1], c[2]), mk(d[0], d[1], d[2]), fx);
    return mix(top, low, fy) * (1.0f / 257.0f);
}

__device__ inline float grain_at(int x, int y, float seed) {
    u32 h = (u32)x * 374761393u + (u32)y * 668265263u + (u32)seed * 2246822519u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (h & 0xffffu) / 65535.0f - 0.5f;
}

extern "C" __global__ void ugc_picture(const Picture* P) {
    float reach = P->shadow > 0.0f ? 60.0f : 1.0f;
    int x = (int)floorf(P->dx0 - reach) + blockIdx.x * blockDim.x + threadIdx.x;
    int y = (int)floorf(P->dy0 - reach) + blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 0 || x >= P->w || y < 0 || y >= P->h || x > P->dx1 + reach || y > P->dy1 + reach) return;
    float px = x + 0.5f, py = y + 0.5f;
    float cx = (P->dx0 + P->dx1) * 0.5f, cy = (P->dy0 + P->dy1) * 0.5f;
    float hw = (P->dx1 - P->dx0) * 0.5f, hh = (P->dy1 - P->dy0) * 0.5f;
    float r = fminf(P->radius, fminf(hw, hh));
    float d = rounded(px, py, cx, cy, hw, hh, r);
    u64 at = (u64)y * P->w + x;
    if (P->shadow > 0.0f && d > -1.0f) {
        float s = fmaxf(rounded(px, py - 10.0f, cx, cy, hw, hh, r), 0.0f);
        put(P->frame, P->wide, at, mk(0.0f, 0.0f, 0.0f), P->shadow * P->opacity * expf(-s * s / (2.0f * 22.0f * 22.0f)) * clamp01(d + 1.0f));
    }
    float cover = clamp01(0.5f - d);
    if (cover <= 0.0f) return;
    v3 c = mk(P->colour[0], P->colour[1], P->colour[2]);
    if (P->src) {
        const unsigned short* s = (const unsigned short*)P->src;
        float kx = (P->sx1 - P->sx0) / (P->dx1 - P->dx0), ky = (P->sy1 - P->sy0) / (P->dy1 - P->dy0);
        float u = P->sx0 + (px - P->dx0) * kx, v = P->sy0 + (py - P->dy0) * ky;
        if (P->blur > 0.0f) {
            // A disk of taps on a golden-angle spiral.
            v3 sum = mk(0.0f, 0.0f, 0.0f);
            float turn = grain_at(x, y, 7.0f) * 6.2831853f;
            for (int i = 0; i < 40; i++) {
                float rr = P->blur * sqrtf((i + 0.5f) / 40.0f), a = i * 2.3999632f + turn;
                sum = sum + texel(s, P->sw, P->sh, u + rr * cosf(a), v + rr * sinf(a));
            }
            c = sum * (1.0f / 40.0f);
        } else if (kx > 1.4f || ky > 1.4f) {
            // Shrunk pictures need more than one tap per pixel, or they shimmer.
            v3 sum = mk(0.0f, 0.0f, 0.0f);
            for (int j = 0; j < 3; j++)
                for (int i = 0; i < 3; i++) sum = sum + texel(s, P->sw, P->sh, u + (i - 1) * kx / 3.0f, v + (j - 1) * ky / 3.0f);
            c = sum * (1.0f / 9.0f);
        } else {
            c = texel(s, P->sw, P->sh, u, v);
        }
        c = mk(c.x * P->gain[0], c.y * P->gain[1], c.z * P->gain[2]) * (1.0f - P->dim);
        if (P->grain > 0.0f) {
            float luma = (0.3f * c.x + 0.6f * c.y + 0.1f * c.z) / 255.0f;
            c = c + grain_at(x, y, P->seed) * P->grain * 38.0f * (1.0f - 0.6f * luma);
        }
        if (P->border > 0.0f) c = mix(c, mk(P->colour[0], P->colour[1], P->colour[2]), clamp01(d + P->border + 0.5f));
    }
    put(P->frame, P->wide, at, c, cover * P->opacity);
}

struct Word {
    u64 frame, wide, mark;
    int w, h, mw, mh;
    float x, y, scale, alpha;  // top-left corner of the mark on the frame
    float ink[3], ink2[3], edge[3];
    float wipe, outline, shadow;  // `wipe`: the share of the width already in `ink2`
};

__device__ inline float mark_at(const float* m, int mw, int mh, float u, float v, int channel) {
    u -= 0.5f;
    v -= 0.5f;
    if (u < -1.0f || v < -1.0f || u > mw || v > mh) return 0.0f;
    int x0 = (int)floorf(u), y0 = (int)floorf(v);
    float fx = u - x0, fy = v - y0, sum = 0.0f;
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++) {
            int x = x0 + i, y = y0 + j;
            if (x < 0 || y < 0 || x >= mw || y >= mh) continue;
            sum += m[2 * ((u64)y * mw + x) + channel] * (i ? fx : 1.0f - fx) * (j ? fy : 1.0f - fy);
        }
    return sum;
}

extern "C" __global__ void ugc_word(const Word* W) {
    float pad = W->outline + 14.0f;
    int x = (int)floorf(W->x - pad) + blockIdx.x * blockDim.x + threadIdx.x;
    int y = (int)floorf(W->y - pad) + blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 0 || x >= W->w || y < 0 || y >= W->h) return;
    if (x > W->x + W->mw * W->scale + pad || y > W->y + W->mh * W->scale + pad) return;
    const float* m = (const float*)W->mark;
    float u = (x + 0.5f - W->x) / W->scale, v = (y + 0.5f - W->y) / W->scale;
    u64 at = (u64)y * W->w + x;
    float shade = mark_at(m, W->mw, W->mh, u, v - 5.0f, 1) * W->shadow * W->alpha;
    if (shade > 0.002f) put(W->frame, W->wide, at, mk(0.0f, 0.0f, 0.0f), clamp01(shade));
    float ink = mark_at(m, W->mw, W->mh, u, v, 0);
    if (W->outline > 0.0f) {
        float r = W->outline / W->scale, grown = ink;
        for (int i = 0; i < 24; i++) {
            float a = i * 0.26179939f;
            grown = fmaxf(grown, mark_at(m, W->mw, W->mh, u + r * cosf(a), v + r * sinf(a), 0));
        }
        for (int i = 0; i < 8; i++) {
            float a = i * 0.78539816f + 0.4f;
            grown = fmaxf(grown, mark_at(m, W->mw, W->mh, u + 0.55f * r * cosf(a), v + 0.55f * r * sinf(a), 0));
        }
        if (grown > 0.002f) put(W->frame, W->wide, at, mk(W->edge[0], W->edge[1], W->edge[2]), grown * W->alpha);
    }
    if (ink > 0.002f) {
        // The mark has 12 empty pixels on each side of the word.
        float done = clamp01((W->wipe * (W->mw - 24.0f) + 12.0f - u) * W->scale + 0.5f);
        v3 c = mix(mk(W->ink[0], W->ink[1], W->ink[2]), mk(W->ink2[0], W->ink2[1], W->ink2[2]), done);
        put(W->frame, W->wide, at, c, ink * W->alpha);
    }
}
