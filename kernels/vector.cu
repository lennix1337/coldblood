// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Vector rasteriser: one block per tile of 16 x 16 pixels walks the commands binned to its tile.
// Coverage is the exact signed area of the segments over the pixel; soft shapes use the distance to them.
// Colours are composited in display space (sRGB), premultiplied, as browsers and design tools do.

struct Vg {
    u64 frame, wide, tiles, entries, segs, cmds, paints, stops, snap, blur, src, dst;
    int w, h, tiles_x, tiles_y, ox, oy, limit, snapshot, bw, bh, radius, axis;
    float sigma;
    int factor;
};

#define VG_FILL 0
#define VG_SOFT 1
#define VG_PUSH_CLIP 2
#define VG_POP_CLIP 3
#define VG_PUSH_LAYER 4
#define VG_POP_LAYER 5
#define VG_BACKDROP 6
#define VG_CMD 8
#define VG_PAINT 24
#define VG_DEPTH 6

struct vg4 { float r, g, b, a; };
__device__ inline vg4 vg_mk(float r, float g, float b, float a) { vg4 c = {r, g, b, a}; return c; }
__device__ inline vg4 vg_scale(vg4 c, float k) { return vg_mk(c.r * k, c.g * k, c.b * k, c.a * k); }

__device__ inline float vg_hash(int x, int y) {
    unsigned int n = (unsigned int)x * 0x8da6b343u + (unsigned int)y * 0xd8163841u;
    n = (n ^ (n >> 13)) * 0x5bd1e995u;
    n ^= n >> 15;
    return (n >> 8) * (1.0f / 16777216.0f);
}

__device__ inline float vg_value(float x, float y) {
    float xf = floorf(x), yf = floorf(y), fx = x - xf, fy = y - yf;
    int i = (int)xf, j = (int)yf;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    float a = vg_hash(i, j) * (1.0f - fx) + vg_hash(i + 1, j) * fx;
    float b = vg_hash(i, j + 1) * (1.0f - fx) + vg_hash(i + 1, j + 1) * fx;
    return a * (1.0f - fy) + b * fy;
}

// Exact coverage of the pixel [px, px + 1] x [py, py + 1]: each segment adds its signed area to its right.
__device__ float vg_area(const float* s, int n, float px, float py, float area) {
    for (int k = 0; k < n; ++k, s += 4) {
        float y = s[1] - py, dyy = s[3] - s[1];
        float y0 = clamp01(y), y1 = clamp01(y + dyy), dy = y0 - y1;
        if (dy == 0.0f) continue;
        float inv = 1.0f / dyy, t0 = (y0 - y) * inv, t1 = (y1 - y) * inv;
        float sx = s[0] - px, dx = s[2] - s[0];
        float x0 = sx + t0 * dx, x1 = sx + t1 * dx;
        float xmin = fminf(x0, x1), xmax = fmaxf(x0, x1);
        // Wholly to the left of the pixel: all of its height counts. Wholly to the right: none.
        if (xmax <= 0.0f) { area += dy; continue; }
        if (xmin >= 1.0f) continue;
        float a = xmin - 1e-6f, b = fminf(xmax, 1.0f), c = fmaxf(b, 0.0f), d = fmaxf(a, 0.0f);
        area += dy * (b + 0.5f * (d * d - c * c) - a) / (b - a);
    }
    return area;
}

// Signed distance from the point to a closed outline, negative inside (nonzero winding).
__device__ float vg_distance(const float* s, int n, float px, float py) {
    float best = 1e18f;
    int winding = 0;
    for (int k = 0; k < n; ++k, s += 4) {
        float ex = s[2] - s[0], ey = s[3] - s[1], wx = px - s[0], wy = py - s[1];
        float t = clamp01((wx * ex + wy * ey) / fmaxf(ex * ex + ey * ey, 1e-12f));
        float dx = wx - ex * t, dy = wy - ey * t;
        best = fminf(best, dx * dx + dy * dy);
        if ((s[1] <= py) != (s[3] <= py)) {
            if (s[0] + ex * (py - s[1]) / ey < px) winding += s[3] > s[1] ? 1 : -1;
        }
    }
    float d = sqrtf(best);
    return winding != 0 ? -d : d;
}

__device__ inline vg4 vg_texel(const unsigned char* p, int w, int h, int x, int y) {
    x = x < 0 ? 0 : x >= w ? w - 1 : x;
    y = y < 0 ? 0 : y >= h ? h - 1 : y;
    p += 4ull * ((u64)y * w + x);
    float a = p[3] / 255.0f;
    return vg_mk(p[0] / 255.0f * a, p[1] / 255.0f * a, p[2] / 255.0f * a, a);
}

__device__ inline vg4 vg_bilinear(const unsigned char* p, int w, int h, float u, float v) {
    float x = u * w - 0.5f, y = v * h - 0.5f, xf = floorf(x), yf = floorf(y), fx = x - xf, fy = y - yf;
    int i = (int)xf, j = (int)yf;
    vg4 a = vg_texel(p, w, h, i, j), b = vg_texel(p, w, h, i + 1, j), c = vg_texel(p, w, h, i, j + 1), d = vg_texel(p, w, h, i + 1, j + 1);
    float k0 = (1 - fx) * (1 - fy), k1 = fx * (1 - fy), k2 = (1 - fx) * fy, k3 = fx * fy;
    return vg_mk(a.r * k0 + b.r * k1 + c.r * k2 + d.r * k3, a.g * k0 + b.g * k1 + c.g * k2 + d.g * k3,
        a.b * k0 + b.b * k1 + c.b * k2 + d.b * k3, a.a * k0 + b.a * k1 + c.a * k2 + d.a * k3);
}

// A picture stored with its half-size levels one after another; the level follows the scale, so it never shimmers.
__device__ vg4 vg_picture(const float* q, float u, float v) {
    const unsigned char* base = (const unsigned char*)(((u64)__float_as_uint(q[18]) << 32) | __float_as_uint(q[17]));
    int w = (int)q[19], h = (int)q[20], levels = (int)q[21];
    float tx = sqrtf(q[5] * q[5] + q[7] * q[7]) * w / q[13], ty = sqrtf(q[6] * q[6] + q[8] * q[8]) * h / q[14];
    float lod = clampf(log2f(fmaxf(fmaxf(tx, ty), 1.0f)), 0.0f, levels - 1.0f);
    int low = (int)lod;
    float mix_ = lod - low;
    const unsigned char* p = base;
    int lw = w, lh = h;
    for (int l = 0; l < low; ++l) { p += 4ull * lw * lh; lw = lw > 1 ? lw / 2 : 1; lh = lh > 1 ? lh / 2 : 1; }
    vg4 a = vg_bilinear(p, lw, lh, u, v);
    if (mix_ > 0.0f && low + 1 < levels) {
        const unsigned char* p2 = p + 4ull * lw * lh;
        vg4 b = vg_bilinear(p2, lw > 1 ? lw / 2 : 1, lh > 1 ? lh / 2 : 1, u, v);
        a = vg_mk(a.r + (b.r - a.r) * mix_, a.g + (b.g - a.g) * mix_, a.b + (b.b - a.b) * mix_, a.a + (b.a - a.a) * mix_);
    }
    return a;
}

// Premultiplied colour of a paint at the centre of the pixel.
__device__ vg4 vg_shade(const Vg& p, const float* q, float px, float py) {
    int kind = (int)q[0];
    if (kind == 0) return vg_mk(q[1] * q[4], q[2] * q[4], q[3] * q[4], q[4]);
    float x = q[5] * px + q[7] * py + q[9], y = q[6] * px + q[8] * py + q[10];
    if (kind == 4) {
        vg4 c = vg_picture(q, (x - q[11]) / q[13], (y - q[12]) / q[14]);
        return vg_mk(c.r * q[1] * q[4], c.g * q[2] * q[4], c.b * q[3] * q[4], c.a * q[4]);
    }
    float t;
    if (kind == 1) {
        float dx = q[13] - q[11], dy = q[14] - q[12];
        t = ((x - q[11]) * dx + (y - q[12]) * dy) / fmaxf(dx * dx + dy * dy, 1e-9f);
    } else if (kind == 2) {
        t = sqrtf(sq(x - q[11]) + sq(y - q[12])) / fmaxf(q[13], 1e-6f);
    } else {
        t = atan2f(y - q[12], x - q[11]) * 0.15915494f - q[13];
        t -= floorf(t);
    }
    const float* s = (const float*)p.stops + 5 * (int)q[15];
    int n = (int)q[16];
    int k = 0;
    while (k < n - 2 && t > s[5 * (k + 1)]) ++k;
    const float* a = s + 5 * k;
    const float* b = n > 1 ? a + 5 : a;
    float f = clamp01((t - a[0]) / fmaxf(b[0] - a[0], 1e-6f));
    float alpha = (a[4] + (b[4] - a[4]) * f) * q[4];
    // Dither by half a level: long gradients do not band.
    float d = (vg_hash((int)px + 7, (int)py + 3) - 0.5f) / 255.0f;
    return vg_mk((a[1] + (b[1] - a[1]) * f + d) * alpha, (a[2] + (b[2] - a[2]) * f + d) * alpha,
        (a[3] + (b[3] - a[3]) * f + d) * alpha, alpha);
}

__device__ inline float vg_mode(int mode, float b, float s) {
    switch (mode) {
        case 1: return fminf(b + s, 1.0f);
        case 2: return b + s - b * s;
        case 3: return b * s;
        case 4: return b <= 0.5f ? 2.0f * b * s : 1.0f - 2.0f * (1.0f - b) * (1.0f - s);
        case 5: return (1.0f - 2.0f * s) * b * b + 2.0f * s * b;
        default: return s;
    }
}

__device__ inline vg4 vg_over(vg4 dst, vg4 src, int mode) {
    if (mode == 0 || src.a <= 0.0f || dst.a <= 0.0f) {
        float k = 1.0f - src.a;
        return vg_mk(src.r + dst.r * k, src.g + dst.g * k, src.b + dst.b * k, src.a + dst.a * k);
    }
    float sa = src.a, da = dst.a, both = sa * da;
    return vg_mk(dst.r * (1 - sa) + src.r * (1 - da) + both * vg_mode(mode, dst.r / da, src.r / sa),
        dst.g * (1 - sa) + src.g * (1 - da) + both * vg_mode(mode, dst.g / da, src.g / sa),
        dst.b * (1 - sa) + src.b * (1 - da) + both * vg_mode(mode, dst.b / da, src.b / sa), sa + da * (1 - sa));
}

__device__ inline vg4 vg_blurred(const Vg& p, int slot, float px, float py) {
    const float* src = (const float*)p.blur + 3ull * slot * p.bw * p.bh;
    float x = px / p.factor - 0.5f, y = py / p.factor - 0.5f, xf = floorf(x), yf = floorf(y), fx = x - xf, fy = y - yf;
    int i = (int)xf, j = (int)yf;
    int x0 = i < 0 ? 0 : i >= p.bw ? p.bw - 1 : i, x1 = i + 1 < 0 ? 0 : i + 1 >= p.bw ? p.bw - 1 : i + 1;
    int y0 = j < 0 ? 0 : j >= p.bh ? p.bh - 1 : j, y1 = j + 1 < 0 ? 0 : j + 1 >= p.bh ? p.bh - 1 : j + 1;
    v3 c = mix(mix(read3(src, (u64)y0 * p.bw + x0), read3(src, (u64)y0 * p.bw + x1), fx),
        mix(read3(src, (u64)y1 * p.bw + x0), read3(src, (u64)y1 * p.bw + x1), fx), fy);
    return vg_mk(c.x, c.y, c.z, 1.0f);
}

extern "C" __global__ void vg_raster(const Vg* P) {
    const Vg& p = *P;
    int tx = p.ox + blockIdx.x, ty = p.oy + blockIdx.y;
    int px = tx * 16 + threadIdx.x, py = ty * 16 + threadIdx.y;
    if (tx >= p.tiles_x || ty >= p.tiles_y || px >= p.w || py >= p.h) return;
    const float* starts = (const float*)p.tiles;
    int tile = ty * p.tiles_x + tx;
    int first = (int)starts[tile], last = (int)starts[tile + 1];
    u64 at = (u64)py * p.w + px;
    if (first == last && !p.snapshot) return;
    unsigned char* frame = (unsigned char*)p.frame + 3 * at;
    unsigned short* wide = p.wide ? (unsigned short*)p.wide + 3 * at : 0;
    // With a 16-bit frame, compose over it: its precision is kept.
    vg4 cur = wide ? vg_mk(wide[0] / 65535.0f, wide[1] / 65535.0f, wide[2] / 65535.0f, 1.0f)
        : vg_mk(frame[0] / 255.0f, frame[1] / 255.0f, frame[2] / 255.0f, 1.0f);
    bool touched = false;
    vg4 under[VG_DEPTH];
    float under_opacity[VG_DEPTH], clips[VG_DEPTH], clip = 1.0f;
    int under_mode[VG_DEPTH];
    int layers = 0, clipped = 0;
    float fx = px + 0.5f, fy = py + 0.5f;
    for (int e = first; e < last; ++e) {
        const float* entry = (const float*)p.entries + 4 * e;
        int index = (int)entry[0];
        if (index >= p.limit) break;
        const float* cmd = (const float*)p.cmds + VG_CMD * index;
        int op = (int)cmd[0];
        if (op == VG_POP_CLIP) {
            if (clipped > 0) clip = clips[--clipped];
            continue;
        }
        if (op == VG_PUSH_LAYER) {
            if (layers < VG_DEPTH) {
                under[layers] = cur;
                under_opacity[layers] = cmd[4];
                under_mode[layers] = (int)cmd[3];
                ++layers;
                cur = vg_mk(0, 0, 0, 0);
            }
            continue;
        }
        if (op == VG_POP_LAYER) {
            if (layers > 0) { --layers; cur = vg_over(under[layers], vg_scale(cur, under_opacity[layers]), under_mode[layers]); }
            continue;
        }
        const float* segs = (const float*)p.segs + 4 * (int)entry[2];
        int n = (int)entry[3];
        float cover;
        if (op == VG_SOFT) {
            if (n == 0) cover = entry[1];
            else {
                // A stroke much finer than the blur (cmd[4] wide) has two edges: its blur fades, it does not swell.
                float d = vg_distance(segs, n, fx, fy), scale = 1.0f / (1.41421356f * cmd[5]), thin = cmd[4];
                if (thin > 0.0f) d = fmaxf(d, -0.5f * thin);
                cover = 0.5f * erfcf(d * scale);
                if (thin > 0.0f) cover -= 0.5f * erfcf((d + thin) * scale);
            }
        } else {
            float area = vg_area(segs, n, (float)px, (float)py, entry[1]);
            if ((int)cmd[2] == 1) cover = fabsf(area - 2.0f * floorf(0.5f * area + 0.5f));
            else cover = fminf(fabsf(area), 1.0f);
        }
        if (op == VG_PUSH_CLIP) {
            if (clipped < VG_DEPTH) { clips[clipped++] = clip; clip *= cover; }
            continue;
        }
        cover *= clip;
        if (cover <= 0.0f) continue;
        touched = true;
        const float* paint = (const float*)p.paints + VG_PAINT * (int)cmd[1];
        if (cmd[6] > 0.0f) {
            // Chalk and pencil: the grain is fixed to the shape, so it does not swim when the camera moves.
            float x = paint[5] * fx + paint[7] * fy + paint[9], y = paint[6] * fx + paint[8] * fy + paint[10];
            float g = vg_value(x * 0.45f, y * 0.45f) * 0.55f + vg_hash((int)floorf(x * 1.3f), (int)floorf(y * 1.3f)) * 0.45f;
            cover *= 1.0f - cmd[6] * (1.0f - step(0.18f, 0.62f, g));
        }
        vg4 src = vg_shade(p, paint, fx, fy);
        if (op == VG_BACKDROP) {
            vg4 behind = vg_blurred(p, (int)cmd[7], fx, fy);
            // A little more saturation than the blur keeps: frosted glass, not grey fog.
            float l = 0.2126f * behind.r + 0.7152f * behind.g + 0.0722f * behind.b;
            behind = vg_mk(clamp01(l + (behind.r - l) * 1.35f), clamp01(l + (behind.g - l) * 1.35f), clamp01(l + (behind.b - l) * 1.35f), 1.0f);
            vg4 glass = vg_over(behind, src, 0);
            cur = vg_mk(cur.r + (glass.r - cur.r) * cover, cur.g + (glass.g - cur.g) * cover, cur.b + (glass.b - cur.b) * cover,
                cur.a + (1.0f - cur.a) * cover);
            continue;
        }
        cur = vg_over(cur, vg_scale(src, cover), (int)cmd[3]);
    }
    while (layers > 0) { --layers; cur = vg_over(under[layers], vg_scale(cur, under_opacity[layers]), under_mode[layers]); }
    if (p.snapshot) {
        write3((float*)p.snap, at, mk(cur.r, cur.g, cur.b));
        return;
    }
    // A pixel no shape covers keeps its value exactly.
    if (!touched) return;
    // Below half a level of noise.
    float d = (vg_hash(px, py) - 0.5f) * 0.9f;
    float c[3] = {cur.r, cur.g, cur.b};
    for (int k = 0; k < 3; ++k) frame[k] = (unsigned char)clampf(c[k] * 255.0f + d + 0.5f, 0.0f, 255.0f);
    if (wide)
        for (int k = 0; k < 3; ++k) wide[k] = (unsigned short)clampf(c[k] * 65535.0f + 0.5f, 0.0f, 65535.0f);
}

// The snapshot of the canvas, averaged down by `factor`.
extern "C" __global__ void vg_down(const Vg* P) {
    const Vg& p = *P;
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.bw || y >= p.bh) return;
    v3 sum = splat3(0.0f);
    int n = 0;
    for (int j = 0; j < p.factor; ++j)
        for (int i = 0; i < p.factor; ++i) {
            int sx = x * p.factor + i, sy = y * p.factor + j;
            if (sx >= p.w || sy >= p.h) continue;
            sum = sum + read3((const float*)p.snap, (u64)sy * p.w + sx);
            ++n;
        }
    write3((float*)p.dst, (u64)y * p.bw + x, sum * (1.0f / (n > 0 ? n : 1)));
}

// One direction of a Gaussian on the small picture.
extern "C" __global__ void vg_blur(const Vg* P) {
    const Vg& p = *P;
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.bw || y >= p.bh) return;
    v3 sum = splat3(0.0f);
    float total = 0.0f;
    for (int k = -p.radius; k <= p.radius; ++k) {
        int sx = p.axis == 0 ? x + k : x, sy = p.axis == 1 ? y + k : y;
        sx = sx < 0 ? 0 : sx >= p.bw ? p.bw - 1 : sx;
        sy = sy < 0 ? 0 : sy >= p.bh ? p.bh - 1 : sy;
        float weight = expf(-0.5f * k * k / (p.sigma * p.sigma));
        sum = sum + read3((const float*)p.src, (u64)sy * p.bw + sx) * weight;
        total += weight;
    }
    write3((float*)p.dst, (u64)y * p.bw + x, sum * (1.0f / total));
}
