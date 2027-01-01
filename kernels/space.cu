// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Textures with a mip chain, a small painter for screens and cards, pictures drawn into any four corners, and
// flat cards in 3D space with motion blur and depth of field. Everything is linear light with premultiplied alpha.

struct SpTex { const float4* data; int w, h, levels; };

__device__ inline float4 sp4(float r, float g, float b, float a) { float4 v = {r, g, b, a}; return v; }
__device__ inline float4 sp_add(float4 a, float4 b) { return sp4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ inline float4 sp_mul(float4 a, float k) { return sp4(a.x * k, a.y * k, a.z * k, a.w * k); }
__device__ inline float4 sp_mix(float4 a, float4 b, float k) { return sp_add(sp_mul(a, 1.0f - k), sp_mul(b, k)); }

__device__ inline const float4* sp_level(const SpTex& t, int level, int& w, int& h) {
    const float4* p = t.data;
    w = t.w;
    h = t.h;
    for (int i = 0; i < level; i++) {
        p += (u64)w * h;
        w = max(w >> 1, 1);
        h = max(h >> 1, 1);
    }
    return p;
}

// Bilinear at a position given in level-0 texels, clamped at the edges.
__device__ inline float4 sp_bilinear(const SpTex& t, int level, float x, float y) {
    int w, h;
    const float4* p = sp_level(t, level, w, h);
    float sx = x * w / t.w - 0.5f, sy = y * h / t.h - 0.5f;
    float xf = floorf(sx), yf = floorf(sy), fx = sx - xf, fy = sy - yf;
    int x0 = clamp_index((int)xf, w), x1 = clamp_index((int)xf + 1, w);
    int y0 = clamp_index((int)yf, h), y1 = clamp_index((int)yf + 1, h);
    float4 a = sp_mix(p[(u64)y0 * w + x0], p[(u64)y0 * w + x1], fx);
    float4 b = sp_mix(p[(u64)y1 * w + x0], p[(u64)y1 * w + x1], fx);
    return sp_mix(a, b, fy);
}

__device__ inline float4 sp_trilinear(const SpTex& t, float lod, float x, float y) {
    lod = clampf(lod, 0.0f, t.levels - 1.0f);
    int l = (int)lod;
    float f = lod - l;
    float4 a = sp_bilinear(t, l, x, y);
    if (f < 0.01f || l + 1 >= t.levels) return a;
    return sp_mix(a, sp_bilinear(t, l + 1, x, y), f);
}

// Catmull-Rom on level 0, for pictures drawn larger than they are.
__device__ inline float4 sp_bicubic(const SpTex& t, float x, float y) {
    float sx = x - 0.5f, sy = y - 0.5f, xf = floorf(sx), yf = floorf(sy);
    float fx = sx - xf, fy = sy - yf, wx[4], wy[4];
    wx[0] = fx * (-0.5f + fx * (1.0f - 0.5f * fx));
    wx[1] = 1.0f + fx * fx * (-2.5f + 1.5f * fx);
    wx[2] = fx * (0.5f + fx * (2.0f - 1.5f * fx));
    wx[3] = fx * fx * (-0.5f + 0.5f * fx);
    wy[0] = fy * (-0.5f + fy * (1.0f - 0.5f * fy));
    wy[1] = 1.0f + fy * fy * (-2.5f + 1.5f * fy);
    wy[2] = fy * (0.5f + fy * (2.0f - 1.5f * fy));
    wy[3] = fy * fy * (-0.5f + 0.5f * fy);
    float4 sum = sp4(0, 0, 0, 0);
    for (int j = 0; j < 4; j++) {
        int row = clamp_index((int)yf + j - 1, t.h);
        for (int i = 0; i < 4; i++)
            sum = sp_add(sum, sp_mul(t.data[(u64)row * t.w + clamp_index((int)xf + i - 1, t.w)], wx[i] * wy[j]));
    }
    return sp4(fmaxf(sum.x, 0), fmaxf(sum.y, 0), fmaxf(sum.z, 0), clamp01(sum.w));
}

// Filtered lookup for a pixel that covers the parallelogram (ax, ay), (bx, by) in texels: sharp cubic when the
// picture is enlarged; else trilinear lookups half a pixel apart across the shorter side and as many as it takes
// along the longer one (anisotropic). One lookup a pixel would be soft and would crawl as the picture moves.
__device__ float4 sp_filter(const SpTex& t, float x, float y, float ax, float ay, float bx, float by, float bias) {
    float la = sqrtf(ax * ax + ay * ay), lb = sqrtf(bx * bx + by * by);
    float major = fmaxf(la, lb), minor = fmaxf(fminf(la, lb), major / 16.0f);
    if (major <= 1.15f && bias <= 0.0f) return sp_bicubic(t, x, y);
    float mx = la > lb ? ax : bx, my = la > lb ? ay : by;
    float nx = la > lb ? bx : ax, ny = la > lb ? by : ay;
    float reach = fmaxf(minor * 0.5f, 1.0f);
    int n = (int)clampf(ceilf(major / reach), 1.0f, 32.0f);
    float lod = log2f(fmaxf(fmaxf(major / n, minor * 0.5f), 1.0f)) + bias;
    float4 sum = sp4(0, 0, 0, 0);
    for (int j = 0; j < 2; j++) {
        float s = j == 0 ? -0.25f : 0.25f;
        for (int i = 0; i < n; i++) {
            float k = (i + 0.5f) / n - 0.5f;
            sum = sp_add(sum, sp_trilinear(t, lod, x + mx * k + nx * s, y + my * k + ny * s));
        }
    }
    return sp_mul(sum, 0.5f / n);
}

// Signed distance to a rectangle of size w x h with corner radius r, at (x, y).
__device__ inline float sp_round_box(float x, float y, float w, float h, float r) {
    r = fminf(r, 0.5f * fminf(w, h));
    float qx = fabsf(x - 0.5f * w) - (0.5f * w - r), qy = fabsf(y - 0.5f * h) - (0.5f * h - r);
    float ox = fmaxf(qx, 0.0f), oy = fmaxf(qy, 0.0f);
    return sqrtf(ox * ox + oy * oy) + fminf(fmaxf(qx, qy), 0.0f) - r;
}

// The part of a pixel's footprint, `foot` texels wide and centred on x, that lies on [0, size]. A side seen
// almost edge-on is thinner than the pixel and covers only that much of it.
__device__ inline float sp_span(float x, float size, float foot) {
    foot = fmaxf(foot, 1e-6f);
    return clamp01((fminf(x + 0.5f * foot, size) - fmaxf(x - 0.5f * foot, 0.0f)) / foot);
}

// ---- textures ----------------------------------------------------------------------------------------------

// Copies a region of any layer source into level 0 of a texture. i0 kind, i1 encoding, i2 gamut, f0..f2 tint,
// i3/c: offset of the region in the source.
extern "C" __global__ void sp_load(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    Comp s = {};
    s.src = P->src;
    s.sw = P->sw;
    s.sh = P->sh;
    s.kind = P->i0;
    s.encoding = P->i1;
    s.gamut = P->i2;
    for (int k = 0; k < 3; k++) s.tint[k] = P->f[k];
    int sx = clamp_index(x + (int)P->f[3], s.sw), sy = clamp_index(y + (int)P->f[4], s.sh);
    float alpha;
    v3 c = comp_texel(s, sx, sy, alpha);
    ((float4*)P->dst)[(u64)y * P->w + x] = sp4(c.x * alpha, c.y * alpha, c.z * alpha, alpha);
}

extern "C" __global__ void sp_mip(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float4* s = (const float4*)P->src;
    // A box of two texels, three where an odd size leaves one over, so nothing is dropped or shifted.
    float fx = (float)P->sw / P->w, fy = (float)P->sh / P->h;
    float x0 = x * fx, x1 = x0 + fx, y0 = y * fy, y1 = y0 + fy;
    float4 sum = sp4(0, 0, 0, 0);
    float total = 0;
    for (int j = (int)y0; j < P->sh && j < y1; j++) {
        float wy = fminf(y1, j + 1.0f) - fmaxf(y0, (float)j);
        for (int i = (int)x0; i < P->sw && i < x1; i++) {
            float w = (fminf(x1, i + 1.0f) - fmaxf(x0, (float)i)) * wy;
            sum = sp_add(sum, sp_mul(s[(u64)j * P->sw + i], w));
            total += w;
        }
    }
    ((float4*)P->dst)[(u64)y * P->w + x] = sp_mul(sum, 1.0f / fmaxf(total, 1e-6f));
}

// ---- painter -----------------------------------------------------------------------------------------------

extern "C" __global__ void sp_clear(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < P->w && y < P->h) ((float4*)P->dst)[(u64)y * P->w + x] = sp4(0, 0, 0, 0);
}

__device__ inline void sp_over(float4* at, float4 top) { *at = sp_add(top, sp_mul(*at, 1.0f - top.w)); }

// A rounded rectangle on a texture. i0, i1: first texel of the box that runs. f0..f3 rectangle x, y, w, h,
// f4 radius, f5..f7 colour at the top, f8 alpha, f9..f11 colour at the bottom, f12 softness of the edge (a
// shadow or a glow), f13 width of a ring (0 fills).
extern "C" __global__ void sp_panel(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + P->i0, y = blockIdx.y * blockDim.y + threadIdx.y + P->i1;
    if (x < 0 || y < 0 || x >= P->w || y >= P->h) return;
    float u = x + 0.5f - P->f[0], v = y + 0.5f - P->f[1];
    float d = sp_round_box(u, v, P->f[2], P->f[3], P->f[4]);
    if (P->f[13] > 0) d = fabsf(d + 0.5f * P->f[13]) - 0.5f * P->f[13];
    float soft = fmaxf(P->f[12], 0.0f);
    float a = soft > 0 ? 1.0f - step(-soft, soft, d) : clamp01(0.5f - d);
    a *= P->f[8];
    if (a <= 0) return;
    v3 c = mix(load3(P->f + 5), load3(P->f + 9), clamp01(v / fmaxf(P->f[3], 1.0f)));
    sp_over((float4*)P->dst + (u64)y * P->w + x, sp4(c.x * a, c.y * a, c.z * a, a));
}

// A rasterised label on a texture. src: pairs of ink and shadow, sw x sh; i0, i1: where its corner goes.
extern "C" __global__ void sp_ink(const Img* P) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    int x = i + P->i0, y = j + P->i1;
    if (i >= P->sw || j >= P->sh || x < 0 || y < 0 || x >= P->w || y >= P->h) return;
    float a = ((const float*)P->src)[2 * ((u64)j * P->sw + i)] * P->f[3];
    if (a <= 0) return;
    sp_over((float4*)P->dst + (u64)y * P->w + x, sp4(P->f[0] * a, P->f[1] * a, P->f[2] * a, a));
}

// A texture placed on a texture. src: the mip chain, sw x sh with i2 levels. f0..f3 rectangle x, y, w, h,
// f4 corner radius, f5 opacity, f6..f9 window of the source (x, y, w, h in source texels).
extern "C" __global__ void sp_paste(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + P->i0, y = blockIdx.y * blockDim.y + threadIdx.y + P->i1;
    if (x < 0 || y < 0 || x >= P->w || y >= P->h) return;
    float u = x + 0.5f - P->f[0], v = y + 0.5f - P->f[1];
    float a = clamp01(0.5f - sp_round_box(u, v, P->f[2], P->f[3], P->f[4])) * P->f[5];
    if (a <= 0) return;
    SpTex t = {(const float4*)P->src, P->sw, P->sh, P->i2};
    float kx = P->f[8] / P->f[2], ky = P->f[9] / P->f[3];
    float4 c = sp_filter(t, P->f[6] + u * kx, P->f[7] + v * ky, kx, 0, 0, ky, 0);
    sp_over((float4*)P->dst + (u64)y * P->w + x, sp_mul(c, a));
}

// ---- four corners ------------------------------------------------------------------------------------------

// A texture drawn into four corners on the picture. f0..f8: the homography from pixels to the unit square,
// f9 opacity, f10 corner radius in texels, f11 mip bias; i0 blend (0 over, 1 add, 2 screen); i1, i3: first pixel;
// a: an optional matte, one float a pixel; src: the mip chain, sw x sh with i2 levels.
extern "C" __global__ void sp_quad(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + P->i1, y = blockIdx.y * blockDim.y + threadIdx.y + P->i3;
    if (x < 0 || y < 0 || x >= P->w || y >= P->h) return;
    const float* m = P->f;
    float px = x + 0.5f, py = y + 0.5f;
    float q = m[6] * px + m[7] * py + m[8];
    if (q <= 1e-9f) return;
    float u = (m[0] * px + m[1] * py + m[2]) / q, v = (m[3] * px + m[4] * py + m[5]) / q;
    SpTex t = {(const float4*)P->src, P->sw, P->sh, P->i2};
    // Derivatives of the texel position by one pixel across and down.
    float ax = (m[0] - u * m[6]) / q * t.w, ay = (m[3] - v * m[6]) / q * t.h;
    float bx = (m[1] - u * m[7]) / q * t.w, by = (m[4] - v * m[7]) / q * t.h;
    // Coverage from the distance to the border, measured in texels and turned into pixels along its gradient.
    float tx = u * t.w, ty = v * t.h;
    float d = sp_round_box(tx, ty, t.w, t.h, P->f[10]);
    float e = 0.25f;
    float gx = sp_round_box(tx + e, ty, t.w, t.h, P->f[10]) - d, gy = sp_round_box(tx, ty + e, t.w, t.h, P->f[10]) - d;
    float dx = (gx * ax + gy * ay) / e, dy = (gx * bx + gy * by) / e;
    float a = clamp01(0.5f - d / fmaxf(sqrtf(dx * dx + dy * dy), 1e-6f));
    a = fminf(a, sp_span(tx, t.w, sqrtf(ax * ax + bx * bx)) * sp_span(ty, t.h, sqrtf(ay * ay + by * by))) * P->f[9];
    u64 i = (u64)y * P->w + x;
    if (P->a) a *= ((const float*)P->a)[i];
    if (a <= 0) return;
    float4 c = sp_mul(sp_filter(t, tx, ty, ax, ay, bx, by, P->f[11]), a);
    v3 under = read3((const float*)P->dst, i), top = mk(c.x, c.y, c.z), out;
    if (P->i0 == 1) out = under + top;
    else if (P->i0 == 2) out = under + top - under * top;
    else out = under * (1.0f - c.w) + top;
    write3((float*)P->dst, i, out);
}

// ---- cards in space ----------------------------------------------------------------------------------------

// One card: 32 floats. 0..2 centre, 3..5 half width axis, 6..8 half height axis (down the picture), the same nine
// again at the close of the shutter at 9..17; 18 texture, 19 corner radius in texels, 20 opacity, 21 light on the
// face, 22 light on the back, 23 glow.
struct SpCard { float f[32]; };
// A texture in the list: address, width, height, levels.
struct SpRef { u64 data; int w, h, levels, pad; };
struct SpView { v3 eye, forward, right, up; float focal; };

__device__ inline SpView sp_view(const float* f, float s) {
    SpView v;
    v.eye = mix(load3(f), load3(f + 13), s);
    v.forward = unit(mix(load3(f + 3), load3(f + 16), s));
    v.right = unit(mix(load3(f + 6), load3(f + 19), s));
    v.up = unit(mix(load3(f + 9), load3(f + 22), s));
    v.focal = f[12] + (f[25] - f[12]) * s;
    return v;
}

__device__ inline v3 sp_cross(v3 a, v3 b) { return mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

// i0 cards, i1 samples in time, i2 tile size, i3 tiles across. a: cards, b: textures, c: tile lists (a start and
// an end per tile, then the card numbers). src: the two cameras, 26 floats. f0 aperture in scene units, f1 focus.
extern "C" __global__ void sp_cards(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const int* tiles = (const int*)P->c;
    int tile = (y / P->i2) * P->i3 + x / P->i2;
    int first = tiles[2 * tile], last = tiles[2 * tile + 1];
    if (first == last) return;
    const SpCard* cards = (const SpCard*)P->a;
    const SpRef* refs = (const SpRef*)P->b;
    u64 i = (u64)y * P->w + x;
    // Interleaved gradient noise spreads the time samples so that a fast card smears instead of repeating.
    float noise = fmodf(52.9829189f * fmodf(0.06711056f * x + 0.00583715f * y, 1.0f), 1.0f);
    int samples = P->i1;
    float4 total = sp4(0, 0, 0, 0);
    float px = x + 0.5f - 0.5f * P->w, py = 0.5f * P->h - (y + 0.5f);
    for (int s = 0; s < samples; s++) {
        float time = samples > 1 ? (s + noise) / samples : 0.0f;
        SpView view = sp_view((const float*)P->src, time);
        v3 ray = view.forward * view.focal + view.right * px + view.up * py;
        float depth[10];
        float4 colour[10];
        int count = 0;
        for (int k = first; k < last; k++) {
            const SpCard& card = cards[tiles[k]];
            v3 c = mix(load3(card.f), load3(card.f + 9), time);
            v3 u = mix(load3(card.f + 3), load3(card.f + 12), time);
            v3 w = mix(load3(card.f + 6), load3(card.f + 15), time);
            v3 normal = sp_cross(w, u);
            float facing = dot(ray, normal);
            // A ray that runs along the card sees nothing of it, and the numbers below would overflow.
            float slant = length(ray) * length(normal);
            if (fabsf(facing) <= 1e-5f * slant) continue;
            v3 to = c - view.eye;
            float reach = dot(to, normal) / facing;
            if (reach <= 0) continue;
            float z = reach * dot(ray, view.forward);
            if (z < 0.05f) continue;
            v3 at = ray * reach - to;
            float uu = dot(u, u), ww = dot(w, w);
            float a = dot(at, u) / uu, b = dot(at, w) / ww;
            const SpRef& ref = refs[(int)card.f[18]];
            SpTex t = {(const float4*)ref.data, ref.w, ref.h, ref.levels};
            // How far the hit moves, in texels, for one pixel across and one down. This is the slope at the hit:
            // the ray of the next pixel may already miss the plane altogether.
            float dab[4];
            for (int n = 0; n < 2; n++) {
                v3 step_by = n == 0 ? view.right : view.up * -1.0f;
                v3 moved = (step_by - ray * (dot(step_by, normal) / facing)) * reach;
                dab[2 * n] = dot(moved, u) / uu * 0.5f * t.w;
                dab[2 * n + 1] = dot(moved, w) / ww * 0.5f * t.h;
            }
            float tx = (a + 1.0f) * 0.5f * t.w, ty = (b + 1.0f) * 0.5f * t.h;
            float texel = sqrtf(0.5f * (dab[0] * dab[0] + dab[1] * dab[1] + dab[2] * dab[2] + dab[3] * dab[3]));
            // The circle of confusion of a thin lens, in pixels of the picture, then in texels of this card.
            float blur = P->f[0] > 0 ? P->f[0] * view.focal * fabsf(1.0f / P->f[1] - 1.0f / z) : 0.0f;
            float spread = fminf(blur * texel, 2.0f * fmaxf((float)t.w, (float)t.h));
            float wide = fmaxf(blur, 1.0f);
            float cover = sp_span(tx, t.w, wide * sqrtf(dab[0] * dab[0] + dab[2] * dab[2])) *
                          sp_span(ty, t.h, wide * sqrtf(dab[1] * dab[1] + dab[3] * dab[3]));
            if (cover <= 0.002f) continue;
            float d = sp_round_box(tx, ty, t.w, t.h, card.f[19]);
            cover = fminf(cover, clamp01(0.5f - d / fmaxf(wide * texel, 1e-6f))) * card.f[20];
            if (cover <= 0.002f) continue;
            float4 value;
            if (blur <= 1.5f) value = sp_filter(t, tx, ty, dab[0], dab[1], dab[2], dab[3], 0.0f);
            else {
                float lod = log2f(fmaxf(spread * 0.3f, fmaxf(texel, 1.0f)));
                value = sp_trilinear(t, lod, tx, ty);
                for (int n = 0; n < 12; n++) {
                    float angle = 2.39996f * n + 6.2831853f * noise, radius = 0.5f * spread * sqrtf((n + 0.5f) / 12.0f);
                    value = sp_add(value, sp_trilinear(t, lod, tx + radius * cosf(angle), ty + radius * sinf(angle)));
                }
                value = sp_mul(value, 1.0f / 13.0f);
            }
            // The two faces are lit differently; a little falloff with the angle shows the turn.
            float turn = fabsf(facing) / slant;
            float lit = (facing < 0 ? card.f[21] : card.f[22]) * (0.72f + 0.28f * turn);
            value = sp4(value.x * lit * cover + card.f[23] * value.x * cover, value.y * lit * cover + card.f[23] * value.y * cover,
                        value.z * lit * cover + card.f[23] * value.z * cover, value.w * cover);
            // Keep the nearest ten, front to back.
            if (count == 10 && z >= depth[9]) continue;
            int slot = count < 10 ? count++ : 9;
            while (slot > 0 && depth[slot - 1] > z) {
                depth[slot] = depth[slot - 1];
                colour[slot] = colour[slot - 1];
                slot--;
            }
            depth[slot] = z;
            colour[slot] = value;
        }
        float4 seen = sp4(0, 0, 0, 0);
        for (int k = 0; k < count && seen.w < 0.996f; k++) seen = sp_add(seen, sp_mul(colour[k], 1.0f - seen.w));
        total = sp_add(total, seen);
    }
    total = sp_mul(total, 1.0f / samples);
    v3 under = read3((const float*)P->dst, i);
    write3((float*)P->dst, i, under * (1.0f - total.w) + mk(total.x, total.y, total.z));
}
