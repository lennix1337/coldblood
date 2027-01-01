// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// A picture put on a filmed screen. On a green screen the footage is unmixed into the screen's colour and the rest
// (reflections on the glass, fingers, hair, motion blur), and only the screen's share is replaced.

__device__ inline v3 tk_bytes(const unsigned char* p, int w, int h, float x, float y) {
    float cx = clampf(x - 0.5f, 0.0f, w - 1.001f), cy = clampf(y - 0.5f, 0.0f, h - 1.001f);
    int x0 = (int)cx, y0 = (int)cy;
    float fx = cx - x0, fy = cy - y0;
    const unsigned char* a = p + 3 * ((u64)y0 * w + x0);
    const unsigned char* b = a + 3 * w;
    v3 top = mix(mk(a[0], a[1], a[2]), mk(a[3], a[4], a[5]), fx);
    v3 low = mix(mk(b[0], b[1], b[2]), mk(b[3], b[4], b[5]), fx);
    return mix(top, low, fy) * (1.0f / 255.0f);
}

// f (the block at c): 0 mode, 1..3 screen colour, 4 grain, 5 edge width, 6 corner radius in texels, 7 opacity,
// 8 seed, 9 shutter samples, 10 glass, 11 brightness; 16..24 reference map; 32.. nine numbers per sample.
// src: the picture, sw x sh with i2 levels; a: the footage; b: the reference frame; i1, i3: first pixel.
extern "C" __global__ void tk_insert(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x + P->i1, y = blockIdx.y * blockDim.y + threadIdx.y + P->i3;
    if (x < 0 || y < 0 || x >= P->w || y >= P->h) return;
    const float* f = (const float*)P->c;
    const unsigned char* footage = (const unsigned char*)P->a;
    SpTex t = {(const float4*)P->src, P->sw, P->sh, P->i2};
    u64 i = (u64)y * P->w + x;
    float px = x + 0.5f, py = y + 0.5f;
    int samples = (int)f[9];
    float edge = fmaxf(f[5], 0.8f);
    float4 sum = sp4(0, 0, 0, 0);
    float shape = 0.0f, near = 0.0f, reach = 1e9f;
    float uu = 0.0f, vv = 0.0f;
    for (int k = 0; k < samples; k++) {
        const float* m = f + 32 + 9 * k;
        float q = m[6] * px + m[7] * py + m[8];
        if (q <= 1e-9f) continue;
        float u = (m[0] * px + m[1] * py + m[2]) / q, v = (m[3] * px + m[4] * py + m[5]) / q;
        float tx = u * t.w, ty = v * t.h;
        float ax = (m[0] - u * m[6]) / q * t.w, ay = (m[3] - v * m[6]) / q * t.h;
        float bx = (m[1] - u * m[7]) / q * t.w, by = (m[4] - v * m[7]) / q * t.h;
        float d = sp_round_box(tx, ty, t.w, t.h, f[6]);
        float texel = fmaxf(sqrtf(0.5f * (ax * ax + ay * ay + bx * bx + by * by)), 1e-6f);
        float dp = d / texel;  // distance from the screen's border in picture pixels
        reach = fminf(reach, dp);
        if (dp > 8.0f) continue;
        shape += clamp01(0.5f - dp / fmaxf(edge * 0.7f, 1.0f));
        near += clamp01((3.5f - dp) * 0.7f);
        float4 c = sp_filter(t, clampf(tx, 0.5f, t.w - 0.5f), clampf(ty, 0.5f, t.h - 0.5f), ax, ay, bx, by,
                             log2f(fmaxf(edge * 0.8f, 1.0f)) * 0.5f);
        sum = sp_add(sum, c);
        uu += u;
        vv += v;
    }
    shape /= samples;
    near /= samples;
    if (reach > 14.0f) return;
    // The picture as the film encodes it.
    v3 insert = splat3(0);
    if (sum.w > 1e-4f) insert = mk(sum.x, sum.y, sum.z) * (1.0f / sum.w);
    insert = comp_encode(insert * f[11]);
    const unsigned char* raw = footage + 3 * i;
    v3 seen = mk(raw[0], raw[1], raw[2]) * (1.0f / 255.0f);
    float grain = 0.0f;
    if (f[4] > 0) {
        u32 s = (u32)x * 1973u + (u32)y * 9277u + (u32)f[8] * 26699u + 1u;
        s = s * 747796405u + 2891336453u;
        s = ((s >> ((s >> 28) + 4u)) ^ s) * 277803737u;
        s = (s >> 22) ^ s;
        u32 s2 = s * 747796405u + 2891336453u;
        s2 = ((s2 >> ((s2 >> 28) + 4u)) ^ s2) * 277803737u;
        s2 = (s2 >> 22) ^ s2;
        // Two uniforms make a triangle, whose standard deviation is a sixth of the square root of six.
        grain = (s * 2.3283064e-10f + s2 * 2.3283064e-10f - 1.0f) * 2.449f * f[4] / 255.0f;
    }
    v3 out;
    float alpha;
    if (f[0] == 0.0f) {
        v3 key = mk(f[1], f[2], f[3]) * (1.0f / 255.0f);
        float full = fmaxf(key.y - fmaxf(key.x, key.z), 0.05f);
        float part = (seen.y - fmaxf(seen.x, seen.z)) / full;
        alpha = clamp01((part - 0.07f) / 0.86f) * near;
        v3 rest = seen - key * alpha;
        rest = mk(fmaxf(rest.x, 0.0f), fmaxf(rest.y, 0.0f), fmaxf(rest.z, 0.0f));
        // Where the screen is all but bare, what is left is light on the glass: its tint is the colour loss of the
        // footage's compression, which would show as a pink rim.
        rest = mix(rest, splat3(dot(rest, mk(0.3f, 0.59f, 0.11f))), step(0.65f, 0.9f, alpha));
        // Green light spilt on what is around the screen and in front of it.
        float spill = clamp01((5.0f - reach) / 4.0f);
        float limit = fmaxf(rest.x, rest.z) * 1.05f + 0.01f;
        float removed = fmaxf(rest.y - limit, 0.0f) * fmaxf(spill, alpha);
        rest.y -= removed;
        float a = alpha * f[7];
        if (a <= 0.001f && removed <= 0.002f) return;
        v3 shown = insert + splat3(grain);
        // The glass reflects on top of what the screen shows; with glass 0 only what is in front stays.
        float keep = 1.0f - alpha * (1.0f - f[10]);
        out = rest * keep + shown * alpha;
        out = mix(seen - mk(0, removed, 0), out, f[7]);
    } else {
        if (shape <= 0.0f) return;
        // Where the footage differs from the clean frame of the same point, something is in front.
        const unsigned char* clean = (const unsigned char*)P->b;
        float u = uu / samples, v = vv / samples;
        const float* m = f + 16;
        const float* back = f + 32 + 9 * (samples / 2);
        v3 difference = splat3(0), light = splat3(0), wanted = splat3(0);
        for (int dy = -2; dy <= 2; dy++)
            for (int dx = -2; dx <= 2; dx++) {
                float sx = px + dx * 1.5f, sy = py + dy * 1.5f;
                float q = back[6] * sx + back[7] * sy + back[8];
                float au = (back[0] * sx + back[1] * sy + back[2]) / q, av = (back[3] * sx + back[4] * sy + back[5]) / q;
                float r = m[6] * au + m[7] * av + m[8];
                v3 was = tk_bytes(clean, P->w, P->h, (m[0] * au + m[1] * av + m[2]) / r, (m[3] * au + m[4] * av + m[5]) / r);
                v3 is = tk_bytes(footage, P->w, P->h, sx, sy);
                v3 d = is - was;
                difference = difference + mk(fabsf(d.x), fabsf(d.y), fabsf(d.z));
                light = light + d;
                wanted = wanted + was;
            }
        difference = difference * (1.0f / 25.0f);
        light = light * (1.0f / 25.0f);
        // A change of light on the whole surface is not an occluder: compare after removing it in part.
        float off = fmaxf(difference.x, fmaxf(difference.y, difference.z));
        float covered = step(0.09f, 0.2f, off);
        alpha = shape * (1.0f - covered);
        float a = alpha * f[7];
        if (a <= 0.001f) return;
        float shade = clampf((dot(light, mk(0.33f, 0.33f, 0.33f)) + dot(wanted * (1.0f / 25.0f), mk(0.33f, 0.33f, 0.33f)))
                             / fmaxf(dot(wanted * (1.0f / 25.0f), mk(0.33f, 0.33f, 0.33f)), 0.08f), 0.7f, 1.2f);
        float glare = fmaxf(fminf(light.x, fminf(light.y, light.z)), 0.0f) * f[10];
        v3 shown = insert * shade + splat3(glare + grain);
        out = mix(seen, shown, a);
    }
    out = mk(clamp01(out.x), clamp01(out.y), clamp01(out.z));
    write3((float*)P->dst, i, comp_decode(out, false));
}

// A separable Gaussian: radius f0 is two standard deviations; i0 is the direction.
extern "C" __global__ void tk_defocus(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float* src = (const float*)P->src;
    float sigma = fmaxf(P->f[0] * 0.5f, 0.15f);
    // Wide blurs skip pixels, each step read between two of them.
    float stride = fmaxf(sigma / 12.0f, 1.0f);
    int reach = (int)ceilf(2.8f * sigma / stride);
    v3 sum = splat3(0);
    float total = 0.0f;
    for (int k = -reach; k <= reach; k++) {
        float at = k * stride;
        float w = expf(-0.5f * at * at / (sigma * sigma));
        float p = (P->i0 == 0 ? x : y) + at;
        int top = (P->i0 == 0 ? P->w : P->h) - 1;
        p = clampf(p, 0.0f, (float)top);
        int a = (int)p, b = a < top ? a + 1 : a;
        float t = p - a;
        u64 ia = P->i0 == 0 ? (u64)y * P->w + a : (u64)a * P->w + x;
        u64 ib = P->i0 == 0 ? (u64)y * P->w + b : (u64)b * P->w + x;
        v3 va = mk(src[3 * ia], src[3 * ia + 1], src[3 * ia + 2]);
        v3 vb = mk(src[3 * ib], src[3 * ib + 1], src[3 * ib + 2]);
        sum = sum + mix(va, vb, t) * w;
        total += w;
    }
    write3((float*)P->dst, (u64)y * P->w + x, sum * (1.0f / total));
}
