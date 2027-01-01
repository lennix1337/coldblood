// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// A printed sheet lying on a table in the dark: archive pages, maps, drawings and photographs.

struct Paper {
    u64 color, depth, sheet, lattice, blurred;
    int w, h, tw, th;
    Camera cam;
    float aspect, lamp_x, lamp_y, light, warmth, focus;
};

__device__ inline v3 linear8(float r, float g, float b) {
    return mk(powf(r / 255.0f, 2.2f), powf(g / 255.0f, 2.2f), powf(b / 255.0f, 2.2f));
}

__device__ inline v3 texel(const unsigned char* t, int w, int x, int y) {
    const unsigned char* p = t + 3ull * ((u64)y * w + x);
    return mk(p[0], p[1], p[2]) * (1.0f / 255.0f);
}

// Bilinear sample at u, v in [0, 1]; pixel centres aligned, edges repeated.
__device__ inline v3 sheet_at(const Paper* P, float u, float v) {
    float x = clampf(u * P->tw - 0.5f, 0.0f, (float)(P->tw - 1)), y = clampf(v * P->th - 0.5f, 0.0f, (float)(P->th - 1));
    int x0 = (int)x, y0 = (int)y, x1 = min(x0 + 1, P->tw - 1), y1 = min(y0 + 1, P->th - 1);
    float fx = x - x0, fy = y - y0;
    const unsigned char* t = (const unsigned char*)P->sheet;
    return mix(mix(texel(t, P->tw, x0, y0), texel(t, P->tw, x1, y0), fx), mix(texel(t, P->tw, x0, y1), texel(t, P->tw, x1, y1), fx), fy);
}

// Colour of the sheet or the table under each pixel; `depth` receives the distance, for the focus pass.
extern "C" __global__ void paper_sheet(const Paper* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float* lattice = (const float*)P->lattice;
    v3 d = ray(P->cam, x, y, P->w, P->h);
    v3 o = load3(P->cam.eye);
    float dist = fmaxf(-o.z / d.z, 0.0f);
    v3 p = o + d * dist;
    float u = p.x + 0.5f, v = 0.5f - p.y / P->aspect;
    float edge = fminf(fminf(u, 1.0f - u), fminf(v, 1.0f - v) * P->aspect);
    v3 col;
    if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f && d.z < 0.0f) {
        v3 s = sheet_at(P, u, v);
        v3 paper = mk(powf(s.x, 2.2f), powf(s.y, 2.2f), powf(s.z, 2.2f));
        float grain = 0.9f + 0.2f * fbm(lattice, u * 420.0f, v * 420.0f * P->aspect, 3);
        float stain = 0.8f + 0.4f * fbm(lattice, u * 6.0f, v * 6.0f, 4);
        v3 aged = mix(linear8(236, 232, 220), linear8(232, 212, 176), P->warmth);
        col = paper * aged * (grain * stain) * (0.82f + 0.18f * step(0.0f, 0.02f, edge));
    } else {
        float plank = fbm(lattice, p.x * 3.0f, p.y * 46.0f, 4);
        col = linear8(36, 22, 14) * (0.35f + plank) * (1.0f - 0.7f * step(-0.03f, 0.0f, edge));
    }
    float r2 = sq(p.x - P->lamp_x) + sq(p.y - P->lamp_y);
    v3 lamp = linear8(255, 214, 172) * (P->light / (1.0f + r2 / 0.055f));
    col = col * (lamp + linear8(52, 70, 104) * 0.12f);
    u64 i = (u64)y * P->w + x;
    write3((float*)P->color, i, col);
    ((float*)P->depth)[i] = dist;
}

// Depth of field: pixels away from the focus distance take the blurred image. Then the sheet is behind everything.
extern "C" __global__ void paper_focus(const Paper* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    u64 i = (u64)y * P->w + x;
    float* color = (float*)P->color;
    float* depth = (float*)P->depth;
    float k = step(0.03f, 0.22f, fabsf(depth[i] - P->focus) / P->focus);
    write3(color, i, mix(read3(color, i), read3((const float*)P->blurred, i), k));
    depth[i] = 1e9f;
}
