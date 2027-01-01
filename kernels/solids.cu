// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Close-up objects the height field cannot show, as distance fields: log cabins and grave crosses. Each is ray-marched only inside its own box and composited over the picture by depth.
// Object coordinates: x right, y up, z forward (the front of a cabin, the face of a person).

#define SOLID_CABIN 0
#define SOLID_CROSS 1
#define NO_HIT 1e30f

#define M_LOG 0
#define M_CLAY 1
#define M_PANE 2
#define M_FRAME 3
#define M_SNOW 4
#define M_PLANK 5
#define M_ROOF 6
#define M_ICE 7
#define M_STONE 8
#define M_WOOD 9

#define WINDOW_HEIGHT 1.75f
#define ROOF_RISE 2.8f

struct SolidParams {
    u64 color, depth, dist, lattice, volume;
    int w, h, x0, y0, x1, y1;
    int kind, nx, ny, nz;
    float t, yaw;
    Camera cam;
    float origin[3], lo[3], hi[3];
    float data[64];
    // Stage: what lights the object.
    float sun[3], sun_color[3], sky[3], ground[3];
    float snow;
    // Air between the object and the camera, the same sum as the landscape's.
    float fog[3], fog_density, fog_falloff, fog_sun[3], fog_sun_color[3];
};

__device__ inline float wrapf(float a, float b) { return a - floorf(a / b) * b; }
__device__ inline bool even(float i) { return wrapf(i, 2.0f) == 0.0f; }

__device__ inline float box(float x, float y, float z, float hx, float hy, float hz) {
    float qx = fabsf(x) - hx, qy = fabsf(y) - hy, qz = fabsf(z) - hz;
    float out = sqrtf(sq(fmaxf(qx, 0.0f)) + sq(fmaxf(qy, 0.0f)) + sq(fmaxf(qz, 0.0f)));
    return out + fminf(fmaxf(qx, fmaxf(qy, qz)), 0.0f);
}

// The factor magnifies any error, so the argument is rounded after each operation (a fused
// multiply-add moves it by one ulp) and the sine is the double one (fast math makes sinf coarse).
__device__ inline float hash01(float i) {
    float v = (float)sin((double)__fadd_rn(__fmul_rn(i, 91.7f), 13.1f)) * 4375.85f;
    return v - floorf(v);
}

struct Parts {
    int n;
    float d[12];
    int id[12];
    __device__ inline void add(float distance, int material) {
        d[n] = distance;
        id[n] = material;
        n++;
    }
    __device__ inline float least() const {
        float best = d[0];
        for (int i = 1; i < n; i++) best = fminf(best, d[i]);
        return best;
    }
    __device__ inline int material() const {
        int best = 0;
        for (int i = 1; i < n; i++)
            if (d[i] < d[best]) best = i;
        return id[best];
    }
};

// ---------------------------------------------------------------- log cabin
// data: width, depth, wall height, seed, window glow, snow.

__device__ void cabin_parts(const float* lat, const float* a_, v3 q, Parts& out) {
    float x = q.x, y = q.y, z = q.z;
    float w = a_[0], d = a_[1], wall = a_[2], seed = a_[3], snow_on = a_[5];
    float hw = w / 2.0f, hd = d / 2.0f;
    bool long_x = w >= d;
    float u = long_x ? x : z, v = long_x ? z : x;
    float L = fmaxf(w, d) / 2.0f, S = fminf(w, d) / 2.0f;
    float ridge = wall + ROOF_RISE * (1.0f - fabsf(v) / S);
    const float course = 0.36f;

    float i = floorf(y / course);
    float yc = y - (i + 0.5f) * course;
    float r = 0.175f + 0.022f * hash01(i + seed) + 0.016f * noise(lat, x * 2.3f + seed, i * 7.1f);
    float ex = hw + 0.34f * (even(i) ? 1.0f : 0.0f);
    float front = fmaxf(sqrtf(sq(fabsf(z) - (hd - 0.18f)) + yc * yc) - r, fabsf(x) - ex);
    float j = floorf(y / course + 0.5f);
    float yj = y - j * course;
    float rj = 0.175f + 0.022f * hash01(j + 31.0f + seed) + 0.016f * noise(lat, z * 2.3f + seed, j * 5.3f);
    float ez = hd + 0.34f * (even(j) ? 1.0f : 0.0f);
    float side = fmaxf(sqrtf(sq(fabsf(x) - (hw - 0.18f)) + yj * yj) - rj, fabsf(z) - ez);
    front = fmaxf(front, fmaxf(y - (long_x ? wall : ridge - 0.1f), -y - 0.7f));
    side = fmaxf(side, fmaxf(y - (long_x ? ridge - 0.1f : wall), -y - 0.7f));
    float logs = fminf(front, side);
    float inner = fmaxf(fmaxf(fabsf(x) - (hw - 0.25f), fabsf(z) - (hd - 0.25f)), fmaxf(y - (ridge - 0.2f), -y - 0.7f));

    float holes = 1e3f, panes = 1e3f, frames = 1e3f, sills = 1e3f, ledges = 1e3f, shutters = 1e3f;
    for (int k = 0; k < 4; k++) {
        bool is_front = k < 2;
        float centre = (k % 2 == 0 ? -0.22f : 0.24f) * (is_front ? w : d);
        float a = (is_front ? x : z) - centre;
        float n = is_front ? z - hd : x - hw;
        float b = y - WINDOW_HEIGHT;
        holes = fminf(holes, box(a, b, n + 0.18f, 0.46f, 0.52f, 0.5f));
        panes = fminf(panes, box(a, b, n + 0.13f, 0.48f, 0.54f, 0.02f));
        float frame = fmaxf(box(a, b, n - 0.0f, 0.57f, 0.63f, 0.07f), -box(a, b, n, 0.43f, 0.49f, 0.5f));
        float bars = fminf(box(a, b, n + 0.09f, 0.027f, 0.5f, 0.022f), box(a, b, n + 0.09f, 0.45f, 0.027f, 0.022f));
        frames = fminf(frames, fminf(frame, bars));
        sills = fminf(sills, box(a, b + 0.66f, n - 0.06f, 0.64f, 0.045f, 0.14f));
        ledges = fminf(ledges, box(a, b + 0.585f, n - 0.07f, 0.54f, 0.02f, 0.1f) - 0.04f -
                                   (noise(lat, a * 9.0f + seed, n * 9.0f) - 0.5f) * 0.045f);
        shutters = fminf(shutters, box(fabsf(a) - 0.82f, b, n - 0.05f, 0.2f, 0.6f, 0.035f) - 0.005f);
    }

    float door_x = 0.012f * w;
    holes = fminf(holes, box(x - door_x, y - 0.95f, z - hd + 0.15f, 0.46f, 0.97f, 0.45f));
    float door = box(x - door_x, y - 0.95f, z - hd + 0.2f, 0.47f, 0.98f, 0.04f);
    float door_frame = fmaxf(box(x - door_x, y - 1.0f, z - hd - 0.01f, 0.6f, 1.1f, 0.07f),
                             -box(x - door_x, y - 0.93f, z - hd, 0.45f, 0.97f, 0.5f));
    logs = fmaxf(logs, -holes);
    inner = fmaxf(inner, -holes);
    frames = fminf(frames, door_frame);

    // Roof: two boards from the ridge to the overhanging eaves, in the (|v|, y) cross section.
    float av = fabsf(v), yy = y - wall;
    float ev = S + 0.55f, ey = -ROOF_RISE * 0.55f / S;
    float len = sqrtf(ev * ev + sq(ey - ROOF_RISE));
    float dv = ev / len, dy = (ey - ROOF_RISE) / len;
    float pv = av - ev / 2.0f, py = yy - (ROOF_RISE + ey) / 2.0f;
    float along = pv * dv + py * dy, across = -pv * dy + py * dv;
    float gable = fabsf(u) - (L + 0.5f);
    float roof = fmaxf(box(along, across, 0.0f, len / 2.0f, 0.075f, 1.0f), gable);
    float bumps = fbm(lat, u * 1.9f + seed, along * 2.3f, 3) - 0.5f;
    // Snow lies unevenly: heaps and thin patches over the roof, a ragged edge at the eaves.
    float heaps = clampf((fbm(lat, u * 0.55f + seed * 1.7f, along * 0.8f + (v > 0.0f ? 9.0f : 0.0f), 2) - 0.5f) * 1.8f, -0.35f, 0.35f);
    float lip = along - (len / 2.0f - 0.06f) - heaps * 0.7f;
    float cover = box(along + 0.03f, across - 0.2f - bumps * 0.05f - heaps * 0.5f, 0.0f, len / 2.0f + 0.05f, 0.075f, 1.0f) - 0.055f;
    cover = fmaxf(cover, fmaxf(fabsf(u) - (L + 0.45f), lip)) * 0.6f;
    float crest = sqrtf(av * av + sq(yy - ROOF_RISE - 0.2f)) - 0.19f - bumps * 0.08f;
    cover = fminf(cover, fmaxf(crest, fabsf(u) - (L + 0.45f)));
    if (snow_on <= 0.0f) cover = 1e3f;

    float cell = floorf(u / 0.17f);
    float du = u - (cell + 0.5f) * 0.17f;
    float h = hash01(cell + seed);
    float hang = 0.07f + 0.45f * h * h * h;
    float drop = clamp01((ey - yy - 0.05f) / hang);
    float icicle = sqrtf(du * du + sq(av - ev + 0.05f)) - 0.03f * (1.0f - drop);
    icicle = fmaxf(icicle, fmaxf(yy - ey + 0.05f, ey - 0.05f - hang - yy));
    icicle = fmaxf(icicle, gable + 0.08f) * 0.8f;
    icicle = fmaxf(icicle, hash01(__fadd_rn(__fmul_rn(cell, 3.7f), seed)) > 0.52f ? 1e3f : -1e3f);
    if (snow_on <= 0.0f) icicle = 1e3f;

    float cu = u + L - 1.0f, cv = v + S * 0.45f;
    float top = wall + ROOF_RISE + 0.7f;
    float stones = noise(lat, cu * 3.4f + cv * 3.4f, y * 4.2f) * 0.07f;
    float chimney = box(cu, y - (wall + top) / 2.0f, cv, 0.38f, (top - wall) / 2.0f, 0.38f) - stones;
    float cap = box(cu, y - top - 0.1f, cv, 0.36f, 0.05f, 0.36f) - 0.09f - bumps * 0.05f;

    float lump = (fbm(lat, x * 1.7f, z * 1.7f, 4) - 0.5f) * 0.55f;
    float bank_z = sqrtf(sq(fabsf(z) - hd - 0.12f) + sq(y + 0.45f) * 1.3f) - 0.55f - lump;
    float bank_x = sqrtf(sq(fabsf(x) - hw - 0.12f) + sq(y + 0.45f) * 1.3f) - 0.55f - lump;
    float drift = fminf(fmaxf(bank_z, fabsf(x) - hw - 0.4f), fmaxf(bank_x, fabsf(z) - hd - 0.4f));
    if (snow_on <= 0.0f) drift = 1e3f;

    float snow = fminf(fminf(cover, drift * 0.8f), fminf(ledges, cap));
    float planks = fminf(door, shutters);
    out.add(logs, M_LOG);
    out.add(inner, M_CLAY);
    out.add(panes, M_PANE);
    out.add(fminf(frames, sills), M_FRAME);
    out.add(snow, M_SNOW);
    out.add(planks, M_PLANK);
    out.add(roof, M_ROOF);
    out.add(icicle, M_ICE);
    out.add(chimney, M_STONE);
}

__device__ void cabin_paint(const float* lat, const float* a_, v3 q, int mat, float t, v3& albedo, v3& emit) {
    float x = q.x, y = q.y, z = q.z;
    float w = a_[0], d = a_[1], seed = a_[3], glow_level = a_[4];
    float hw = w / 2.0f, hd = d / 2.0f;
    float along = fabsf(fabsf(z) - hd) < fabsf(fabsf(x) - hw) ? x : z;
    float course = floorf(y / 0.36f);
    float grain = noise(lat, along * 1.3f + course * 7.3f, y * 38.0f) * 0.55f + noise(lat, along * 9.0f + course, y * 75.0f) * 0.45f;
    emit = splat3(0.0f);
    albedo = splat3(0.0f);
    if (mat == M_LOG) {
        float bark = fbm(lat, along * 3.1f + course * 3.0f, y * 9.0f, 3);
        albedo = rgb(92, 66, 46) * (0.55f + 0.9f * grain) * (0.7f + 0.6f * bark);
        bool end = fabsf(z) > hd + 0.02f || fabsf(x) > hw + 0.02f;
        if (end && (fabsf(x) > hw + 0.3f || fabsf(z) > hd + 0.3f)) {
            float ring = 0.75f + 0.25f * sinf(sqrtf(sq(fabsf(z) - hd + 0.18f) + sq(wrapf(y, 0.36f) - 0.18f)) * 150.0f);
            albedo = rgb(112, 82, 56) * ring;
        }
    } else if (mat == M_CLAY) {
        albedo = rgb(104, 88, 70) * (0.7f + 0.6f * noise(lat, along * 9.0f, y * 9.0f));
    } else if (mat == M_FRAME) {
        albedo = rgb(62, 42, 28) * (0.7f + 0.6f * grain);
    } else if (mat == M_SNOW) {
        albedo = rgb(232, 238, 248) * (0.93f + 0.07f * noise(lat, x * 7.0f, z * 7.0f));
    } else if (mat == M_PLANK || mat == M_ROOF) {
        float board = 0.65f + 0.7f * noise(lat, (x + z) * 14.0f, y * 0.7f) - (wrapf((x + z) * 4.6f, 1.0f) < 0.06f ? 0.3f : 0.0f);
        albedo = (mat == M_PLANK ? rgb(84, 56, 36) : rgb(60, 46, 36)) * board;
    } else if (mat == M_ICE) {
        albedo = rgb(190, 214, 236);
    } else if (mat == M_STONE) {
        albedo = rgb(100, 96, 92) * (0.45f + 1.1f * noise(lat, (x + z) * 3.4f, y * 4.2f));
    } else if (mat == M_PANE) {
        albedo = rgb(30, 30, 34);
        bool front = fabsf(z - hd) < fabsf(x - hw);
        for (int k = 0; k < 4; k++) {
            bool is_front = k < 2;
            float centre = (k % 2 == 0 ? -0.22f : 0.24f) * (is_front ? w : d);
            float a = (is_front ? x : z) - centre;
            if (!(front == is_front && fabsf(a) < 0.55f)) continue;
            float b = y - WINDOW_HEIGHT;
            float flicker = 0.86f + 0.14f * sinf(t * 9.0f + seed + k) * sinf(t * 5.3f + k * 2);
            float flame = expf(-(sq(a + 0.14f) + sq(b + 0.2f)) * 6.0f);
            float room = 0.55f + 0.9f * fbm(lat, a * 4.0f + k * 3 + seed, b * 4.0f, 3);
            v3 glow = rgb(255, 146, 52) * (0.05f + glow_level * flicker * (0.75f + 1.9f * flame) * room);
            float edge = fmaxf(fabsf(fabsf(a) - 0.2f) / 0.2f, fabsf(fabsf(b) - 0.24f) / 0.24f);
            float rime = step(1.0f, 1.45f, edge + fbm(lat, a * 19.0f + k, b * 19.0f, 4) * 0.9f - 0.12f);
            emit = glow * (1.0f - 0.72f * rime) + rgb(150, 172, 204) * 0.22f * rime;
        }
    }
}

// ---------------------------------------------------------------- grave cross
// Two squared timbers that lean a little, snow on top of them and heaped at the foot. data: lean.

__device__ void cross_parts(const float* lat, const float* a_, v3 q, Parts& out) {
    float lean = a_[0];
    float y = q.y, z = q.z;
    float x = q.x - lean * y / 1.55f;
    float tilt = y - 1.12f - x * lean * 0.5f;
    float post = box(x, y - 0.65f, z, 0.06f, 0.9f, 0.06f) - 0.008f;
    float bar = box(x, tilt, z - 0.02f, 0.44f, 0.055f, 0.055f) - 0.008f;
    float lumps = (noise(lat, x * 11.0f + lean * 90.0f, z * 11.0f) - 0.5f) * 0.03f;
    float cap = fminf(box(x, tilt - 0.082f, z - 0.02f, 0.41f, 0.006f, 0.035f), box(x, y - 1.58f, z, 0.035f, 0.012f, 0.035f)) - 0.026f;
    float heap = sqrtf(x * x + z * z * 1.4f + sq((y + 0.12f) * 2.4f)) * 0.8f - 0.34f;
    float snow = fminf(cap + lumps, heap * 0.5f + lumps * 1.6f);
    out.add(fminf(post, bar), M_WOOD);
    out.add(snow, M_SNOW);
}

__device__ void cross_paint(const float* lat, v3 q, int mat, v3& albedo, v3& emit) {
    float grain = 0.6f + 0.8f * noise(lat, (q.x + q.z) * 55.0f, q.y * 5.0f + q.x * 9.0f);
    albedo = mat == M_WOOD ? rgb(78, 58, 42) * grain : rgb(232, 238, 248);
    emit = splat3(0.0f);
}

// ---------------------------------------------------------------- shared

__device__ inline v3 solid_local(const SolidParams& S, v3 p) {
    v3 q = p - load3(S.origin);
    if (S.yaw != 0.0f) {
        float c = cosf(S.yaw), s = sinf(S.yaw);
        q = mk(q.x * c - q.z * s, q.y, q.x * s + q.z * c);
    }
    return q;
}

__device__ void solid_parts(const SolidParams& S, v3 q, Parts& out) {
    out.n = 0;
    const float* lat = (const float*)S.lattice;
    if (S.kind == SOLID_CABIN) cabin_parts(lat, S.data, q, out);
    else cross_parts(lat, S.data, q, out);
}

__device__ float solid_sdf(const SolidParams& S, v3 p) {
    Parts parts;
    solid_parts(S, solid_local(S, p), parts);
    return parts.least();
}

// Distance for the march, the shadows and the occlusion: read from the baked grid when there is one.
__device__ float solid_fast(const SolidParams& S, v3 p) {
    if (!S.volume) return solid_sdf(S, p);
    v3 q = solid_local(S, p);
    v3 lo = load3(S.lo), hi = load3(S.hi);
    float ix = clampf((q.x - lo.x) / (hi.x - lo.x), 0.0f, 1.0f) * (S.nx - 1);
    float iy = clampf((q.y - lo.y) / (hi.y - lo.y), 0.0f, 1.0f) * (S.ny - 1);
    float iz = clampf((q.z - lo.z) / (hi.z - lo.z), 0.0f, 1.0f) * (S.nz - 1);
    int x0 = min((int)ix, S.nx - 2), y0 = min((int)iy, S.ny - 2), z0 = min((int)iz, S.nz - 2);
    float fx = ix - x0, fy = iy - y0, fz = iz - z0;
    const float* g = (const float*)S.volume + ((u64)z0 * S.ny + y0) * S.nx + x0;
    u64 row = S.nx, slab = (u64)S.nx * S.ny;
    float a = g[0] * (1.0f - fx) + g[1] * fx;
    float b = g[row] * (1.0f - fx) + g[row + 1] * fx;
    float c = g[slab] * (1.0f - fx) + g[slab + 1] * fx;
    float d = g[slab + row] * (1.0f - fx) + g[slab + row + 1] * fx;
    float inside = (a * (1.0f - fy) + b * fy) * (1.0f - fz) + (c * (1.0f - fy) + d * fy) * fz;
    v3 out = mk(q.x - clampf(q.x, lo.x, hi.x), q.y - clampf(q.y, lo.y, hi.y), q.z - clampf(q.z, lo.z, hi.z));
    float outside = length(out);
    // Outside the grid the object is at least as far as its box, and never a hit on the box itself.
    return outside > 0.0f ? fmaxf(outside, inside - outside) : inside;
}

// Hit distance of the ray through (px + dx, py + dy), or NO_HIT.
__device__ float solid_trace_ray(const SolidParams& S, int px, int py, float dx, float dy, v3& d) {
    float x = (px + dx) - S.w / 2.0f;
    float y = S.h / 2.0f - (py + dy);
    d = unit(load3(S.cam.forward) * S.cam.focal + load3(S.cam.right) * x + load3(S.cam.up) * y);
    v3 o = load3(S.cam.eye);
    v3 inv = mk(1.0f / (fabsf(d.x) < 1e-6f ? 1e-6f : d.x), 1.0f / (fabsf(d.y) < 1e-6f ? 1e-6f : d.y),
                1.0f / (fabsf(d.z) < 1e-6f ? 1e-6f : d.z));
    // World box of the turned object.
    v3 lo = load3(S.lo), hi = load3(S.hi);
    float c = cosf(S.yaw), s = sinf(S.yaw);
    v3 wlo = splat3(1e30f), whi = splat3(-1e30f);
    for (int k = 0; k < 8; k++) {
        v3 v = mk(k & 1 ? hi.x : lo.x, k & 2 ? hi.y : lo.y, k & 4 ? hi.z : lo.z);
        v3 world = mk(v.x * c + v.z * s, v.y, -v.x * s + v.z * c) + load3(S.origin);
        wlo = mk(fminf(wlo.x, world.x), fminf(wlo.y, world.y), fminf(wlo.z, world.z));
        whi = mk(fmaxf(whi.x, world.x), fmaxf(whi.y, world.y), fmaxf(whi.z, world.z));
    }
    v3 a = (wlo - o) * inv, b = (whi - o) * inv;
    float enter = fmaxf(fmaxf(fmaxf(fminf(a.x, b.x), fminf(a.y, b.y)), fminf(a.z, b.z)), 0.05f);
    float leave = fminf(fminf(fmaxf(a.x, b.x), fmaxf(a.y, b.y)), fmaxf(a.z, b.z));
    float limit = fminf(leave, ((const float*)S.depth)[(u64)py * S.w + px] / dot(d, load3(S.cam.forward)));
    if (!(limit > enter)) return NO_HIT;
    float t = enter;
    for (int i = 0; i < 120; i++) {
        float dist = solid_fast(S, o + d * t);
        if (dist < 0.0006f * t + 0.001f) return t;
        t = t + dist * 0.82f;
        if (!(t < limit)) break;
    }
    return NO_HIT;
}

__device__ v3 solid_shade(const SolidParams& S, v3 d, float dist) {
    const float* lat = (const float*)S.lattice;
    v3 o = load3(S.cam.eye);
    v3 p = o + d * dist;
    // One exact step puts the point on the surface the fast distance only approached.
    p = p + d * clampf(solid_sdf(S, p), -0.03f, 0.03f);
    v3 q = solid_local(S, p);
    float eps = 0.004f + dist * 0.0004f;
    v3 k0 = mk(1, -1, -1), k1 = mk(-1, -1, 1), k2 = mk(-1, 1, -1), k3 = mk(1, 1, 1);
    v3 grad = k0 * solid_sdf(S, p + k0 * eps) + k1 * solid_sdf(S, p + k1 * eps) + k2 * solid_sdf(S, p + k2 * eps) +
              k3 * solid_sdf(S, p + k3 * eps);
    v3 normal = unit(grad);
    Parts parts;
    solid_parts(S, q, parts);
    int mat = parts.material();
    v3 albedo, emit;
    if (S.kind == SOLID_CABIN) cabin_paint(lat, S.data, q, mat, S.t, albedo, emit);
    else cross_paint(lat, q, mat, albedo, emit);
    if (S.snow > 0.0f && mat != M_PANE) {
        float dust = step(0.55f, 0.92f, normal.y) * S.snow * step(0.35f, 0.65f, noise(lat, q.x * 9.0f, q.z * 9.0f));
        albedo = albedo * (1.0f - dust) + rgb(228, 236, 248) * dust;
    }
    v3 sun = load3(S.sun);
    float lambert = fmaxf(dot(normal, sun), 0.0f);
    float vis = 1.0f;
    if (lambert > 0.0f) {
        v3 start = p + normal * 0.025f;
        float walk = 0.03f;
        for (int i = 0; i < 28; i++) {
            float h = solid_fast(S, start + sun * walk);
            vis = fminf(vis, clamp01(9.0f * h / walk));
            walk = walk + clampf(h, 0.02f, 0.5f);
        }
    }
    float occ = 5.0f * fmaxf(0.06f - solid_fast(S, p + normal * 0.06f), 0.0f);
    occ += 2.0f * fmaxf(0.16f - solid_fast(S, p + normal * 0.16f), 0.0f);
    occ += 0.8f * fmaxf(0.4f - solid_fast(S, p + normal * 0.4f), 0.0f);
    float ao = clampf(1.0f - occ, 0.12f, 1.0f);
    v3 ambient = load3(S.sky) * (0.5f + 0.5f * normal.y) + load3(S.ground) * (0.5f - 0.5f * normal.y);
    v3 light = load3(S.sun_color) * (lambert * vis) + ambient * ao;
    v3 col = albedo * light + emit;
    return col;
}

__device__ v3 solid_haze(const SolidParams& S, v3 colour, v3 d, float distance) {
    float b = S.fog_falloff;
    float lift = fabsf(d.y) < 1e-4f ? 1e-4f : d.y;
    float thick = S.fog_density * expf(-b * fmaxf(S.cam.eye[1], 0.0f)) * (1.0f - expf(clampf(-b * lift * distance, -30.0f, 30.0f))) / (b * lift);
    float clear = expf(-fmaxf(thick, 0.0f));
    float towards = powf(fmaxf(dot(d, load3(S.fog_sun)), 0.0f), 8.0f);
    v3 mist = load3(S.fog) + load3(S.fog_sun_color) * towards * 0.12f;
    return colour * clear + mist * (1.0f - clear);
}

// First pass: the hit distance at every pixel centre of the object's box.
extern "C" __global__ void solid_trace(const SolidParams* params) {
    const SolidParams& S = *params;
    int px = S.x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int py = S.y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= S.x1 || py >= S.y1) return;
    v3 d;
    ((float*)S.dist)[(u64)py * S.w + px] = solid_trace_ray(S, px, py, 0.5f, 0.5f, d);
}

// Second pass: shade the hits; pixels on an outline or a crease get three more samples.
extern "C" __global__ void solid_paint(const SolidParams* params) {
    const SolidParams& S = *params;
    int px = S.x0 + blockIdx.x * blockDim.x + threadIdx.x;
    int py = S.y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= S.x1 || py >= S.y1) return;
    const float* dist = (const float*)S.dist;
    u64 i = (u64)py * S.w + px;
    float centre = dist[i];
    bool found = centre < NO_HIT;
    float high = 0.0f, low = 1e30f;
    for (int y = max(py - 1, S.y0); y <= min(py + 1, S.y1 - 1); y++) {
        for (int x = max(px - 1, S.x0); x <= min(px + 1, S.x1 - 1); x++) {
            float n = dist[(u64)y * S.w + x];
            if (!(n < NO_HIT)) n = 0.0f;
            high = fmaxf(high, n);
            low = fminf(low, n);
        }
    }
    bool edge = (high - low) > 0.02f * high + 0.02f && high > 0.0f;
    if (!found && !edge) return;
    float* image = (float*)S.color;
    v3 background = read3(image, i);
    v3 colour = background;
    v3 d;
    float x = (px + 0.5f) - S.w / 2.0f;
    float y = S.h / 2.0f - (py + 0.5f);
    v3 middle = unit(load3(S.cam.forward) * S.cam.focal + load3(S.cam.right) * x + load3(S.cam.up) * y);
    if (found) colour = solid_haze(S, solid_shade(S, middle, centre), middle, centre);
    if (edge) {
        const float offsets[6] = {0.2f, 0.15f, 0.85f, 0.3f, 0.3f, 0.85f};
        v3 total = colour;
        for (int k = 0; k < 3; k++) {
            float t = solid_trace_ray(S, px, py, offsets[2 * k], offsets[2 * k + 1], d);
            total = total + (t < NO_HIT ? solid_haze(S, solid_shade(S, d, t), d, t) : background);
        }
        colour = total * 0.25f;
    }
    write3(image, i, colour);
    if (found) ((float*)S.depth)[i] = centre * dot(middle, load3(S.cam.forward));
}

// Fills the slabs z0 = x0 .. z1 = x1 of a baked distance grid.
extern "C" __global__ void solid_bake(const SolidParams* params) {
    const SolidParams& S = *params;
    u64 k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 slab = (u64)S.nx * S.ny;
    if (k >= slab * (u64)(S.x1 - S.x0)) return;
    k += slab * (u64)S.x0;
    int ix = (int)(k % S.nx), iy = (int)((k / S.nx) % S.ny), iz = (int)(k / slab);
    v3 lo = load3(S.lo), hi = load3(S.hi);
    v3 q = mk(lo.x + (hi.x - lo.x) * ((float)ix / (S.nx - 1)), lo.y + (hi.y - lo.y) * ((float)iy / (S.ny - 1)),
              lo.z + (hi.z - lo.z) * ((float)iz / (S.nz - 1)));
    Parts parts;
    solid_parts(S, q, parts);
    ((float*)S.volume)[k] = parts.least();
}
