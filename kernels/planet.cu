// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// A planet seen from space (day, night lights, relief, clouds, drawn lines) and a piece of it raised into 3D relief.

struct Lane {
    float lat, from, sweep, reverse, color[3];
};

struct Planet {
    u64 color, depth, lattice, day, night, relief, stream;
    int w, h, day_w, day_h, night_w, night_h, relief_w, relief_h, stream_w, stream_h, lanes, pad;
    Camera cam;
    float t, sun[3], clouds, night_amount, stream_amount, stream_front, grid, grid_front, home[3], dim;
    Lane lane[2];
    u64 map;
    int map_w, map_h;
    float map_amount;
};

__device__ inline v3 planet_linear(float r, float g, float b) {
    return mk(powf(r / 255.0f, 2.2f), powf(g / 255.0f, 2.2f), powf(b / 255.0f, 2.2f));
}

// Pixel pair and weight along one axis: pixel centres aligned, edges repeated.
__device__ inline void taps(float u, int n, int& a, int& b, float& f) {
    float x = clampf(u * n - 0.5f, 0.0f, (float)(n - 1));
    a = (int)x;
    b = min(a + 1, n - 1);
    f = x - a;
}

__device__ inline v3 picture3(u64 buffer, int w, int h, float u, float v) {
    int x0, x1, y0, y1;
    float fx, fy;
    taps(u, w, x0, x1, fx);
    taps(v, h, y0, y1, fy);
    const unsigned char* p = (const unsigned char*)buffer;
    v3 c[4];
    u64 at[4] = {(u64)y0 * w + x0, (u64)y0 * w + x1, (u64)y1 * w + x0, (u64)y1 * w + x1};
    for (int k = 0; k < 4; k++) c[k] = mk(p[3 * at[k]], p[3 * at[k] + 1], p[3 * at[k] + 2]);
    return mix(mix(c[0], c[1], fx), mix(c[2], c[3], fx), fy) * (1.0f / 255.0f);
}

__device__ inline float picture1(u64 buffer, int w, int h, float u, float v) {
    int x0, x1, y0, y1;
    float fx, fy;
    taps(u, w, x0, x1, fx);
    taps(v, h, y0, y1, fy);
    const unsigned char* p = (const unsigned char*)buffer;
    float a = p[(u64)y0 * w + x0] * (1.0f - fx) + p[(u64)y0 * w + x1] * fx;
    float b = p[(u64)y1 * w + x0] * (1.0f - fx) + p[(u64)y1 * w + x1] * fx;
    return (a * (1.0f - fy) + b * fy) * (1.0f / 255.0f);
}

// Bilinear sample of a float array with `step` values per cell.
__device__ inline float plane(const float* p, int w, int h, int step_size, int channel, float u, float v) {
    int x0, x1, y0, y1;
    float fx, fy;
    taps(u, w, x0, x1, fx);
    taps(v, h, y0, y1, fy);
    float a = p[((u64)y0 * w + x0) * step_size + channel] * (1.0f - fx) + p[((u64)y0 * w + x1) * step_size + channel] * fx;
    float b = p[((u64)y1 * w + x0) * step_size + channel] * (1.0f - fx) + p[((u64)y1 * w + x1) * step_size + channel] * fx;
    return a * (1.0f - fy) + b * fy;
}

__device__ inline v3 cross3(v3 a, v3 b) { return mk(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

// Distance in map degrees to a polyline and the length travelled along it, for every cell of a world map.
struct Path {
    u64 points, out;
    int count, w, h, pad;
};

extern "C" __global__ void planet_path(const Path* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float* pts = (const float*)P->points;  // lon, lat pairs
    float lon = (x + 0.5f) / P->w * 360.0f - 180.0f, lat = 90.0f - (y + 0.5f) / P->h * 180.0f;
    float best = 99.0f, along = 0.0f, total = 0.0f;
    for (int i = 0; i + 1 < P->count; i++) {
        float x0 = pts[2 * i], y0 = pts[2 * i + 1], x1 = pts[2 * i + 2], y1 = pts[2 * i + 3];
        float k = cosf((y0 + y1) / 2.0f * 0.0174532925f);
        float dx = (x1 - x0) * k, dy = y1 - y0;
        float len = sqrtf(dx * dx + dy * dy);
        float px = (lon - x0) * k, py = lat - y0;
        float u = clamp01((px * dx + py * dy) / (len * len));
        float d = sqrtf(sq(px - u * dx) + sq(py - u * dy));
        if (d < best) {
            along = total + u * len;
            best = d;
        }
        total += len;
    }
    float* out = (float*)P->out;
    u64 i = (u64)y * P->w + x;
    out[2 * i] = best;
    out[2 * i + 1] = along;
}

extern "C" __global__ void planet_paint(const Planet* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float* lattice = (const float*)P->lattice;
    v3 d = ray(P->cam, x, y, P->w, P->h);
    v3 o = load3(P->cam.eye);
    float b = dot(d, o);
    float c = dot(o, o) - 1.0f;
    float disc = b * b - c;
    bool hit = disc > 0.0f && b < 0.0f;
    float dist = -b - sqrtf(fmaxf(disc, 0.0f));
    v3 p = o + d * dist;
    v3 n = unit(p);
    const float deg = 57.2957795f;
    float lon = atan2f(n.x, n.z) * deg, lat = asinf(clampf(n.y, -1.0f, 1.0f)) * deg;
    float u = (lon + 180.0f) / 360.0f, v = (90.0f - lat) / 180.0f;
    v3 sun = load3(P->sun);
    v3 col = splat3(0.0f);
    float mu = dot(n, sun);
    float daylight = step(-0.12f, 0.25f, mu);
    if (hit) {
        v3 s = picture3(P->day, P->day_w, P->day_h, u, v);
        v3 day = mk(powf(s.x, 2.2f), powf(s.y, 2.2f), powf(s.z, 2.2f));
        // Relief: slope of the elevation map along east and north, lit by the sun.
        const float e = 1.0f / 8192.0f;
        float ex = picture1(P->relief, P->relief_w, P->relief_h, u + e, v) - picture1(P->relief, P->relief_w, P->relief_h, u - e, v);
        float ey = picture1(P->relief, P->relief_w, P->relief_h, u, v - e * 2.0f) - picture1(P->relief, P->relief_w, P->relief_h, u, v + e * 2.0f);
        v3 east = unit(cross3(mk(0.0f, 1.0f, 0.0f), n));
        v3 north = cross3(n, east);
        v3 bumped = unit(n - (east * ex + north * ey) * 9.0f);
        float light = fmaxf(dot(bumped, sun), 0.0f);
        col = day * (planet_linear(46, 62, 100) * 0.55f + splat3(light * 1.55f * daylight));
        float ocean = step(0.02f, 0.10f, day.z - day.x) * (1.0f - step(0.1f, 0.25f, day.x));
        v3 half = unit(sun - d);
        col = col + planet_linear(255, 226, 190) * (ocean * powf(fmaxf(dot(n, half), 0.0f), 90.0f) * 0.6f * daylight);
        if (P->night_amount != 0.0f) {
            v3 s2 = picture3(P->night, P->night_w, P->night_h, u, v);
            float lum = (powf(s2.x, 2.2f) + powf(s2.y, 2.2f) + powf(s2.z, 2.2f)) / 3.0f;
            col = col + planet_linear(255, 196, 120) * (step(0.02f, 0.5f, lum) * (1.0f - daylight) * 1.4f * P->night_amount);
        }
        if (P->clouds != 0.0f) {
            float qx = lon * 0.11f + P->t * 0.012f, qy = lat * 0.16f;
            float warp = fbm(lattice, qx * 0.7f, qy * 0.7f, 4);
            float curl = fbm(lattice, qy * 0.9f + 7.1f, qx * 0.9f + 3.7f, 4);
            float cl = step(0.5f, 0.86f, fbm(lattice, qx * 1.3f + warp * 1.7f, qy * 1.3f + curl * 1.7f, 6, 0.6f)) * P->clouds;
            v3 tone = planet_linear(235, 238, 245) * (daylight * fmaxf(light, 0.15f) * 1.3f + 0.02f);
            col = col * (1.0f - cl) + tone * cl;
        }
        float footprint = dist * (1.0f / P->cam.focal) * 57.3f;  // degrees per pixel
        for (int i = 0; i < P->lanes; i++) {
            const Lane& lane = P->lane[i];
            float travelled = lon - lane.from;
            travelled -= floorf(travelled / 360.0f) * 360.0f;
            float inside = step(0.0f, 1.0f, lane.sweep - travelled) * (travelled <= lane.sweep ? 1.0f : 0.0f);
            float off = fabsf(lat - lane.lat);
            float core = expf(-sq(off / (footprint * 1.4f + 0.04f)));
            float halo = expf(-sq(off / (footprint * 9.0f + 0.3f))) * 0.22f;
            float tip = lane.reverse != 0.0f ? travelled : lane.sweep - travelled;
            float head = expf(-sq(tip / 5.0f));
            col = col + planet_linear(lane.color[0], lane.color[1], lane.color[2]) * ((core + halo) * inside * (1.6f + 3.0f * head));
        }
        if (P->stream_amount != 0.0f) {
            float off = plane((const float*)P->stream, P->stream_w, P->stream_h, 2, 0, u, v);
            float along = plane((const float*)P->stream, P->stream_w, P->stream_h, 2, 1, u, v);
            float shown = step(0.0f, 6.0f, P->stream_front - along);
            float width = 0.75f + along * 0.02f;
            float band = expf(-sq(off / width));
            // Warm water, not fire: long thin threads along the flow, mixed into the sea instead of glowing on it.
            float swirl = fbm(lattice, along * 0.22f - P->t * 0.9f, off * 4.2f + fbm(lattice, lon * 0.15f, lat * 0.15f, 4) * 1.5f, 3);
            float streak = step(0.45f, 0.72f, swirl);
            float far = step(20.0f, 90.0f, along);
            v3 warm = planet_linear(214, 104, 88) * (1.0f - far) + planet_linear(226, 168, 132) * far;
            float mix = band * shown * (0.5f + 0.35f * streak) * P->stream_amount;
            col = col * (1.0f - mix) + warm * mix;
        }
        if (P->map_amount != 0.0f) {
            const float* m = (const float*)P->map;
            float rgba[4];
            for (int c = 0; c < 4; c++) rgba[c] = plane(m, P->map_w, P->map_h, 4, c, u, v);
            float shade = 0.35f + 0.75f * daylight * fmaxf(light, 0.25f);
            float cover = rgba[3] * P->map_amount;
            col = col * (1.0f - cover) + mk(powf(rgba[0], 2.2f), powf(rgba[1], 2.2f), powf(rgba[2], 2.2f)) * (shade * cover);
        }
        if (P->grid != 0.0f) {
            // The graticule lights up outwards from the home point.
            float off_lat = fabsf(lat - rintf(lat / 15.0f) * 15.0f);
            float off_lon = fabsf(lon - rintf(lon / 15.0f) * 15.0f) * cosf(lat / deg);
            float off = fminf(off_lat, off_lon);
            float lines = expf(-sq(off / (footprint * 1.1f + 0.02f))) + 0.25f * expf(-sq(off / (footprint * 7.0f + 0.2f)));
            float away = acosf(clampf(dot(n, load3(P->home)), -1.0f, 1.0f)) * deg;
            float lit = step(0.0f, 8.0f, P->grid_front - away) * (0.6f + 2.6f * expf(-sq((P->grid_front - away - 6.0f) / 9.0f)));
            col = col + planet_linear(255, 208, 150) * (lines * lit * P->grid);
        }
        col = col * P->dim;
    }
    // Atmosphere: blue scattering on the disc edge and a halo outside it.
    v3 rim = planet_linear(90, 150, 255);
    if (hit) {
        float facing = clamp01(-dot(n, d));
        float edge = (1.0f - facing);
        col = col + rim * (edge * edge * edge * (0.15f + 0.85f * daylight)) * 0.85f * P->dim;
    } else if (b < 0.0f) {
        float closest = sqrtf(fmaxf(dot(o, o) - b * b, 0.0f));
        float sunny = step(-0.35f, 0.4f, dot(unit(o + d * fmaxf(-b, 0.0f)), sun));
        float halo = expf(-fmaxf(closest - 1.0f, 0.0f) / 0.018f);
        col = col + rim * (halo * (0.12f + 0.9f * sunny)) * P->dim;
    }
    u64 i = (u64)y * P->w + x;
    write3((float*)P->color, i, col);
    ((float*)P->depth)[i] = hit ? dist * dot(d, load3(P->cam.forward)) : 1e9f;
}

struct Relief {
    u64 color, depth, day, height;
    int w, h, day_w, day_h, height_w, height_h;
    Camera cam;
    float size_x, size_z, sun[3];
    float heights, haze;
    int settle;
};

__device__ inline float ground(const Relief* R, float x, float z) {
    return plane((const float*)R->height, R->height_w, R->height_h, 1, 0, x / R->size_x + 0.5f, z / R->size_z + 0.5f) * R->heights;
}

extern "C" __global__ void relief_paint(const Relief* R) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= R->w || y >= R->h) return;
    v3 d = ray(R->cam, x, y, R->w, R->h);
    v3 o = load3(R->cam.eye);
    float travel = 0.0f, dist = -1.0f;
    for (int i = 0; i < 230; i++) {
        v3 p = o + d * travel;
        float gap = p.y - ground(R, p.x, p.z);
        if (gap < 0.0f) {
            dist = travel;
            break;
        }
        if (!(travel < 45.0f)) break;
        travel = travel + fmaxf(gap * 0.3f, 0.008f + travel * 0.002f);
    }
    float up = fmaxf(d.y, 0.0f);
    v3 col = planet_linear(9, 16, 32) + planet_linear(120, 140, 175) * expf(-up * 9.0f) * 0.8f;
    bool hit = dist >= 0.0f;
    if (hit) {
        v3 p = o + d * dist;
        float u = p.x / R->size_x + 0.5f, v = p.z / R->size_z + 0.5f;
        v3 s2 = picture3(R->day, R->day_w, R->day_h, u, v);
        v3 day = mk(powf(s2.x, 2.2f), powf(s2.y, 2.2f), powf(s2.z, 2.2f));
        const float e = 0.03f;
        float nx = ground(R, p.x - e, p.z) - ground(R, p.x + e, p.z);
        float nz = ground(R, p.x, p.z - e) - ground(R, p.x, p.z + e);
        v3 normal = unit(mk(nx, 2.0f * e, nz));
        v3 s = unit(load3(R->sun));
        float vis = 1.0f, walk = 0.03f;
        v3 start = p;
        if (R->settle) start.y = fmaxf(p.y, ground(R, p.x, p.z) + 0.004f);
        for (int i = 0; i < 28; i++) {
            v3 q = start + s * walk;
            vis = fminf(vis, clamp01((q.y - ground(R, q.x, q.z)) * 8.0f / walk + 0.15f));
            walk *= 1.16f;
        }
        float inside = step(0.0f, 0.04f, u) * step(0.0f, 0.04f, 1.0f - u) * step(0.0f, 0.05f, v) * step(0.0f, 0.05f, 1.0f - v);
        float light = fmaxf(dot(normal, s), 0.0f) * vis;
        v3 shaded = day * (planet_linear(255, 205, 160) * light * 3.4f + planet_linear(80, 105, 160) * 0.9f);
        float haze = 1.0f - expf(-dist * R->haze);
        v3 fog = planet_linear(96, 116, 152);
        col = (shaded * (1.0f - haze) + fog * haze) * inside + col * (1.0f - inside);
    }
    u64 i = (u64)y * R->w + x;
    write3((float*)R->color, i, col);
    ((float*)R->depth)[i] = hit ? dist * dot(d, load3(R->cam.forward)) : 1e9f;
}
