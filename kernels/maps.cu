// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Inverse cartographic projection on a perspective plane, then filtered categorical atlas lookup.
struct MapParams {
    u64 color, depth, ids, palette, points;
    int w, h, aw, ah;
    int x0, y0, x1, y1, count, equal;
    float lon, center, sx, sy, sine, cosine;
    float alpha, grid, radius, head;
    float tone[3];
};

__device__ inline int atlas_id(const MapParams* m, int x, int y) {
    x = (x % m->aw + m->aw) % m->aw;
    y = max(0, min(y, m->ah - 1));
    return (int)((const float*)m->ids)[(u64)y * m->aw + x];
}

__device__ inline float map_grid(float degrees, float period, float footprint) {
    float v = fabsf((degrees / period + 0.5f) - floorf(degrees / period + 0.5f) - 0.5f) * period;
    return (1.0f - step(0.1f, 1.0f, v / fmaxf(footprint, 1e-5f))) * (1.0f - step(0.3f, 3.0f, footprint));
}

extern "C" __global__ void map_paint(const MapParams* m) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m->w || y >= m->h) return;
    float px = x + 0.5f - m->w * 0.5f, py = y + 0.5f - m->h * 0.5f;
    float horizon = m->cosine - py * m->sine / m->w;
    const float* palette = (const float*)m->palette;
    v3 col = read3(palette, 0);
    float z = 1.0f;
    if (horizon > 0.001f) {
        float north = -py / horizon;
        z = 1.0f - north * m->sine / m->w;
        float yy = m->center + north / m->sy;
        float lon = (m->lon + px * z / m->sx) * 57.29577951f;
        float sin_lat = m->equal ? clampf(yy, -1.0f, 1.0f) : tanhf(yy);
        float lat = asinf(sin_lat) * 57.29577951f;
        float pole = m->equal ? 1.0f : 3.13130133f;
        if (fabsf(yy) <= pole) {
            float ux = (lon + 180.0f) / 360.0f;
            float u = (ux - floorf(ux)) * m->aw - 0.5f;
            float v = (90.0f - lat) * (m->ah / 180.0f) - 0.5f;
            int i = (int)floorf(u), j = (int)floorf(v);
            float a = u - i, b = v - j;
            int nw = atlas_id(m, i, j), ne = atlas_id(m, i + 1, j);
            int sw = atlas_id(m, i, j + 1), se = atlas_id(m, i + 1, j + 1);
            const float lon_dx = z / m->sx * 57.29577951f;
            const float cos_lat = sqrtf(fmaxf(1.0f - sin_lat * sin_lat, 1e-5f));
            const float lat_dy = (m->equal ? 1.0f / cos_lat : cos_lat) * m->cosine / (horizon * horizon * m->sy) * 57.29577951f;
            col = mix(mix(read3(palette, nw), read3(palette, ne), a), mix(read3(palette, sw), read3(palette, se), a), b);
            // Bilinear interpolation blends the two fills. The second sample crosses up to one screen pixel,
            // so even neighbours with the same fill keep a fine line when the camera moves out.
            int id = (b < 0.5f ? (a < 0.5f ? nw : ne) : (a < 0.5f ? sw : se));
            float edge = (nw != id) * (1.0f - a) * (1.0f - b) + (ne != id) * a * (1.0f - b)
                + (sw != id) * (1.0f - a) * b + (se != id) * a * b;
            float across = fmaxf(lon_dx * (m->aw / 360.0f), 0.5f);
            float down = fmaxf(lat_dy * (m->ah / 180.0f), 0.5f);
            edge += (atlas_id(m, (int)floorf(u + across + 0.5f), (int)floorf(v + 0.5f)) != id) * 0.11f;
            edge += (atlas_id(m, (int)floorf(u - across + 0.5f), (int)floorf(v + 0.5f)) != id) * 0.11f;
            edge += (atlas_id(m, (int)floorf(u + 0.5f), (int)floorf(v + down + 0.5f)) != id) * 0.11f;
            edge += (atlas_id(m, (int)floorf(u + 0.5f), (int)floorf(v - down + 0.5f)) != id) * 0.11f;
            col = mix(col, load3(m->tone), fminf(edge * 0.78f, 0.68f));
            float period = m->sx > 7000.0f ? 5.0f : 15.0f;
            float line = fmaxf(map_grid(lon, period, lon_dx), map_grid(lat, period, lat_dy));
            col = mix(col, load3(m->tone), line * m->grid);
            // Gentle print density on open water and a light falloff toward the horizon.
            float water = expf(-sq(lat * 0.024f)) * (0.86f + 0.14f * cosf(lon * 0.0349066f));
            if (id == 0) col = col * (0.92f + 0.19f * water);
            col = mix(col, read3(palette, 0), fminf(fmaxf(z - 0.85f, 0.0f) * 0.20f, 0.45f));
        }
    }
    u64 at = (u64)y * m->w + x;
    float* image = (float*)m->color;
    if (m->alpha < 1.0f) col = mix(read3(image, at), col, m->alpha);
    write3(image, at, col);
    if (m->alpha >= 1.0f) ((float*)m->depth)[at] = z;
}

extern "C" __global__ void map_route(const MapParams* m) {
    int x = m->x0 + blockIdx.x * blockDim.x + threadIdx.x, y = m->y0 + blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m->x1 || y >= m->y1) return;
    const float* points = (const float*)m->points;
    const float px = x + 0.5f, py = y + 0.5f;
    float d2 = 1e20f, reach = m->radius + 1.0f;
    for (int i = 1; i < m->count; i++) {
        float ax = points[2 * i - 2], ay = points[2 * i - 1], bx = points[2 * i], by = points[2 * i + 1];
        float dx = bx - ax, dy = by - ay;
        if (px < fminf(ax, bx) - reach || px > fmaxf(ax, bx) + reach || py < fminf(ay, by) - reach || py > fmaxf(ay, by) + reach) continue;
        float t = clamp01(((px - ax) * dx + (py - ay) * dy) / fmaxf(dx * dx + dy * dy, 1e-6f));
        d2 = fminf(d2, sq(px - ax - t * dx) + sq(py - ay - t * dy));
    }
    float a = m->radius > 0.0f ? 1.0f - step(m->radius - 0.75f, m->radius + 0.75f, sqrtf(d2)) : 0.0f;
    float head = 0.0f;
    if (m->head > 0.0f) {
        float d = sqrtf(sq(px - points[m->count * 2 - 2]) + sq(py - points[m->count * 2 - 1]));
        head = 1.0f - step(m->head - 0.8f, m->head + 0.8f, d);
        a = fmaxf(a, head);
    }
    if (a <= 0.0f) return;
    u64 at = (u64)y * m->w + x;
    float* image = (float*)m->color;
    v3 col = load3(m->tone) * (1.0f + head * 0.7f);
    write3(image, at, mix(read3(image, at), col, clamp01(a * m->alpha)));
}
