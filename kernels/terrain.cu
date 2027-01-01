// Height-field landscape: ray march, sky, snow, trees, log buildings, water with drifting ice, height fog.

#define MAX_HOUSES 16
#define MAX_LAMPS 24
#define MAX_MEN 16
#define MAX_PRINTS 64
#define MATERIAL_TREE 1.0f
#define MATERIAL_WALL 2.0f
#define MATERIAL_ROOF 3.0f

struct Land {
    u64 color, depth;  // outputs: w*h*3 linear light, w*h view depth
    u64 near_height, near_material, far_height, far_material, lattice;
    u64 cast_height;  // near grid that throws the shadows: with the buildings stamped in
    int w, h, near_res, far_res;
    float near_half, far_half, t, pad0;
    Camera cam;
    // Look: colours are linear light, sun is a unit vector towards the sun or moon.
    float sun[3], sun_color[3], zenith[3], horizon[3], fog[3];
    float fog_density, fog_falloff, clouds, ground_snow, ice, windows, wind[2];
    float ground[3], rock[3], foliage[3];  // dry ground, bare rock and tree albedo, linear
    float rime;  // frost on lit window panes
    int solid, houses_n, lamps_n, men_n, prints_n, pad1;
    float houses[MAX_HOUSES * 6];  // x, base, z, width, depth, wall height
    float lamps[MAX_LAMPS * 7];    // position, colour, reach
    float men[MAX_MEN * 2];
    float prints[MAX_PRINTS * 2];
};

__device__ inline float bilinear(const float* g, int res, float x, float z, float half) {
    float ix = ((x / half + 1.0f) * res - 1.0f) * 0.5f;
    float iz = ((z / half + 1.0f) * res - 1.0f) * 0.5f;
    ix = clampf(ix, 0.0f, (float)(res - 1));
    iz = clampf(iz, 0.0f, (float)(res - 1));
    int x0 = (int)ix, z0 = (int)iz;
    int x1 = min(x0 + 1, res - 1), z1 = min(z0 + 1, res - 1);
    float fx = ix - x0, fz = iz - z0;
    float a = g[(u64)z0 * res + x0] * (1.0f - fx) + g[(u64)z0 * res + x1] * fx;
    float b = g[(u64)z1 * res + x0] * (1.0f - fx) + g[(u64)z1 * res + x1] * fx;
    return a * (1.0f - fz) + b * fz;
}

__device__ inline float nearest(const float* g, int res, float x, float z, float half) {
    float ix = ((x / half + 1.0f) * res - 1.0f) * 0.5f;
    float iz = ((z / half + 1.0f) * res - 1.0f) * 0.5f;
    int xi = (int)rintf(clampf(ix, 0.0f, (float)(res - 1)));
    int zi = (int)rintf(clampf(iz, 0.0f, (float)(res - 1)));
    return g[(u64)zi * res + xi];
}

__device__ inline bool in_near(const Land& L, float x, float z) {
    return fabsf(x) < L.near_half - 1.0f && fabsf(z) < L.near_half - 1.0f;
}

__device__ inline float height(const Land& L, const float* near_grid, float x, float z) {
    if (fabsf(x) > L.far_half || fabsf(z) > L.far_half) return -3.0f;
    if (in_near(L, x, z)) return bilinear(near_grid, L.near_res, x, z, L.near_half);
    return bilinear((const float*)L.far_height, L.far_res, x, z, L.far_half);
}

__device__ inline float material(const Land& L, const float* near_grid, float x, float z) {
    if (in_near(L, x, z)) return nearest(near_grid, L.near_res, x, z, L.near_half);
    return nearest((const float*)L.far_material, L.far_res, x, z, L.far_half);
}

// Distance to the first hit of terrain-or-water; negative when the ray escapes.
__device__ float march(const Land& L, const float* grid, v3 o, v3 d) {
    const float top = 260.0f, limit = 9000.0f, base = 0.3f;
    if (o.y > top && d.y >= -1e-4f) return -1.0f;
    float t = (o.y > top) ? (top - o.y) / d.y : 0.0f;
    float last = t;
    for (int i = 0; i < 260; i++) {
        v3 p = o + d * t;
        float gap = p.y - fmaxf(height(L, grid, p.x, p.z), 0.0f);
        if (gap < 0.0f) {
            float lo = last, hi = t;
            for (int k = 0; k < 7; k++) {
                float mid = (lo + hi) / 2.0f;
                v3 q = o + d * mid;
                if (q.y < fmaxf(height(L, grid, q.x, q.z), 0.0f)) hi = mid; else lo = mid;
            }
            return hi;
        }
        if (!(t < limit) || (p.y > top && d.y > 0.0f)) return -1.0f;
        last = t;
        // Small steps close to the model, longer ones far away or high above the ground.
        float local = (fabsf(p.x) < L.near_half && fabsf(p.z) < L.near_half) ? base : 6.0f;
        t = t + fmaxf(fmaxf(gap * 0.35f, local), t * 0.002f);
    }
    // Rays still walking graze the ground: close them where they are.
    if (d.y < -1e-4f) return fmaxf(t, -o.y / d.y);
    return -1.0f;
}

__device__ v3 sky(const Land& L, const float* lattice, v3 d) {
    v3 sun = load3(L.sun);
    float up = fmaxf(d.y, 0.0f);
    float k = powf(up, 0.45f);
    v3 col = load3(L.horizon) * (1.0f - k) + load3(L.zenith) * k;
    if (L.clouds != 0.0f) {
        float u = d.x / (up + 0.12f) * 1.4f + L.t * 0.006f;
        float v = d.z / (up + 0.12f) * 1.4f + L.t * 0.002f;
        float c = step(0.45f, 0.8f, fbm(lattice, u * 1.7f, v * 1.7f, 5, 0.55f)) * L.clouds;
        v3 cloud = load3(L.horizon) * 0.55f + load3(L.fog) * 0.25f;
        col = col * (1.0f - c) + cloud * c;
    }
    float glow = fmaxf(dot(d, sun), 0.0f);
    float k2 = powf(glow, 12.0f) * 0.07f + powf(glow, 300.0f) * 0.6f + step(0.99985f, 0.99993f, glow) * 3.0f;
    return col + load3(L.sun_color) * k2;
}

__device__ float shadow(const Land& L, const float* near_grid, v3 p, v3 sun) {
    float vis = 1.0f, t = 0.7f;
    int steps = L.solid ? 80 : 40;
    float grow = L.solid ? 1.08f : 1.17f;  // finer near the solid cabins: no stairs on the snow
    for (int i = 0; i < steps; i++) {
        v3 q = p + sun * t;
        vis = fminf(vis, clamp01((q.y - height(L, near_grid, q.x, q.z)) * 6.0f / t + 0.02f));
        t *= grow;
    }
    return vis;
}

// Windows with a wooden cross, lit from inside at night.
__device__ v3 openings(const Land& L, const float* lat, v3 p, v3 col) {
    float x = p.x, y = p.y, z = p.z;
    for (int i = 0; i < L.houses_n; i++) {
        const float* house = L.houses + 6 * i;
        float hx = house[0], base = house[1], hz = house[2], w = house[3], d = house[4];
        float flicker = 0.85f + 0.15f * sinf(L.t * 9.0f + i * 2.1f) * sinf(L.t * 5.3f + i);
        float tall = y - (base + 1.75f);
        if (!(fabsf(tall) < 0.55f)) continue;
        for (int n = 0; n < 2; n++) {
            float k = n == 0 ? -0.22f : 0.24f;
            for (int side = 0; side < 2; side++) {
                float across = side == 0 ? x - (hx + k * w) : z - (hz + k * d);
                float deep = side == 0 ? z - (hz + d / 2.0f) : x - (hx + w / 2.0f);
                if (!(fabsf(across) < 0.46f && fabsf(deep) < 0.8f)) continue;
                bool wood = fabsf(across) < 0.04f || fabsf(tall) < 0.04f || fabsf(across) > 0.38f || fabsf(tall) > 0.46f;
                v3 glow = mk(powf(255.0f / 255.0f, 2.2f), powf(150.0f / 255.0f, 2.2f), powf(58.0f / 255.0f, 2.2f)) *
                          (0.05f + 2.3f * L.windows * flicker);
                glow = glow * (0.75f + 0.5f * noise(lat, across * 5.0f + i, tall * 5.0f));
                // Frost grows in from the frame of every pane.
                float edge = fmaxf(fabsf(fabsf(across) - 0.21f) / 0.19f, fabsf(fabsf(tall) - 0.27f) / 0.23f);
                float rime = L.rime * step(0.85f, 1.25f, edge + fbm(lat, across * 17.0f + i, tall * 17.0f, 4) * 0.8f - 0.05f);
                v3 frost = mk(powf(150.0f / 255.0f, 2.2f), powf(170.0f / 255.0f, 2.2f), powf(200.0f / 255.0f, 2.2f));
                glow = glow * (1.0f - 0.7f * rime) + frost * 0.3f * rime;
                col = wood ? mk(powf(34.0f / 255.0f, 2.2f), powf(22.0f / 255.0f, 2.2f), powf(14.0f / 255.0f, 2.2f)) : glow;
            }
        }
    }
    return col;
}

__device__ inline v3 rgb(float r, float g, float b) {
    return mk(powf(r / 255.0f, 2.2f), powf(g / 255.0f, 2.2f), powf(b / 255.0f, 2.2f));
}

// Colour of a dry-land hit point.
__device__ v3 shade(const Land& L, const float* grid, const float* grid_material, const float* near_grid, v3 p, float dist) {
    const float* lat = (const float*)L.lattice;
    float x = p.x, z = p.z;
    float eps = fmaxf(dist * 0.0012f, 0.35f);
    float nx = height(L, grid, x - eps, z) - height(L, grid, x + eps, z);
    float nz = height(L, grid, x, z - eps) - height(L, grid, x, z + eps);
    v3 normal = unit(mk(nx, 2.0f * eps, nz));
    float kind = material(L, grid_material, x, z);
    v3 sun = load3(L.sun);
    float flat = step(0.45f, 0.8f, normal.y);
    float patch = fbm(lat, x * 0.09f, z * 0.09f, 4);
    float covered = step(1.0f - L.ground_snow - 0.12f, 1.0f - L.ground_snow + 0.12f, patch * 0.7f + 0.15f) * flat;
    v3 autumn = load3(L.ground) * (0.6f + noise(lat, x * 0.8f, z * 0.8f));
    v3 rock = load3(L.rock) * (0.6f + 0.8f * noise(lat, x * 1.3f, z * 1.3f));
    v3 albedo = autumn * flat + rock * (1.0f - flat);
    v3 snow = rgb(232, 238, 246) * (0.9f + 0.1f * noise(lat, x * 2.1f, z * 2.1f));
    albedo = albedo * (1.0f - covered) + snow * covered;
    float shore = 1.0f - step(0.15f, 1.1f, p.y);
    albedo = albedo * (1.0f - shore) + rock * 0.7f * shore;
    bool tree = kind == MATERIAL_TREE;
    if (tree) {
        // Fine detail fades to its average with distance, or it turns into static.
        float away = step(150.0f, 700.0f, dist);
        // Snow lies in bands, one per tier of branches, broken by finer clumps.
        float tier = 0.5f + 0.5f * sinf(p.y * 4.6f + 9.0f * noise(lat, x * 1.1f, z * 1.1f));
        tier = tier * (1.0f - step(30.0f, 110.0f, dist)) + 0.5f * step(30.0f, 110.0f, dist);
        float frost = step(0.62f, 1.12f, tier * 0.36f + fbm(lat, x * 3.4f + p.y * 2.6f, z * 3.4f + p.y * 4.4f, 4) * 1.0f);
        // Branch detail turns into diagonal hatching long before the other detail does.
        float fine = step(60.0f, 260.0f, dist);
        float clumps = 0.34f * step(0.35f, 0.8f, noise(lat, x * 2.1f - z * 1.6f, p.y * 2.6f + z * 0.3f)) * (1.0f - away) +
                       0.08f * away + 0.04f;
        frost = (frost * (1.0f - fine) + clumps * fine) * L.ground_snow;
        v3 needles = load3(L.foliage) * (0.4f + 1.2f * noise(lat, x * 3.1f + p.y * 2.7f, z * 3.1f + p.y * 4.3f) *
                                                   noise(lat, x * 0.3f, z * 0.3f) * 1.6f);
        albedo = needles * (1.0f - frost) + rgb(170, 182, 192) * frost;
    }
    bool walled = kind == MATERIAL_WALL;
    if (!L.solid) {
        for (int i = 0; i < L.houses_n; i++) {
            const float* h = L.houses + 6 * i;
            walled = walled || (fabsf(x - h[0]) < h[3] / 2.0f + 0.7f && fabsf(z - h[2]) < h[4] / 2.0f + 0.7f &&
                                p.y > h[1] + 0.2f && p.y < h[1] + h[5]);
        }
    }
    if (walled) {
        // Round logs: each one is lit on its belly and dark in the seam; grain runs along it.
        float turn = fmodf(p.y * 2.6f, 1.0f);
        if (turn < 0.0f) turn += 1.0f;
        float course = powf(fmaxf(sinf(turn * 3.14159265358979f), 0.0f), 0.6f);
        float log_row = floorf(p.y * 2.6f);
        float grain = noise(lat, (x + z) * 0.5f + log_row * 7.3f, p.y * 21.0f) * 0.6f +
                      noise(lat, (x + z) * 2.2f, p.y * 34.0f) * 0.4f;
        albedo = rgb(84, 62, 46) * ((0.3f + 0.7f * course) * (0.7f + 0.6f * grain));
    }
    if (kind == MATERIAL_ROOF) {  // shingles, under snow when there is any
        albedo = rgb(46, 38, 34) * (1.0f - covered) + snow * covered;
    }
    float lambert = fmaxf(dot(normal, sun), 0.0f);
    if (tree) lambert = 0.25f + 0.75f * lambert;
    float vis = shadow(L, near_grid, p + normal * 0.25f, sun);
    v3 direct = load3(L.sun_color) * (lambert * vis);
    v3 ambient = (load3(L.zenith) * 0.8f + load3(L.horizon) * 0.5f) * (0.55f + 0.45f * normal.y);
    v3 col = albedo * (direct + ambient);
    if (L.windows != 0.0f) {
        for (int i = 0; i < L.houses_n; i++) {
            const float* h = L.houses + 6 * i;
            float hx = h[0], base = h[1], hz = h[2], w = h[3], d = h[4];
            float front = step(-0.6f, -0.05f, z - hz - d / 2.0f);
            for (int n = 0; n < 2; n++) {
                float k = n == 0 ? -0.22f : 0.24f;
                float r = sqrtf(sq(x - hx - k * w) * 1.8f + sq(z - hz - d / 2.0f - 0.9f) * 0.6f + sq(p.y - base - 1.2f));
                float ragged = 0.7f + 0.6f * noise(lat, x * 1.7f, z * 1.7f);
                float spill = L.windows * 0.75f * ragged * front / sq(1.0f + sq(r / 2.1f));
                col = col + rgb(255, 160, 70) * spill * albedo * 3.0f;
            }
        }
    }
    for (int i = 0; i < L.lamps_n; i++) {
        const float* lamp = L.lamps + 7 * i;
        v3 to = load3(lamp) - p;
        float away = length(to);
        float facing = fmaxf(dot(normal, to) / fmaxf(away, 1e-3f), 0.0f);
        col = col + albedo * load3(lamp + 3) * facing * (1.0f / powf(1.0f + sq(away / lamp[6]), 1.5f));
    }
    if (L.men_n > 0) {
        float flatness = sqrtf(sun.x * sun.x + sun.z * sun.z);
        float sx = sun.x / fmaxf(flatness, 1e-6f), sz = sun.z / fmaxf(flatness, 1e-6f);
        float len = fminf(1.8f * flatness / fmaxf(sun.y, 0.05f), 7.0f);
        float dark = 1.0f;
        for (int i = 0; i < L.men_n; i++) {
            float rx = x - L.men[2 * i], rz = z - L.men[2 * i + 1];
            dark = dark * (1.0f - 0.6f * expf(-(rx * rx + rz * rz) / 0.16f));
            float along = -(rx * sx + rz * sz);
            float across = rx * sz - rz * sx;
            float cast = expf(-sq(across / 0.3f)) * step(0.0f, 0.25f, along) * (1.0f - step(len * 0.6f, len, along));
            dark = dark * (1.0f - 0.42f * cast);
        }
        col = col * dark;
    }
    if (L.prints_n > 0 && dist < 80.0f) {
        float gap = 1e30f;
        for (int i = 0; i < L.prints_n; i++)
            gap = fminf(gap, sqrtf(sq(x - L.prints[2 * i]) + sq(z - L.prints[2 * i + 1])));
        col = col * (0.62f + 0.38f * step(0.06f, 0.17f, gap));
    }
    if (L.solid) return col;
    return openings(L, lat, p, col);
}

// Cell distance, distance to the cell border and a random number per cell.
__device__ void voronoi(const float* lat, float x, float z, float& best, float& border, float& pick) {
    float xi = floorf(x), zi = floorf(z);
    float second = 9.0f;
    best = 9.0f;
    pick = 0.0f;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            float cx = xi + i, cz = zi + j;
            float jx = cx + noise(lat, cx * 7.31f, cz * 3.17f);
            float jz = cz + noise(lat, cx * 2.93f + 40.0f, cz * 5.77f + 11.0f);
            float d = sqrtf(sq(x - jx) + sq(z - jz));
            bool closer = d < best;
            second = closer ? best : fminf(second, d);
            if (closer) pick = clamp01(noise(lat, cx * 9.7f + 3.0f, cz * 4.3f + 7.0f) * 1.9f - 0.45f);
            if (closer) best = d;
        }
    }
    border = second - best;
}

__device__ inline float wave(const float* lat, float a, float b, float t) {
    return noise(lat, a * 0.35f + t * 0.25f, b * 0.35f) + 0.5f * noise(lat, a * 1.1f, b * 1.1f - t * 0.6f);
}

// Colour of a river hit point: waves, reflection, drifting ice.
__device__ v3 water(const Land& L, const float* grid, v3 o, v3 d, float dist) {
    const float* lat = (const float*)L.lattice;
    float t = L.t;
    v3 p = o + d * dist;
    float x = p.x, z = p.z;
    float wx = x - L.wind[0] * t * 0.4f, wz = z - L.wind[1] * t * 0.4f;
    float calm = 1.0f / (1.0f + sq(dist / 250.0f));
    const float e = 0.25f;
    float gx = (wave(lat, wx + e, wz, t) - wave(lat, wx - e, wz, t)) * calm;
    float gz = (wave(lat, wx, wz + e, t) - wave(lat, wx, wz - e, t)) * calm;
    v3 n = unit(mk(-gx * 0.16f, 1.0f, -gz * 0.16f));
    v3 r = d - n * (2.0f * dot(d, n));
    r = unit(mk(r.x, fabsf(r.y) + 0.004f, r.z));
    v3 refl = sky(L, lat, r);
    if (dist < 1500.0f) {
        v3 start = p + mk(0.0f, 0.15f, 0.0f);
        float walk = 1.0f, reach = 0.0f;
        bool blocked = false;
        for (int i = 0; i < 48; i++) {
            v3 q = start + r * walk;
            if (q.y < height(L, grid, q.x, q.z) && !blocked) {
                reach = walk;
                blocked = true;
            }
            walk = walk * 1.14f + 0.4f;
        }
        v3 land = rgb(34, 40, 46) * (load3(L.horizon) * 1.4f + 0.1f);
        // A distant shore reflected by moving waves breaks into black dashes: let it fade out.
        float shown = blocked ? 1.0f - step(60.0f, 260.0f, reach) : 0.0f;
        refl = refl * (1.0f - shown) + land * shown;
    }
    float facing = clamp01(-dot(d, n));
    float one = 1.0f - facing;
    float fresnel = 0.02f + 0.98f * (one * one * one * one * one);
    v3 deep = rgb(14, 30, 38) * (load3(L.zenith) * 2.0f + load3(L.horizon));
    v3 col = deep * (1.0f - fresnel) + refl * fresnel;
    if (L.ice > 0.0f) {
        float warp = fbm(lat, wx * 0.21f, wz * 0.21f, 4);
        float best, edge, pick, fine_best, fine, chip;
        voronoi(lat, wx / 9.0f + 1.3f * warp, wz / 9.0f + 1.3f * fbm(lat, wz * 0.19f + 9.0f, wx * 0.19f, 4), best, edge, pick);
        voronoi(lat, wx / 2.3f + warp * 2.0f, wz / 2.3f - warp, fine_best, fine, chip);
        // Ice gathers in bands and leaves open water between them.
        float cover = clamp01(L.ice * (0.25f + 1.6f * fbm(lat, wx * 0.013f, wz * 0.03f, 4)));
        bool big = pick < cover * 0.75f && edge + 0.12f * (noise(lat, wx * 1.7f, wz * 1.7f) - 0.5f) > 0.07f;
        float wide_best, wide, sheet;
        voronoi(lat, wx / 46.0f + 1.1f * warp, wz / 46.0f + fbm(lat, wz * 0.07f, wx * 0.07f, 4), wide_best, wide, sheet);
        bool small_ice = chip < cover * 0.55f && fine > 0.2f && dist < 320.0f;
        bool sheets = sheet < cover * 0.6f && wide > 0.035f;
        bool floe = big || small_ice || sheets;
        edge = big ? edge : (sheets ? wide : fine * 0.3f);
        v3 sun = load3(L.sun);
        v3 light = load3(L.sun_color) * clampf(sun.y, 0.05f, 1.0f);
        light = light + load3(L.zenith) + load3(L.horizon) * 0.5f;
        v3 surface = rgb(196, 212, 226) * (0.75f + 0.35f * fbm(lat, wx * 0.9f, wz * 0.9f, 3));
        float rim = step(0.06f, 0.2f, edge);
        v3 iced = floe ? surface * light * (0.55f + 0.45f * rim) : col;
        // Far away the leads between floes turn into speckle: blend them into the sheet.
        float far = step(150.0f, 600.0f, dist) * cover;
        col = iced * (1.0f - far) + surface * light * 0.93f * far;
    }
    return col;
}

// Height fog integrated along a ray of the given length.
__device__ inline float fog_depth(const Land& L, float eye_y, float ray_y, float distance) {
    float b = L.fog_falloff;
    float dy = fabsf(ray_y) < 1e-4f ? 1e-4f : ray_y;
    return L.fog_density * expf(-b * fmaxf(eye_y, 0.0f)) * (1.0f - expf(clampf(-b * dy * distance, -30.0f, 30.0f))) / (b * dy);
}

extern "C" __global__ void land(const Land* params) {
    const Land& L = *params;
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= L.w || py >= L.h) return;
    u64 i = (u64)py * L.w + px;
    const float* lat = (const float*)L.lattice;
    const float* grid = (const float*)L.near_height;
    const float* grid_material = (const float*)L.near_material;
    const float* near_grid = (const float*)L.cast_height;
    v3 d = ray(L.cam, px, py, L.w, L.h);
    v3 o = load3(L.cam.eye);
    float dist = march(L, grid, o, d);
    bool hit = dist >= 0.0f && dist < 9000.0f;
    v3 col;
    if (hit) {
        v3 p = o + d * dist;
        // Far mud flats a hand above the water read as black dashes: draw them as river.
        float level = dist > 180.0f ? 0.5f : 0.06f;
        if (height(L, grid, p.x, p.z) < level) col = water(L, grid, o, d, dist);
        else col = shade(L, grid, grid_material, near_grid, p, dist);
    } else {
        col = sky(L, lat, d);
    }
    float far = hit ? dist : 9000.0f;
    float trans = expf(-fmaxf(fog_depth(L, o.y, d.y, far), 0.0f));
    if (!hit) trans = 1.0f - (1.0f - trans) * (1.0f - step(0.0f, 0.22f, d.y));
    v3 sun = load3(L.sun);
    float glow = powf(fmaxf(dot(d, sun), 0.0f), 8.0f);
    v3 haze = load3(L.fog) + load3(L.sun_color) * glow * 0.12f;
    col = col * trans + haze * (1.0f - trans);
    write3((float*)L.color, i, col);
    ((float*)L.depth)[i] = hit ? dist * dot(d, load3(L.cam.forward)) : 1e9f;
}
