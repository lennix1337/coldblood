// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Solid objects made by code: rounded boxes, balls, cylinders, cones, pyramids and flat art given depth (bevelled or
// inflated), thousands at a time. A small path tracer with soft shadows, ambient light, glass, thin-lens focus and
// motion blur, on a studio backdrop that is also a shadow catcher over footage.

// 40 floats: 0..2 place, 3..11 axes, 12..14 place at the close of the shutter, 15..23 axes then, 24..26 half sizes,
// 27 kind, 28 material, 29 material of the front and back faces, 30 bevel, 31 inflation, 32 stencil.
struct ObItem { float f[40]; };
struct ObNode { float lo[3]; float a; float hi[3]; float b; };
// 16 floats: 0..2 colour, 3 roughness, 4 metal, 5 glass, 6 index of refraction, 7 emission, 8 texture (-1 none),
// 9 clear coat.
struct ObMat { float f[16]; };

#define OB_BOX 0
#define OB_BALL 1
#define OB_CYLINDER 2
#define OB_CONE 3
#define OB_PYRAMID 4
#define OB_STENCIL 5
#define OB_MISS 1e30f

struct ObScene {
    const float* g;
    const ObItem* items;
    const ObNode* nodes;
    const SpRef* refs;
    const ObMat* mats;
    float time;
};

struct ObHit { float t; int item; };

// ---- random ------------------------------------------------------------------------------------------------

__device__ inline float ob_rand(u32& s) {
    s = s * 747796405u + 2891336453u;
    u32 w = ((s >> ((s >> 28) + 4u)) ^ s) * 277803737u;
    return ((w >> 22) ^ w) * 2.3283064e-10f;
}

__device__ inline v3 ob_ball(float u, float v) {
    float z = 2.0f * u - 1.0f, a = 6.2831853f * v, r = sqrtf(fmaxf(1.0f - z * z, 0.0f));
    return mk(r * cosf(a), r * sinf(a), z);
}
__device__ inline v3 ob_sphere(u32& s) {
    float u = ob_rand(s);
    return ob_ball(u, ob_rand(s));
}

// The two directions that light a point the camera sees: one towards the key light, one into the room. They are
// spread evenly over the samples of a pixel, so shadows come out smooth with few of them.
struct ObSpread { v3 sun, room; };

// ---- shapes ------------------------------------------------------------------------------------------------

__device__ inline v3 ob_local(const float* axes, v3 d) {
    return mk(dot(d, load3(axes)), dot(d, load3(axes + 3)), dot(d, load3(axes + 6)));
}
__device__ inline v3 ob_world(const float* axes, v3 d) {
    return load3(axes) * d.x + load3(axes + 3) * d.y + load3(axes + 6) * d.z;
}

// Signed distance of a stencil, in the object's units: negative inside the art.
__device__ inline float ob_stencil2d(const SpRef& ref, float x, float y, float hx, float hy) {
    const float* d = (const float*)ref.data;
    float sx = (x / hx * 0.5f + 0.5f) * ref.w - 0.5f, sy = (0.5f - y / hy * 0.5f) * ref.h - 0.5f;
    float cx = clampf(sx, 0.0f, ref.w - 1.001f), cy = clampf(sy, 0.0f, ref.h - 1.001f);
    int x0 = (int)cx, y0 = (int)cy;
    float fx = cx - x0, fy = cy - y0;
    const float* row = d + (u64)y0 * ref.w + x0;
    float a = row[0] * (1.0f - fx) + row[1] * fx, b = row[ref.w] * (1.0f - fx) + row[ref.w + 1] * fx;
    float out = sqrtf(sq(sx - cx) + sq(sy - cy));
    return (a * (1.0f - fy) + b * fy + out) * (2.0f * hx / ref.w);
}

__device__ float ob_sdf(const ObScene& sc, const ObItem& o, v3 p) {
    v3 h = load3(o.f + 24);
    int kind = (int)o.f[27];
    float r = o.f[30];
    if (kind == OB_BOX) {
        v3 q = mk(fabsf(p.x) - h.x + r, fabsf(p.y) - h.y + r, fabsf(p.z) - h.z + r);
        v3 m = mk(fmaxf(q.x, 0), fmaxf(q.y, 0), fmaxf(q.z, 0));
        return length(m) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f) - r;
    }
    if (kind == OB_BALL) {
        float k0 = length(mk(p.x / h.x, p.y / h.y, p.z / h.z));
        float k1 = length(mk(p.x / (h.x * h.x), p.y / (h.y * h.y), p.z / (h.z * h.z)));
        return k0 * (k0 - 1.0f) / fmaxf(k1, 1e-8f);
    }
    if (kind == OB_CYLINDER) {
        float a = sqrtf(p.x * p.x + p.z * p.z) - h.x + r, b = fabsf(p.y) - h.y + r;
        return fminf(fmaxf(a, b), 0.0f) + sqrtf(sq(fmaxf(a, 0.0f)) + sq(fmaxf(b, 0.0f))) - r;
    }
    if (kind == OB_CONE || kind == OB_PYRAMID) {
        float n = 1.0f / sqrtf(4.0f * h.y * h.y + h.x * h.x), nr = 2.0f * h.y * n, ny = h.x * n;
        float side;
        if (kind == OB_CONE) side = nr * sqrtf(p.x * p.x + p.z * p.z) + ny * (p.y - h.y);
        else side = nr * fmaxf(fabsf(p.x), fabsf(p.z)) + ny * (p.y - h.y);
        return fmaxf(side, -p.y - h.y);
    }
    const SpRef& ref = sc.refs[(int)o.f[32]];
    float d2 = ob_stencil2d(ref, p.x, p.y, h.x, h.y);
    float inflate = o.f[31];
    if (inflate > 0) {
        // The height comes from a blurred distance, so that no crease runs along the middle of a stroke.
        float reach = inflate * 0.45f, soft = d2 * 2.0f;
        for (int k = 0; k < 6; k++) {
            float angle = 1.0471976f * k;
            soft += ob_stencil2d(ref, p.x + reach * cosf(angle), p.y + reach * sinf(angle), h.x, h.y);
        }
        float t = clamp01(-(soft * 0.08f + d2 * 0.36f) / inflate);
        // A rounded rim: a thin edge would catch the light as a dark line.
        float rim = fminf(h.z * 0.3f, inflate * 0.4f);
        float half = fmaxf(h.z * sqrtf(t * (2.0f - t)), rim);
        float a = d2 + rim, b = fabsf(p.z) - half + rim;
        return (fminf(fmaxf(a, b), 0.0f) + sqrtf(sq(fmaxf(a, 0.0f)) + sq(fmaxf(b, 0.0f))) - rim) * 0.55f;
    }
    float a = d2 + r, b = fabsf(p.z) - h.z + r;
    return fminf(fmaxf(a, b), 0.0f) + sqrtf(sq(fmaxf(a, 0.0f)) + sq(fmaxf(b, 0.0f))) - r;
}

__device__ inline void ob_pose(const ObScene& sc, const ObItem& o, v3& at, float* axes) {
    float s = sc.time;
    at = mix(load3(o.f), load3(o.f + 12), s);
    for (int k = 0; k < 9; k++) axes[k] = o.f[3 + k] * (1.0f - s) + o.f[15 + k] * s;
}

__device__ inline bool ob_slab(v3 o, v3 inv, v3 lo, v3 hi, float tmax, float& t0, float& t1) {
    float ax = (lo.x - o.x) * inv.x, bx = (hi.x - o.x) * inv.x;
    float ay = (lo.y - o.y) * inv.y, by = (hi.y - o.y) * inv.y;
    float az = (lo.z - o.z) * inv.z, bz = (hi.z - o.z) * inv.z;
    t0 = fmaxf(fmaxf(fminf(ax, bx), fminf(ay, by)), fmaxf(fminf(az, bz), 0.0f));
    t1 = fminf(fminf(fmaxf(ax, bx), fmaxf(ay, by)), fminf(fmaxf(az, bz), tmax));
    return t0 <= t1;
}

__device__ inline float ob_safe(float d) { return fabsf(d) > 1e-8f ? d : (d < 0 ? -1e-8f : 1e-8f); }

// Distance along the ray to one object, or OB_MISS.
__device__ float ob_intersect(const ObScene& sc, int index, v3 ro, v3 rd, float tmax) {
    const ObItem& o = sc.items[index];
    v3 at;
    float axes[9];
    ob_pose(sc, o, at, axes);
    v3 p = ob_local(axes, ro - at), d = ob_local(axes, rd);
    v3 h = load3(o.f + 24);
    v3 inv = mk(1.0f / ob_safe(d.x), 1.0f / ob_safe(d.y), 1.0f / ob_safe(d.z));
    float t0, t1;
    if (!ob_slab(p, inv, h * -1.0f, h, tmax, t0, t1)) return OB_MISS;
    if ((int)o.f[27] == OB_BOX && o.f[30] <= 0.0f) return t0 > 1e-4f ? t0 : OB_MISS;
    float size = fmaxf(h.x, fmaxf(h.y, h.z)), eps = fmaxf(size * 0.0004f, 0.0002f);
    float t = t0;
    for (int i = 0; i < 128 && t <= t1; i++) {
        float s = ob_sdf(sc, o, p + d * t);
        if (s < eps) return t;
        t += fmaxf(s, eps * 0.5f);
    }
    return OB_MISS;
}

__device__ ObHit ob_trace(const ObScene& sc, v3 ro, v3 rd, float tmax) {
    ObHit hit = {tmax, -1};
    if (!sc.nodes) return hit;
    v3 inv = mk(1.0f / ob_safe(rd.x), 1.0f / ob_safe(rd.y), 1.0f / ob_safe(rd.z));
    int stack[48], top = 0;
    stack[top++] = 0;
    while (top) {
        const ObNode& n = sc.nodes[stack[--top]];
        float t0, t1;
        if (!ob_slab(ro, inv, load3(n.lo), load3(n.hi), hit.t, t0, t1)) continue;
        int a = (int)n.a, b = (int)n.b;
        if (b > 0) {
            for (int k = 0; k < b; k++) {
                float t = ob_intersect(sc, a + k, ro, rd, hit.t);
                if (t < hit.t) { hit.t = t; hit.item = a + k; }
            }
        } else if (top < 46) {
            stack[top++] = a;
            stack[top++] = -b;
        }
    }
    return hit;
}

__device__ v3 ob_normal(const ObScene& sc, int index, v3 world, v3& local) {
    const ObItem& o = sc.items[index];
    v3 at;
    float axes[9];
    ob_pose(sc, o, at, axes);
    local = ob_local(axes, world - at);
    v3 h = load3(o.f + 24);
    v3 n;
    if ((int)o.f[27] == OB_BOX && o.f[30] <= 0.0f) {
        v3 q = mk(local.x / h.x, local.y / h.y, local.z / h.z);
        float ax = fabsf(q.x), ay = fabsf(q.y), az = fabsf(q.z);
        n = ax > ay && ax > az ? mk(q.x > 0 ? 1 : -1, 0, 0) : (ay > az ? mk(0, q.y > 0 ? 1 : -1, 0) : mk(0, 0, q.z > 0 ? 1 : -1));
    } else {
        float e = fmaxf(fmaxf(h.x, fmaxf(h.y, h.z)) * 0.0015f, 0.0005f);
        float a = ob_sdf(sc, o, local + mk(e, -e, -e)), b = ob_sdf(sc, o, local + mk(-e, -e, e));
        float c = ob_sdf(sc, o, local + mk(-e, e, -e)), d = ob_sdf(sc, o, local + mk(e, e, e));
        n = unit(mk(a - b - c + d, -a - b + c + d, -a + b - c + d));
    }
    return unit(ob_world(axes, n));
}

// ---- light -------------------------------------------------------------------------------------------------

// What the camera sees where there is nothing: a soft gradient with a glow behind the subject.
__device__ inline v3 ob_backdrop(const ObScene& sc, float u, float v) {
    const float* g = sc.g;
    v3 c = mix(load3(g + 27), load3(g + 30), step(0.0f, 1.0f, v));
    float r = sq(u - 0.5f) * 3.0f + sq(v - 0.42f) * 4.0f;
    return c * (1.0f + g[33] * (expf(-r * 2.0f) - 0.35f));
}

// What reflections see: the sky and ground, three studio softboxes and the sun.
__device__ v3 ob_environment(const ObScene& sc, v3 d, float rough) {
    const float* g = sc.g;
    v3 c = mix(load3(g + 44), load3(g + 41), clamp01(d.y * 0.5f + 0.5f));
    float soft = 0.06f + rough * 0.6f;
    const float boxes[3][8] = {{-0.75f, 0.45f, 0.5f, 0.28f, 0.75f, 1.0f, 0.97f, 0.92f},
                               {0.85f, 0.2f, 0.35f, 0.16f, 0.9f, 0.82f, 0.88f, 1.0f},
                               {0.05f, 0.95f, -0.15f, 0.55f, 0.4f, 1.0f, 1.0f, 1.0f}};
    for (int i = 0; i < 3; i++) {
        v3 n = unit(mk(boxes[i][0], boxes[i][1], boxes[i][2]));
        float facing = dot(d, n);
        if (facing <= 0) continue;
        v3 side = unit(mk(n.z, 0.0f, -n.x)), up = sp_cross(n, side);
        float a = fabsf(dot(d, side)) / facing, b = fabsf(dot(d, up)) / facing;
        float m = (1.0f - step(boxes[i][3] - soft, boxes[i][3] + soft, a)) * (1.0f - step(boxes[i][4] - soft, boxes[i][4] + soft, b));
        c = c + mk(boxes[i][5], boxes[i][6], boxes[i][7]) * (m * g[53]);
    }
    v3 sun = load3(g + 34);
    c = c + load3(g + 37) * (powf(fmaxf(dot(d, sun), 0.0f), 2.0f / (soft * soft)) * 2.0f);
    return c;
}

__device__ float ob_visible(const ObScene& sc, v3 p, v3 jitter) {
    const float* g = sc.g;
    v3 l = unit(load3(g + 34) + jitter * g[40]);
    v3 o = p;
    float through = 1.0f;
    for (int i = 0; i < 3; i++) {
        ObHit h = ob_trace(sc, o, l, 1e4f);
        if (h.item < 0) return through;
        const ObMat& m = sc.mats[(int)sc.items[h.item].f[28]];
        if (m.f[5] <= 0.0f) return 0.0f;
        through *= 0.75f * m.f[5];
        o = o + l * (h.t + 2.0f * fmaxf(load3(sc.items[h.item].f + 24).z, load3(sc.items[h.item].f + 24).x));
    }
    return through;
}

// The surface colour and material at a hit; faces of stencils and boxes can show a texture.
__device__ v3 ob_albedo(const ObScene& sc, const ObItem& o, v3 local, float lod_bias, int& mat, float& textured) {
    mat = (int)o.f[28];
    textured = 0.0f;
    v3 h = load3(o.f + 24);
    int face = (int)o.f[29];
    int kind = (int)o.f[27];
    if (face >= 0 && (kind == OB_BOX || kind == OB_STENCIL)) {
        float depth = fabsf(local.z) - h.z;
        float bevel = fmaxf(o.f[30], h.z * 0.02f);
        bool on = depth > -bevel * 0.35f || (o.f[31] > 0 && fabsf(local.z) > h.z * 0.35f);
        if (on) mat = face;
    }
    const ObMat& m = sc.mats[mat];
    v3 c = load3(m.f);
    int tex = (int)m.f[8];
    if (tex >= 0) {
        const SpRef& ref = sc.refs[tex];
        SpTex t = {(const float4*)ref.data, ref.w, ref.h, ref.levels};
        float u = local.x / h.x * 0.5f + 0.5f, v = 0.5f - local.y / h.y * 0.5f;
        if (local.z < 0) u = 1.0f - u;
        float4 s = sp_trilinear(t, lod_bias, clamp01(u) * t.w, clamp01(v) * t.h);
        c = c * (1.0f - s.w) + mk(s.x, s.y, s.z);
        textured = 1.0f;
    }
    return c;
}

// A cheap shading for what is seen in a reflection or lights another surface.
__device__ v3 ob_simple(const ObScene& sc, v3 ro, v3 rd, ObHit h, u32& rng) {
    v3 p = ro + rd * h.t, local;
    v3 n = ob_normal(sc, h.item, p, local);
    if (dot(n, rd) > 0) n = n * -1.0f;
    int mat;
    float textured;
    v3 albedo = ob_albedo(sc, sc.items[h.item], local, 3.0f, mat, textured);
    const ObMat& m = sc.mats[mat];
    v3 sun = load3(sc.g + 34);
    float nl = fmaxf(dot(n, sun), 0.0f);
    float vis = nl > 0 ? ob_visible(sc, p + n * 0.002f, ob_sphere(rng)) : 0.0f;
    v3 ambient = mix(load3(sc.g + 44), load3(sc.g + 41), n.y * 0.5f + 0.5f);
    return albedo * (load3(sc.g + 37) * (nl * vis) + ambient * 0.8f) + albedo * m.f[7];
}

// Radiance arriving along a secondary ray.
__device__ v3 ob_secondary(const ObScene& sc, v3 ro, v3 rd, float rough, u32& rng, v3 behind) {
    const float* g = sc.g;
    ObHit h = ob_trace(sc, ro, rd, 1e4f);
    if (g[47] > 0 && rd.y < -1e-4f) {
        float t = (g[48] - ro.y) / rd.y;
        if (t > 0 && t < h.t) return behind * 0.85f;
    }
    if (h.item < 0) return ob_environment(sc, rd, rough);
    return ob_simple(sc, ro, rd, h, rng);
}

__device__ inline v3 ob_reflect(v3 d, v3 n) { return d - n * (2.0f * dot(d, n)); }

__device__ inline bool ob_refract(v3 d, v3 n, float eta, v3& out) {
    float c = -dot(d, n), k = 1.0f - eta * eta * (1.0f - c * c);
    if (k < 0) return false;
    out = d * eta + n * (eta * c - sqrtf(k));
    return true;
}

// Through a glass object from its front face: refracted in, marched to the far side, refracted out.
__device__ v3 ob_glass(const ObScene& sc, int index, v3 p, v3 d, v3 n, const ObMat& m, v3 tint, u32& rng, v3 behind) {
    const ObItem& o = sc.items[index];
    float eta = 1.0f / fmaxf(m.f[6], 1.01f);
    v3 dir;
    if (!ob_refract(d, n, eta, dir)) dir = ob_reflect(d, n);
    v3 at;
    float axes[9];
    ob_pose(sc, o, at, axes);
    v3 h = load3(o.f + 24);
    float size = fmaxf(h.x, fmaxf(h.y, h.z)), eps = fmaxf(size * 0.001f, 0.0005f), travelled = 0.0f;
    v3 pos = p - n * (eps * 4.0f);
    for (int bounce = 0; bounce < 3; bounce++) {
        for (int i = 0; i < 96; i++) {
            float s = -ob_sdf(sc, o, ob_local(axes, pos - at));
            if (s < 0) break;
            float step_length = fmaxf(s, eps);
            pos = pos + dir * step_length;
            travelled += step_length;
        }
        v3 local;
        v3 out_normal = ob_normal(sc, index, pos, local);
        v3 exit;
        if (ob_refract(dir, out_normal * -1.0f, m.f[6], exit)) {
            dir = unit(exit);
            break;
        }
        dir = ob_reflect(dir, out_normal * -1.0f);
        pos = pos + dir * (eps * 4.0f);
    }
    // Deeper glass takes more of the colour it does not have.
    v3 keep = mk(expf(-(1.0f - tint.x) * travelled * 2.5f / size), expf(-(1.0f - tint.y) * travelled * 2.5f / size),
                 expf(-(1.0f - tint.z) * travelled * 2.5f / size));
    v3 start = pos + dir * (eps * 6.0f);
    ObHit next = ob_trace(sc, start, dir, 1e4f);
    v3 seen;
    if (next.item >= 0 && next.item != index) seen = ob_simple(sc, start, dir, next, rng);
    else seen = behind * 0.8f + ob_environment(sc, dir, m.f[3]) * 0.25f;
    return seen * keep;
}

__device__ v3 ob_surface(const ObScene& sc, v3 ro, v3 rd, ObHit h, u32& rng, const ObSpread& spread, v3 behind, float footprint) {
    v3 p = ro + rd * h.t, local;
    v3 n = ob_normal(sc, h.item, p, local);
    if (dot(n, rd) > 0) n = n * -1.0f;
    const ObItem& o = sc.items[h.item];
    int mat;
    float textured;
    float lod = 0.0f;
    int face = (int)o.f[29];
    if (face >= 0 && (int)sc.mats[face].f[8] >= 0) {
        const SpRef& ref = sc.refs[(int)sc.mats[face].f[8]];
        lod = log2f(fmaxf(h.t * footprint * ref.w / (2.0f * o.f[24]), 1.0f));
    }
    v3 albedo = ob_albedo(sc, o, local, lod, mat, textured);
    const ObMat& m = sc.mats[mat];
    float rough = m.f[3], metal = m.f[4];
    v3 out_point = p + n * 0.0015f;
    float cosine = clamp01(-dot(rd, n));
    float edge = powf(1.0f - cosine, 5.0f);

    if (m.f[5] > 0.0f) {
        float f = 0.04f + 0.96f * edge;
        if (ob_rand(rng) < f) {
            v3 r = unit(ob_reflect(rd, n) + ob_sphere(rng) * (rough * rough));
            return ob_secondary(sc, out_point, r, rough, rng, behind);
        }
        v3 through = ob_glass(sc, h.item, p, rd, n, m, albedo, rng, behind);
        return mix(through, albedo * behind, 1.0f - m.f[5]);
    }

    v3 sun = load3(sc.g + 34), sun_color = load3(sc.g + 37);
    v3 lit = splat3(0);
    if (metal < 1.0f) {
        float nl = fmaxf(dot(n, sun), 0.0f);
        float vis = nl > 0 ? ob_visible(sc, out_point, spread.sun) : 0.0f;
        v3 bounce = unit(n + spread.room);
        ObHit next = ob_trace(sc, out_point, bounce, 1e4f);
        v3 around;
        if (sc.g[47] > 0 && bounce.y < 0 && (sc.g[48] - out_point.y) / bounce.y < next.t) {
            // Light from the floor, darker right under things.
            float t = (sc.g[48] - out_point.y) / bounce.y;
            around = load3(sc.g + 44) * clamp01(0.35f + t);
        } else if (next.item < 0) around = ob_environment(sc, bounce, 1.0f) * 0.85f;
        else around = ob_simple(sc, out_point, bounce, next, rng);
        lit = albedo * (sun_color * (nl * vis) + around) * (1.0f - metal);
    }
    // A screen shows its own picture and reflects only as glass does.
    v3 glow = albedo * m.f[7];
    if (m.f[7] > 0.0f && textured > 0) lit = lit * 0.0f;
    v3 f0 = mix(splat3(0.04f), albedo, metal);
    v3 fresnel = f0 + (splat3(1) - f0) * (edge * (1.0f - rough * 0.7f));
    v3 r = unit(ob_reflect(rd, n) + ob_sphere(rng) * (rough * rough));
    if (dot(r, n) < 0) r = ob_reflect(r, n);
    v3 mirror = ob_secondary(sc, out_point, r, rough, rng, behind);
    if (m.f[9] > 0) {
        v3 coat = ob_reflect(rd, n);
        mirror = mirror + ob_secondary(sc, out_point, coat, 0.0f, rng, behind) * (m.f[9] * (0.04f + 0.96f * edge) / fmaxf(fresnel.x, 0.04f));
    }
    return lit * (splat3(1) - fresnel * (1.0f - metal)) + mirror * fresnel + glow;
}

__device__ inline float ob_shoulder(float x) { return x < 0.8f ? x : 0.8f + 0.2f * (1.0f - expf(-(x - 0.8f) * 3.0f)); }

// f0 first sample, f1 samples of this pass, f2 samples in all, f3 aperture, f4 focus, f5 items, f6 seed.
// src: 64 floats of cameras and stage, then the materials; a: items, b: tree, c: textures and stencils, of which the
// first entry holds the accumulation buffer.
extern "C" __global__ void ob_render(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    ObScene sc;
    sc.g = (const float*)P->src;
    sc.items = (const ObItem*)P->a;
    sc.nodes = P->f[5] > 0 ? (const ObNode*)P->b : 0;
    sc.refs = (const SpRef*)P->c;
    sc.mats = (const ObMat*)((const float*)P->src + 64);
    const float* g = sc.g;
    u64 i = (u64)y * P->w + x;
    float* sum = (float*)sc.refs[0].data;
    v3 under = read3((const float*)P->dst, i);
    v3 total = splat3(0);
    int first = (int)P->f[0], count = (int)P->f[1];
    bool footage = g[52] > 0;
    u32 rng = (u32)x * 1973u + (u32)y * 9277u + (u32)P->f[6] * 26699u + (u32)first * 12345u + 1u;
    ob_rand(rng);
    for (int s = first; s < first + count; s++) {
        // A low-discrepancy pattern for the pixel, the lens and the shutter, turned by a hash per pixel.
        u32 place = (u32)x * 0x8da6b343u + (u32)y * 0xd8163841u + (u32)P->f[6] * 0xcb1ab31fu;
        float jx = fmodf(ob_rand(place) + s * 0.7548776662f, 1.0f), jy = fmodf(ob_rand(place) + s * 0.5698402909f, 1.0f);
        sc.time = fmodf(ob_rand(place) + s * 0.6180339887f, 1.0f);
        SpView view = sp_view(g, sc.time);
        float px = x + jx - 0.5f * P->w, py = 0.5f * P->h - (y + jy);
        v3 ro = view.eye, rd;
        float footprint;
        if (g[26] > 0) {
            float k = g[26] / P->h;
            ro = view.eye + view.right * (px * k) + view.up * (py * k);
            rd = view.forward;
            footprint = 0.0f;
        } else {
            rd = unit(view.forward * view.focal + view.right * px + view.up * py);
            footprint = 1.0f / view.focal;
            if (P->f[3] > 0) {
                float a = 6.2831853f * ob_rand(rng), r = sqrtf(ob_rand(rng)) * P->f[3] * 0.5f;
                v3 target = view.eye + rd * (P->f[4] / fmaxf(dot(rd, view.forward), 0.05f));
                ro = view.eye + view.right * (r * cosf(a)) + view.up * (r * sinf(a));
                rd = unit(target - ro);
            }
        }
        v3 behind = footage ? under : ob_backdrop(sc, (x + jx) / P->w, (y + jy) / P->h);
        // Interleaved gradient noise turns the even pattern differently in each pixel.
        float turn = fmodf(52.9829189f * fmodf(0.06711056f * x + 0.00583715f * y + 0.071f * P->f[6], 1.0f), 1.0f);
        ObSpread spread;
        spread.sun = ob_ball(fmodf(turn + s * 0.4142135624f, 1.0f), fmodf(turn * 7.13f + s * 0.7320508076f, 1.0f));
        spread.room = ob_ball(fmodf(turn * 3.71f + s * 0.2360679775f, 1.0f), fmodf(turn * 11.9f + s * 0.6457513111f, 1.0f));
        ObHit hit = ob_trace(sc, ro, rd, 1e4f);
        float floor_t = g[47] > 0 && rd.y < -1e-4f ? (g[48] - ro.y) / rd.y : -1.0f;
        if (hit.item >= 0 && !(floor_t > 0 && floor_t < hit.t)) {
            v3 c = ob_surface(sc, ro, rd, hit, rng, spread, behind, footprint);
            total = total + mk(ob_shoulder(c.x), ob_shoulder(c.y), ob_shoulder(c.z));
        } else if (floor_t > 0) {
            v3 q = ro + rd * floor_t + mk(0, 0.0015f, 0);
            float vis = ob_visible(sc, q, spread.sun);
            v3 up = unit(mk(0, 1, 0) + spread.room);
            ObHit near = ob_trace(sc, q, up, 1e4f);
            float open = near.item < 0 ? 1.0f : clamp01(near.t / 2.5f);
            float factor = clamp01(1.0f - g[49] * (1.0f - vis) - g[50] * (1.0f - open));
            v3 c = behind * factor;
            if (g[51] > 0) {
                v3 r = ob_reflect(rd, mk(0, 1, 0));
                ObHit image = ob_trace(sc, q, r, 1e4f);
                if (image.item >= 0) {
                    float fade = g[51] * (0.25f + 0.75f * powf(1.0f + rd.y, 3.0f)) * expf(-image.t / fmaxf(g[54], 0.01f));
                    c = mix(c, ob_simple(sc, q, r, image, rng), clamp01(fade));
                }
            }
            total = total + c;
        } else total = total + behind;
    }
    if (first > 0) total = total + read3(sum, i);
    if (first + count >= (int)P->f[2]) write3((float*)P->dst, i, total * (1.0f / P->f[2]));
    else write3(sum, i, total);
}

// The signed distance of an outline, in texels: a, i0 segments of four floats; the result is negative where the
// winding number is not zero.
extern "C" __global__ void ob_sdf_build(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float* s = (const float*)P->a;
    float px = x + 0.5f, py = y + 0.5f, best = 1e30f;
    int winding = 0;
    for (int k = 0; k < P->i0; k++) {
        float ax = s[4 * k], ay = s[4 * k + 1], bx = s[4 * k + 2], by = s[4 * k + 3];
        float ex = bx - ax, ey = by - ay, wx = px - ax, wy = py - ay;
        float h = clamp01((wx * ex + wy * ey) / fmaxf(ex * ex + ey * ey, 1e-12f));
        best = fminf(best, sq(wx - ex * h) + sq(wy - ey * h));
        if ((ay <= py) != (by <= py)) {
            float cross = ax + (py - ay) / (by - ay) * ex;
            if (cross > px) winding += by > ay ? 1 : -1;
        }
    }
    ((float*)P->dst)[(u64)y * P->w + x] = winding != 0 ? -sqrtf(best) : sqrtf(best);
}
