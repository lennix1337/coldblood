// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Instanced triangles in two levels of surface-area trees, packed by model_bvh.blood. All distances are metres.
namespace film {
struct Params {
    Land land;
    Camera closing;
    int samples, first, batch, bounces;
    float aperture, focus, blades, blade_turn, cat_eye, clamp;
    const float4 *nodes, *triangles;
    const float *faces, *vertices, *instances, *materials;
    const uchar4* pixels;
    const float *environment, *env_cdf, *emitters;
    float *table, *sum, *excess, *albedo, *normal, *wire;
    const float* code;
    int code_w, code_h; float code_y, code_gain;
    int env_w, env_h, root, lights, emitter_count;
    float emitter_total, env_total, env_turn, env_gain, sun_radius, emission, env_tint[3];
    float haze[8];    // density, forward scattering, drift time, unevenness, colour, nearest distance
    float reveal[8];  // pivot, clay front, wire front, code front, width, opacity of the lines
    float motes[10];  // corner and size of their box, how many, their radius, brightness, shutter time
    float lamps[320];
    float dust;       // settled on what faces up, 0 to 1
};
struct Hit { float t, u, v; int face, instance; };
const float pi = 3.14159265f;

__device__ inline u32 hash2(u32 a, u32 b) { return mix32(a ^ (b*0x9e3779b9u+0x7f4a7c15u)); }

// Sobol points, Owen-scrambled by hashing (Burley 2020). Each call takes a new padded pair of dimensions.
struct Rng { u32 seed, index, pair; };
__device__ inline u32 scramble(u32 x, u32 seed) {
    x = __brev(x);
    x += seed; x ^= x*0x6c50b47cu; x ^= x*0xb82f1e52u; x ^= x*0xc7afe638u; x ^= x*0x8d22f6e6u;
    return __brev(x);
}
__device__ inline float unit_float(u32 x) { return (x>>8)*(1.0f/16777216.0f); }
__device__ inline float2 rand2(Rng& r) {
    u32 key = hash2(r.seed,r.pair++);
    u32 i = scramble(r.index,key) & 0xffffu;
    u32 y = 0;
    for (u32 v=1u<<31, k=i; k; k>>=1, v^=v>>1) if (k&1) y ^= v;
    return make_float2(unit_float(scramble(__brev(i),hash2(key,1))),unit_float(scramble(y,hash2(key,2))));
}
__device__ inline float rand1(Rng& r) { return rand2(r).x; }

__device__ inline float4 texel(const uchar4* src, int i) {
    uchar4 c = src[i];
    return make_float4(c.x,c.y,c.z,c.w);
}
__device__ inline float4 blend4(float4 a, float4 b, float u) {
    return make_float4(a.x+(b.x-a.x)*u, a.y+(b.y-a.y)*u, a.z+(b.z-a.z)*u, a.w+(b.w-a.w)*u);
}
__device__ inline float4 texture_at(const Params& p, const float* map, float u, float v) {
    int w = (int)map[2], h = (int)map[3];
    if (!w) return make_float4(1,1,1,1);
    const uchar4* src = p.pixels+(u64)map[0]+65536ull*(u64)map[1];
    float x = (u-floorf(u))*w-0.5f, y = (v-floorf(v))*h-0.5f;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float fx = x-x0, fy = y-y0;
    if (x0 < 0) x0 += w;
    if (y0 < 0) y0 += h;
    int x1 = x0+1==w ? 0 : x0+1, y1 = y0+1==h ? 0 : y0+1;
    float4 a = blend4(texel(src,y0*w+x0),texel(src,y0*w+x1),fx);
    float4 b = blend4(texel(src,y1*w+x0),texel(src,y1*w+x1),fx);
    float4 c = blend4(a,b,fy);
    return make_float4(c.x/255,c.y/255,c.z/255,c.w/255);
}

// Instance: world to object at both shutter ends (3x4 rows each), tree root, distance to its closing triangles.
const int instance_size = 28, material_size = 64, vertex_size = 9;
__device__ inline void rows(const float* m, float time, float* r) {
    for (int i=0; i<12; ++i) r[i] = m[i]+(m[12+i]-m[i])*time;
}
__device__ inline v3 turn(const float* r, v3 d) {
    return mk(r[0]*d.x+r[1]*d.y+r[2]*d.z, r[4]*d.x+r[5]*d.y+r[6]*d.z, r[8]*d.x+r[9]*d.y+r[10]*d.z);
}
__device__ inline v3 turn_back(const float* r, v3 n) {
    return mk(r[0]*n.x+r[4]*n.y+r[8]*n.z, r[1]*n.x+r[5]*n.y+r[9]*n.z, r[2]*n.x+r[6]*n.y+r[10]*n.z);
}
__device__ inline v3 place(const float* r, v3 o) { return turn(r,o)+mk(r[3],r[7],r[11]); }
__device__ inline v3 inverse(v3 d) {
    return mk(1.0f/(fabsf(d.x)<1e-20f ? 1e-20f : d.x),1.0f/(fabsf(d.y)<1e-20f ? 1e-20f : d.y),1.0f/(fabsf(d.z)<1e-20f ? 1e-20f : d.z));
}
__device__ inline float schlick(float f0, float cosine) {
    float x = 1-clamp01(cosine);
    return f0+(1-f0)*x*x*x*x*x;
}
__device__ inline void corner_uv(const Params& p, int face, float u, float v, const float* mat, float& s, float& t) {
    const float* f = p.faces+4*face;
    const float* a = p.vertices+vertex_size*(int)f[0]+3;
    const float* b = p.vertices+vertex_size*(int)f[1]+3;
    const float* c = p.vertices+vertex_size*(int)f[2]+3;
    float x = a[0]+(b[0]-a[0])*u+(c[0]-a[0])*v, y = a[1]+(b[1]-a[1])*u+(c[1]-a[1])*v;
    s = mat[52]*x+mat[53]*y+mat[56];
    t = mat[54]*x+mat[55]*y+mat[57];
}

// With `light`, this is a shadow ray: it stops at the first opaque surface and takes the tint of the glass it crosses,
// and reports glass that bends light as instance -2.
__device__ __noinline__ bool trace(const Params& p, v3 o, v3 d, float limit, float time, u32& seed, Hit& hit, v3* light) {
    const int mark = 0x7fffffff;
    int stack[56];
    int top = 0;
    stack[top++] = mark;
    hit.t = limit; hit.face = hit.instance = -1;
    v3 ro = o, rd = d, inv = inverse(d);
    int node = p.root, instance = -1, closing = 0;
    while (true) {
        while (node>=0 && node!=mark) {
            float4 a = p.nodes[4*node], b = p.nodes[4*node+1], c = p.nodes[4*node+2];
            int2 child = *(const int2*)(p.nodes+4*node+3);
            float ax = (a.x-ro.x)*inv.x, aX = (a.y-ro.x)*inv.x, ay = (a.z-ro.y)*inv.y, aY = (a.w-ro.y)*inv.y;
            float bx = (b.x-ro.x)*inv.x, bX = (b.y-ro.x)*inv.x, by = (b.z-ro.y)*inv.y, bY = (b.w-ro.y)*inv.y;
            float az = (c.x-ro.z)*inv.z, aZ = (c.y-ro.z)*inv.z, bz = (c.z-ro.z)*inv.z, bZ = (c.w-ro.z)*inv.z;
            float a0 = fmaxf(fmaxf(fminf(ax,aX),fminf(ay,aY)),fmaxf(fminf(az,aZ),0.0f));
            float a1 = fminf(fminf(fmaxf(ax,aX),fmaxf(ay,aY)),fminf(fmaxf(az,aZ),hit.t));
            float b0 = fmaxf(fmaxf(fminf(bx,bX),fminf(by,bY)),fmaxf(fminf(bz,bZ),0.0f));
            float b1 = fminf(fminf(fmaxf(bx,bX),fmaxf(by,bY)),fminf(fmaxf(bz,bZ),hit.t));
            bool ha = a0<=a1*1.0000004f, hb = b0<=b1*1.0000004f;
            if (ha && hb) {
                bool swap = b0<a0;
                node = swap ? child.y : child.x;
                stack[top++] = swap ? child.x : child.y;
            } else if (ha) node = child.x;
            else if (hb) node = child.y;
            else node = stack[--top];
        }
        if (node==mark) {
            if (instance<0) break;
            // Leave the instance: back to the world ray.
            instance = -1;
            ro = o; rd = d; inv = inverse(d);
            node = stack[--top];
            continue;
        }
        int leaf = ~node, start = leaf>>3, count = (leaf&7)+1;
        if (instance<0) {
            instance = start;
            const float* m = p.instances+instance_size*instance;
            float r[12];
            rows(m,time,r);
            ro = place(r,o); rd = turn(r,d); inv = inverse(rd);
            closing = (int)m[25];
            stack[top++] = mark;
            node = (int)m[24];
            continue;
        }
        for (int face=start; face<start+count; ++face) {
            float4 a = p.triangles[3*face], e = p.triangles[3*face+1], g = p.triangles[3*face+2];
            if (closing) {
                a = blend4(a,p.triangles[3*(face+closing)],time);
                e = blend4(e,p.triangles[3*(face+closing)+1],time);
                g = blend4(g,p.triangles[3*(face+closing)+2],time);
            }
            v3 e1 = mk(e.x,e.y,e.z), e2 = mk(g.x,g.y,g.z), h = cross3(rd,e2), s = ro-mk(a.x,a.y,a.z);
            float det = dot(e1,h);
            if (det==0) continue;
            float inv_det = 1/det, u = dot(s,h)*inv_det;
            if (u<0 || u>1) continue;
            v3 q = cross3(s,e1);
            float v = dot(rd,q)*inv_det, t = dot(e2,q)*inv_det;
            if (v<0 || u+v>1 || t<=0 || t>=hit.t) continue;
            if (e.w>0) {
                const float* mat = p.materials+material_size*(int)a.w;
                float mu, mv;
                corner_uv(p,face,u,v,mat,mu,mv);
                float4 c = texture_at(p,mat+12,mu,mv);
                if (mat[9]!=-1) {
                    float alpha = mat[3]*c.w;
                    seed += 0x9e3779b9u;
                    if (mat[9]==-2 ? unit_float(mix32(seed))>=alpha : alpha<mat[9]) continue;
                }
                if (light && mat[32]>0) {
                    float f = schlick(0.04f,fabsf(det)/fmaxf(length(cross3(e1,e2))*length(rd),1e-20f));
                    if (mat[34]<=0) f = 2*f/(1+f);
                    *light = *light*(load3(mat)*(mat[32]*(1-f)));
                    if (mat[34]>0) hit.instance = -2;
                    continue;
                }
            }
            if (light) { *light = splat3(0); return true; }
            hit.t = t; hit.u = u; hit.v = v; hit.face = face; hit.instance = instance;
        }
        node = stack[--top];
    }
    return hit.face>=0;
}
__device__ inline v3 visible(const Params& p, v3 o, v3 d, float limit, float time, u32& seed) {
    Hit hit;
    v3 light = splat3(1);
    trace(p,o,d,limit,time,seed,hit,&light);
    return light;
}
} // namespace film
