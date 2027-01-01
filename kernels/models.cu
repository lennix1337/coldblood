// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Indexed geometry, packed by model_bvh.blood. All distances are metres.
namespace film {
struct Params {
    Land land;
    Camera closing;
    int samples;
    float aperture, focus;
    const float *vertices, *faces, *nodes, *materials;
    const uchar4* pixels;
    float* accumulation;
    const float* environment;
    int env_w, env_h, count, lights;
    float sun_radius, emission, ambient, lamps[176];
};
struct Hit { float t, u, v; int face; };
struct Surface { v3 base, n, glow; float metal, rough, ao; };
const float pi = 3.14159265f;

__device__ inline v3 position(const float* v, float time) { return mix(load3(v),load3(v+3),time); }
__device__ inline float rand01(u32& seed) {
    seed += 0x9e3779b9u;
    return (mix32(seed) >> 8) * (1.0f / 16777216.0f);
}
__device__ inline v3 tangent(v3 n) {
    return unit(cross3(fabsf(n.y)<0.9f ? mk(0,1,0) : mk(1,0,0),n));
}
__device__ inline v3 disk(v3 n, float radius, u32& seed) {
    v3 x = tangent(n);
    float a = rand01(seed)*2*pi;
    return (x*cosf(a)+cross3(n,x)*sinf(a))*(radius*sqrtf(rand01(seed)));
}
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
    const uchar4* src = p.pixels+(int)map[0]+65536*(int)map[1];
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
__device__ inline float coord(const float* a, const float* b, const float* c, int k, float u, float v) {
    return a[k]+(b[k]-a[k])*u+(c[k]-a[k])*v;
}
__device__ inline bool box(const float* node, v3 o, v3 inv, float limit) {
    v3 a = (load3(node)-o)*inv, b = (load3(node+3)-o)*inv;
    float near_t = fmaxf(fminf(a.x,b.x),fmaxf(fminf(a.y,b.y),fminf(a.z,b.z)));
    float far_t = fminf(fmaxf(a.x,b.x),fminf(fmaxf(a.y,b.y),fmaxf(a.z,b.z)));
    return far_t >= fmaxf(near_t,0.0f) && near_t < limit;
}

// Stochastic alpha coverage gives BLEND the same transmittance on camera and shadow rays.
__device__ __noinline__ Hit trace(const Params& p, v3 o, v3 d, float limit, float time, u32& seed, bool any) {
    Hit hit = {limit,0,0,-1};
    v3 inv = mk(1.0f/(d.x==0 ? 1e-30f : d.x),1.0f/(d.y==0 ? 1e-30f : d.y),1.0f/(d.z==0 ? 1e-30f : d.z));
    for (int i=0; i<p.count;) {
        const float* node = p.nodes+9*i;
        if (!box(node,o,inv,hit.t)) { i=(int)node[8]; continue; }
        ++i;
        for (int j=0; j<(int)node[7]; ++j) {
            int f = (int)node[6]+j;
            const float* face = p.faces+4*f;
            const float* a = p.vertices+12*(int)face[0];
            const float* b = p.vertices+12*(int)face[1];
            const float* c = p.vertices+12*(int)face[2];
            v3 origin = position(a,time), e = position(b,time)-origin, g = position(c,time)-origin;
            v3 h = cross3(d,g), s = o-origin;
            float det = dot(e,h);
            if (fabsf(det)<1e-12f) continue;
            float u = dot(s,h)/det;
            if (u<0 || u>1) continue;
            v3 q = cross3(s,e);
            float v = dot(d,q)/det, t = dot(g,q)/det;
            if (v<0 || u+v>1 || t<=0.00005f || t>=hit.t) continue;
            const float* mat = p.materials+32*(int)face[3];
            if (mat[9]!=-1) {
                float alpha = mat[3]*texture_at(p,mat+12,coord(a,b,c,9,u,v),coord(a,b,c,10,u,v)).w;
                if (mat[9]==-2 ? rand01(seed)>=alpha : alpha<mat[9]) continue;
            }
            hit = {t,u,v,f};
            if (any) return hit;
        }
    }
    return hit;
}

__device__ inline float linear_channel(float c) {
    return c<=0.04045f ? c/12.92f : powf((c+0.055f)/1.055f,2.4f);
}
__device__ inline v3 linear(float4 c) {
    return mk(linear_channel(c.x),linear_channel(c.y),linear_channel(c.z));
}
__device__ __noinline__ Surface surface(const Params& p, Hit hit, v3 d, float time) {
    const float* face = p.faces+4*hit.face;
    const float* a = p.vertices+12*(int)face[0];
    const float* b = p.vertices+12*(int)face[1];
    const float* c = p.vertices+12*(int)face[2];
    const float* mat = p.materials+32*(int)face[3];
    float u = coord(a,b,c,9,hit.u,hit.v), v = coord(a,b,c,10,hit.u,hit.v);
    v3 origin = position(a,time), e = position(b,time)-origin, g = position(c,time)-origin;
    v3 n = load3(a+6)*(1-hit.u-hit.v)+load3(b+6)*hit.u+load3(c+6)*hit.v;
    n = dot(n,n)>1e-9f ? unit(n) : unit(cross3(e,g));
    if (mat[26]>0) {
        float4 m = texture_at(p,mat+24,u,v);
        float det = (b[9]-a[9])*(c[10]-a[10])-(c[9]-a[9])*(b[10]-a[10]);
        if (fabsf(det)>1e-12f) {
            v3 t = (e*(c[10]-a[10])-g*(b[10]-a[10]));
            t = unit(t-n*dot(t,n))*(det<0 ? -1.0f : 1.0f);
            v3 bitangent = cross3(n,t)*(det*dot(n,cross3(e,g))<0 ? -1.0f : 1.0f);
            n = unit((t*(2*m.x-1)+bitangent*(2*m.y-1))*mat[10]+n*(2*m.z-1));
        }
    }
    if (dot(n,d)>0) n=n*(-1);
    float4 mr = texture_at(p,mat+16,u,v);
    v3 base = load3(mat)*linear(texture_at(p,mat+12,u,v));
    v3 glow = load3(mat+4)*linear(texture_at(p,mat+20,u,v))*p.emission;
    float ao = 1-mat[11]*(1-texture_at(p,mat+28,u,v).x);
    return {base,n,glow,mat[7]*mr.z,fmaxf(0.055f,mat[8]*mr.y),ao};
}

__device__ inline v3 background(const Params& p, v3 d) {
    if (!p.environment) return sky(p.land,(const float*)p.land.lattice,d);
    float u = (atan2f(d.z,d.x)/(2*pi)+0.5f)*p.env_w;
    float v = acosf(clampf(d.y,-1,1))*(p.env_h-1)/pi;
    int x = min((int)u,p.env_w-1), y = min((int)v,p.env_h-1);
    int nx = (x+1)%p.env_w, ny = min(y+1,p.env_h-1);
    v3 a = mix(read3(p.environment,y*p.env_w+x),read3(p.environment,y*p.env_w+nx),u-x);
    v3 b = mix(read3(p.environment,ny*p.env_w+x),read3(p.environment,ny*p.env_w+nx),u-x);
    return mix(a,b,v-y);
}
__device__ inline v3 fresnel(v3 f0, float cosine) {
    return mix(f0,splat3(1),powf(1-clamp01(cosine),5));
}
__device__ inline float smith(float cosine, float k) { return cosine/(cosine*(1-k)+k); }

// GGX with Schlick-Smith masking. The engine's sun colour is irradiance divided by pi.
__device__ inline v3 brdf(Surface s, v3 view, v3 l) {
    float nv = fmaxf(0.001f,dot(s.n,view)), nl = clamp01(dot(s.n,l));
    v3 h = unit(view+l);
    float nh = clamp01(dot(s.n,h)), a2 = sq(sq(s.rough));
    float distribution = a2 / sq(1+(a2-1)*nh*nh);
    float k = sq(s.rough+1)*0.125f;
    v3 f = fresnel(mix(splat3(0.04f),s.base,s.metal),dot(h,view));
    v3 specular = f*(distribution*smith(nv,k)*smith(nl,k)/(4*nv));
    return (splat3(1)-f)*s.base*((1-s.metal)*nl)+specular;
}

__device__ __noinline__ v3 lighting(const Params& p, Surface s, v3 o, v3 view, float time, u32& seed, bool ground) {
    v3 total = splat3(0);
    for (int i=ground ? 0 : -1; i<p.lights; ++i) {
        float distance = 1e8f;
        v3 l, energy;
        if (i<0) {
            v3 sun = load3(p.land.sun);
            l = unit(sun+disk(sun,p.sun_radius,seed));
            energy = load3(p.land.sun_color);
        } else {
            const float* lamp = p.lamps+11*i;
            v3 axis = load3(lamp+6);
            v3 delta = load3(lamp)-o;
            if (lamp[9]>0) delta = delta+disk(axis,lamp[9],seed);
            distance = length(delta);
            l = unit(delta);
            float emission = lamp[9]>0 ? clamp01(-dot(axis,l)) : 1;
            if (lamp[10]>-1) emission *= step(lamp[10],fminf(lamp[10]+0.08f,1.0f),-dot(axis,l));
            energy = load3(lamp+3)*(emission/fmaxf(sq(distance),0.0001f));
        }
        if (dot(s.n,l)<=0 || dot(energy,energy)<1e-9f) continue;
        if (trace(p,o,l,distance,time,seed,true).face>=0) continue;
        if (i<0 && p.land.near_height) energy=energy*shadow(p.land,(const float*)p.land.cast_height,o,l);
        total = total+energy*(ground ? splat3(dot(s.n,l)) : brdf(s,view,l));
    }
    return total;
}

__device__ __noinline__ v3 paint(const Params& p, Hit hit, v3 pos, v3 d, float time, u32& seed) {
    Surface s = surface(p,hit,d,time);
    v3 o = pos+s.n*0.00025f, view = d*(-1);
    v3 direct = lighting(p,s,o,view,time,seed,false);
    v3 xy = disk(s.n,1,seed);
    v3 diffuse = xy+s.n*sqrtf(fmaxf(0,1-dot(xy,xy)));
    Hit occ = trace(p,o,diffuse,1.2f,time,seed,false);
    float ao = s.ao*(occ.face<0 ? 1 : 0.24f+0.76f*occ.t/1.2f);
    v3 ambient = p.environment ? background(p,diffuse) :
        (load3(p.land.zenith)*0.8f+load3(p.land.horizon)*0.5f)*(0.55f+0.45f*s.n.y);
    v3 reflected = d+s.n*(2*dot(s.n,view));
    v3 glossy = unit(reflected+disk(reflected,sq(s.rough),seed));
    v3 radiance = background(p,glossy);
    if (dot(glossy,s.n)>0) {
        Hit bounce = trace(p,o,glossy,1e6f,time,seed,false);
        if (bounce.face>=0) {
            Surface b = surface(p,bounce,glossy,time);
            radiance = b.glow+b.base*(ambient+load3(p.land.sun_color)*clamp01(dot(b.n,load3(p.land.sun))));
        }
    }
    v3 f = fresnel(mix(splat3(0.04f),s.base,s.metal),dot(view,s.n));
    v3 indirect = (splat3(1)-f)*s.base*ambient*(1-s.metal)+f*radiance*(1-0.65f*s.rough);
    return s.glow+direct+indirect*(ao*p.ambient);
}

__device__ __noinline__ v3 landscape(const Params& p, v3 o, v3 d, float t, float time, u32& seed) {
    const Land& l = p.land;
    const float* grid = (const float*)l.near_height;
    v3 pos = o+d*t;
    if (height(l,grid,pos.x,pos.z)<(t>180 ? 0.5f : 0.06f)) return water(l,grid,o,d,t);
    v3 sun = load3(l.sun);
    v3 point = pos+mk(0,0.002f,0);
    float vis = trace(p,point,unit(sun+disk(sun,p.sun_radius,seed)),1e8f,time,seed,true).face<0 ? 1 : 0;
    Surface ground = {};
    ground.n = mk(0,1,0);
    v3 fill = lighting(p,ground,point,d*(-1),time,seed,true);
    v3 xy = disk(ground.n,1,seed);
    Hit occ = trace(p,point,xy+ground.n*sqrtf(fmaxf(0,1-dot(xy,xy))),0.45f,time,seed,false);
    float ao = occ.face<0 ? 1 : 0.35f+0.65f*occ.t/0.45f;
    return shade(l,grid,(const float*)l.near_material,(const float*)l.cast_height,pos,t,vis,fill)*ao;
}

__device__ inline v3 sample(const Params& p, v3 o, v3 d, float time, u32& seed, float& depth) {
    const Land& l = p.land;
    float ground = l.near_height ? march(l,(const float*)l.near_height,o,d,true) : -1;
    bool terrain = ground>=0 && ground<9000;
    Hit hit = trace(p,o,d,terrain ? ground : 1e9f,time,seed,false);
    depth = hit.t*dot(d,load3(l.cam.forward));
    v3 color;
    if (hit.face>=0) color = paint(p,hit,o+d*hit.t,d,time,seed);
    else if (terrain) color = landscape(p,o,d,ground,time,seed);
    else color = background(p,d);
    if (l.fog_density<=0) return color;
    float dist = fminf(hit.t,9000.0f);
    float trans = expf(-fmaxf(l.fog_falloff==0 ? l.fog_density*dist : fog_depth(l,o.y,d.y,dist),0.0f));
    if (hit.face<0 && !terrain) trans=1-(1-trans)*(1-step(0,0.22f,d.y));
    v3 haze = load3(l.fog)+load3(l.sun_color)*(0.12f*powf(clamp01(dot(d,load3(l.sun))),8));
    return mix(haze,color,trans);
}
} // namespace film

extern "C" __global__ void models(const film::Params* params) {
    using namespace film;
    const Params& p = *params;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    int w = p.land.w, h = p.land.h;
    if (x>=w || y>=h) return;
    int i = y*w+x;
    const Camera& a = p.land.cam;
    const Camera& b = p.closing;
    v3 sum = splat3(0);
    float closest = 1e9f;
    // The sequence is fixed in pixel space. No history or jitter from an earlier shot.
    u32 pixel = mix32(i+1337);
    float rotation = rand01(pixel);
    for (int s=0; s<p.samples; ++s) {
        u32 seed = mix32(pixel+s*0xa511e9b3u);
        float time = (s+rand01(seed))/p.samples;
        v3 eye = mix(load3(a.eye),load3(b.eye),time);
        v3 forward = unit(mix(load3(a.forward),load3(b.forward),time));
        v3 right = unit(mix(load3(a.right),load3(b.right),time));
        v3 up = unit(cross3(right,forward));
        float dx = x+rand01(seed)-0.5f*w, dy = 0.5f*h-y-rand01(seed);
        float focal = a.focal+(b.focal-a.focal)*time;
        v3 target = (forward+(right*dx+up*dy)*(1/focal))*p.focus;
        float angle = 2*pi*(rotation+s*0.61803399f);
        float r = p.aperture*sqrtf(rand01(seed));
        v3 lens = (right*cosf(angle)+up*sinf(angle))*r;
        float depth;
        v3 color = film::sample(p,eye+lens,unit(target-lens),time,seed,depth);
        closest = fminf(closest,depth);
        sum = sum+color;
    }
    write3(p.accumulation,i,sum*(1.0f/p.samples));
    ((float*)p.land.depth)[i] = closest;
}

// Spatial cross-bilateral resolve. Never mix neighbouring frames, even for the same camera.
extern "C" __global__ void model_filter(const film::Params* p) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    int w = p->land.w, h = p->land.h;
    if (x>=w || y>=h) return;
    int i = y*w+x;
    const float* z = (const float*)p->land.depth;
    v3 center = read3(p->accumulation,i), total = splat3(0);
    float weight = 0;
    for (int v=-2; v<=2; ++v) for (int u=-2; u<=2; ++u) {
        int j = min(h-1,max(0,y+v))*w+min(w-1,max(0,x+u));
        v3 color = read3(p->accumulation,j);
        float delta = dot(color-center,color-center)/(0.004f+dot(center,center));
        float k = expf(-0.36f*(u*u+v*v)-fabsf(z[i]-z[j])*80/fmaxf(1,z[i])-delta*5);
        total = total+color*k;
        weight += k;
    }
    write3((float*)p->land.color,i,total*(1/weight));
}
