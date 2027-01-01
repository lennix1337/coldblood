// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// The path tracer: camera, bounces, light in the air, and the passes around the denoiser.
namespace film {
// What the denoiser is told about the first surface seen, with any glass in front of it looked through.
struct Seen { v3 albedo, normal, wire; float depth; };

__device__ inline float phase(float cosine, float g) {
    return (1-g*g)/(4*pi*powf(fmaxf(1+g*g-2*g*cosine,1e-4f),1.5f));
}
__device__ inline float wisps(const Params& p, v3 a) {
    if (p.haze[3]<=0) return 1;
    const float* lattice = (const float*)p.land.lattice;
    float t = p.haze[2];
    // The air folds: one slow field bends the finer one into curls.
    float q = fbm(lattice,a.x*2.1f+a.y*1.3f+t*0.11f,a.z*2.1f-a.y*0.9f+t*0.05f,4)-0.5f;
    float n = 0.5f+q*0.45f+(fbm(lattice,a.x*4.9f-a.z*2.9f+q*3.5f,a.y*5.3f-t*0.16f+q*2.5f,4)-0.5f)*0.65f;
    return fmaxf(0,1+p.haze[3]*(n-0.5f)*5);
}
// Single scattering along one segment: one point towards a lamp, one towards the sun and the surroundings.
__device__ __noinline__ v3 air(const Params& p, v3 o, v3 d, float far, float time, Rng& rng, u32& seed) {
    v3 total = splat3(0);
    float sigma = p.haze[0], g = p.haze[1];
    if (p.lights>0) {
        float2 pick = rand2(rng);
        const float* lamp = p.lamps+lamp_size*min((int)(pick.x*p.lights),p.lights-1);
        float lo = p.haze[7], hi = far;
        v3 from = o-load3(lamp), axis = load3(lamp+6);
        float tx = lamp[11], ty = lamp[12];
        if (tx<=0 && lamp[10]>0.1f) tx = ty = sqrtf(1-sq(lamp[10]))/lamp[10];
        if (tx>0) {
            v3 right = unit(cross3(axis,fabsf(axis.y)>0.999f ? mk(1,0,0) : mk(0,1,0))), up = cross3(right,axis);
            float z = dot(from,axis), dz = dot(d,axis), x = dot(from,right), dx = dot(d,right), y = dot(from,up), dy = dot(d,up);
            float a[4] = {tx*z-x,tx*z+x,ty*z-y,ty*z+y}, b[4] = {tx*dz-dx,tx*dz+dx,ty*dz-dy,ty*dz+dy};
            for (int i=0; i<4; ++i) {
                a[i] += lamp[9];
                if (fabsf(b[i])<1e-9f) { if (a[i]<0) hi = -1; continue; }
                float t = -a[i]/b[i];
                if (b[i]>0) lo = fmaxf(lo,t); else hi = fminf(hi,t);
            }
        }
        if (hi>lo) {
            // Samples crowd where the ray passes closest to the lamp.
            float nearest = -dot(from,d), gap = fmaxf(length(from+d*nearest),1e-4f);
            float a = atanf((lo-nearest)/gap), b = atanf((hi-nearest)/gap);
            float s = gap*tanf(a+(b-a)*pick.y), t = nearest+s, density = gap/((b-a)*(gap*gap+s*s));
            v3 at = o+d*t, l;
            float distance, unused;
            v3 light = lamp_sample(p,lamp,at,rand2(rng),l,distance,unused);
            if (top_channel(light)>0)
                total = light*visible(p,at,l,distance*0.9995f,time,seed)*(wisps(p,at)*sigma*phase(dot(l,d),g)*expf(-sigma*t)*p.lights/density);
        }
    }
    v3 sun = load3(p.land.sun_color);
    bool sunny = top_channel(sun)>0, open = p.env_total>0 && p.env_gain>0;
    if (sunny || open) {
        float reach = fminf(far,1e4f), share = 1-expf(-sigma*reach);
        float t = -logf(1-rand1(rng)*share)/sigma;
        v3 at = o+d*t;
        share *= wisps(p,at);
        if (sunny) {
            Basis b = basis(load3(p.land.sun));
            float2 r = rand2(rng);
            float q = p.sun_radius*sqrtf(r.y);
            v3 l = unit(b.z+b.x*(q*cosf(2*pi*r.x))+b.y*(q*sinf(2*pi*r.x)));
            total = total+sun*visible(p,at,l,1e9f,time,seed)*(pi*phase(dot(l,d),g)*share);
        }
        if (open) {
            v3 l = background_sample(p,rand2(rng),rand2(rng));
            float density = background_density(p,l);
            if (density>0) total = total+background(p,l)*visible(p,at,l,1e9f,time,seed)*(phase(dot(l,d),g)*share/density);
        }
    }
    return total*load3(p.haze+4);
}

__device__ v3 landscape(const Params& p, v3 o, v3 d, float t, float time, Rng& rng, u32& seed) {
    const Land& l = p.land;
    const float* grid = (const float*)l.near_height;
    v3 pos = o+d*t;
    if (height(l,grid,pos.x,pos.z)<(t>180 ? 0.5f : 0.06f)) return water(l,grid,o,d,t);
    v3 point = pos+mk(0,0.002f,0), fill = splat3(0);
    float2 r = rand2(rng);
    Basis b = basis(load3(l.sun));
    float q = p.sun_radius*sqrtf(r.y);
    float vis = luma(visible(p,point,unit(b.z+b.x*(q*cosf(2*pi*r.x))+b.y*(q*sinf(2*pi*r.x))),1e8f,time,seed));
    for (int i=0; i<p.lights; ++i) {
        v3 dir;
        float distance, unused;
        v3 light = lamp_sample(p,p.lamps+lamp_size*i,point,rand2(rng),dir,distance,unused)*(1/pi);
        if (dir.y>0 && top_channel(light)>1e-5f) fill = fill+light*visible(p,point,dir,distance*0.9995f,time,seed)*dir.y;
    }
    r = rand2(rng);
    Hit near_by;
    bool closed = trace(p,point,mk(sqrtf(r.x)*cosf(2*pi*r.y),sqrtf(1-r.x),sqrtf(r.x)*sinf(2*pi*r.y)),0.45f,time,seed,near_by,0);
    return shade(l,grid,(const float*)l.near_material,(const float*)l.cast_height,pos,t,vis,fill)*(closed ? 0.35f+0.65f*near_by.t/0.45f : 1.0f);
}

__device__ inline void drawn_state(const Params& p, const Hit& hit, v3 o, v3 d, float focal, Seen& seen) {
    bool solid = hit.face>=0;
    v3 pos = o+d*(solid ? hit.t : 60.0f);
    float angle = atan2f(pos.z-p.reveal[2],pos.x-p.reveal[0]);
    float line = 0, wired = step(0,p.reveal[6],p.reveal[4]-angle);
    if (solid && wired>0) {
        float r[12];
        rows(p.instances+instance_size*hit.instance,0,r);
        float scale = 1/sqrtf(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
        float4 a = p.triangles[3*hit.face+1], b = p.triangles[3*hit.face+2];
        v3 e1 = mk(a.x,a.y,a.z)*scale, e2 = mk(b.x,b.y,b.z)*scale;
        float area = length(cross3(e1,e2)), w = 1-hit.u-hit.v;
        float edge = fminf(hit.u*area/length(e2),fminf(hit.v*area/length(e1),w*area/length(e2-e1)));
        line = 1-step(0.35f,1.1f,edge*focal/hit.t);
        // Faces smaller than a few pixels would fill up white: their lines thin out.
        line *= clampf(area/fmaxf(length(e1),fmaxf(length(e2),length(e2-e1)))*focal/(hit.t*9),0.18f,1);
    }
    seen.wire = mk(line*wired,wired,step(0,p.reveal[6],p.reveal[5]-angle));
}

// Radiance along one camera ray. `excess` holds what single bright samples had above the limit.
__device__ __noinline__ v3 follow(const Params& p, v3 o, v3 d, float time, Rng& rng, u32& seed, Seen& seen, v3& excess) {
    const Land& land = p.land;
    v3 total = splat3(0), weight = splat3(1);
    // `density` is that of the last scattering, for weighting lights found by chance; a negative one counts them in full.
    float density = -1;
    bool blurred = false, sharp = false, split = false, known = false;
    v3 from = o, eye = o, gaze = d;
    float first = 1e9f, gone = 0;  // gone: the way since the last scattering, through thin panes
    excess = splat3(0);
    seen.albedo = splat3(1); seen.normal = d*(-1); seen.wire = splat3(0); seen.depth = 1e9f;
    v3 tint = splat3(1);
    for (int bounce=0; bounce<=p.bounces; ++bounce) {
        v3 before = total;
        Hit hit;
        float ground = land.near_height ? march(land,(const float*)land.near_height,o,d,bounce==0) : -1;
        bool terrain = ground>=0 && ground<9000;
        bool solid = trace(p,o,d,terrain ? ground : 1e9f,time,seed,hit,0);
        float far = solid ? hit.t : terrain ? ground : 1e9f;
        if (bounce==0) {
            first = far;
            seen.depth = far*dot(d,load3(land.cam.forward));
            if (p.reveal[6]>0) drawn_state(p,hit,o,d,land.cam.focal,seen);
        }
        // A lamp with a size can be met by chance, or seen when it asks to be.
        for (int i=0; i<p.lights; ++i) {
            const float* lamp = p.lamps+lamp_size*i;
            if (lamp[9]<=0 || (bounce==0 && lamp[13]<=0) || (blurred && !sharp && density<0)) continue;
            v3 axis = load3(lamp+6), delta = load3(lamp)-o;
            float facing = -dot(axis,d);
            if (facing<=1e-4f) continue;
            float t = -dot(delta,axis)/facing;
            v3 miss = d*t-delta;
            if (t<=1e-4f || t>=far || dot(miss,miss)>sq(lamp[9])) continue;
            float share = 1;
            if (density>=0) {
                float chosen = lamp_choice(p,from,i)*(1-mesh_share(p));
                share = balance(density,chosen*sq(t+gone)/(facing*pi*sq(lamp[9])));
            }
            total = total+weight*lamp_colour(p,lamp,o)*(share/sq(lamp[9]));
            far = t;
            solid = terrain = false;
            hit.face = -2;
        }
        if (p.haze[0]>0) {
            if (!blurred) total = total+weight*air(p,o,d,far,time,rng,seed);
            weight = weight*expf(-p.haze[0]*fminf(far,1e4f));
        }
        Surface s;
        bool stop = false;
        if (solid) {
            s = surface(p,hit,o+d*hit.t,d,time);
            if (top_channel(s.glow)>0 && !(blurred && !sharp && density<0)) {
                float share = 1;
                if (density>=0 && s.emit>0 && p.emitter_total>0)
                    share = balance(density,mesh_share(p)*s.emit/p.emitter_total*sq(hit.t+gone)/fmaxf(-dot(s.ng,d),1e-4f));
                total = total+weight*s.glow*share;
            }
        } else {
            stop = true;
            if (terrain) total = total+weight*landscape(p,o,d,ground,time,rng,seed);
            else if (hit.face!=-2 && !(blurred && !sharp && density<0)) {
                float seen_by_chance = density>=0 && p.env_total>0 ? balance(density,background_density(p,d)) : 1.0f;
                total = total+weight*background(p,d)*seen_by_chance;
                if (density<0 && p.environment && dot(d,load3(land.sun))>cosf(p.sun_radius))
                    total = total+weight*load3(land.sun_color)*(1/fmaxf(sq(p.sun_radius),1e-9f));
            }
        }
        if (!stop) {
            v3 pos = o+d*hit.t, view = d*(-1);
            if (s.thick && s.back && s.glass>0) weight = weight*mk(expf(-s.absorb.x*hit.t),expf(-s.absorb.y*hit.t),expf(-s.absorb.z*hit.t));
            bool clear = s.glass>0 && rand1(rng)<s.glass;
            if (!known) {
                if (bounce==0) seen.normal = s.n;
                if (clear) tint = tint*s.base;
                else { seen.albedo = tint*(s.base*(1-s.metal)+s.f0+s.thin); known = true; }
            }
            if (clear) {
                v3 ahead = d;
                d = glass(p,s,view,rng,weight,split);
                // A thin pane lets light straight through: nothing was scattered.
                bool straight = !s.thick && dot(d,ahead)>0.99999f;
                gone = straight ? gone+hit.t : 0;
                o = off(pos,dot(d,s.ng)>0 ? s.ng : s.ng*(-1));
                if (blurred && !straight) density = -1;
            } else {
                Layers k = layers(p,s,fmaxf(dot(s.n,view),0.001f));
                total = total+weight*direct(p,s,k,pos,view,time,rng,seed);
                v3 l = scatter(s,k,view,rng,sharp);
                v3 f = evaluate(s,k,view,l,density);
                if (density<=0) stop = true;
                else {
                    weight = weight*f*(1/density);
                    from = pos;
                    gone = 0;
                    o = side(s,pos,l);
                    d = l;
                    blurred = true;
                }
            }
            if (bounce>=3) {
                float keep = fminf(top_channel(weight),0.95f);
                if (rand1(rng)>=keep) stop = true;
                else weight = weight*(1/keep);
            }
        }
        if (bounce>0) {
            v3 added = total-before;
            float bright = top_channel(added);
            if (bright>p.clamp) {
                v3 kept = added*(p.clamp/bright);
                excess = excess+(added-kept)*fminf(1,40*p.clamp/fmaxf(top_channel(added),1e-9f));
                total = before+kept;
            }
        }
        if (stop || top_channel(weight)<=0) break;
    }
    if (land.fog_density>0) {
        float dist = fminf(first,9000.0f);
        float through = expf(-fmaxf(land.fog_falloff==0 ? land.fog_density*dist : fog_depth(land,eye.y,gaze.y,dist),0.0f));
        if (first>=9000) through = 1-(1-through)*(1-step(0,0.22f,gaze.y));
        v3 haze = load3(land.fog)+load3(land.sun_color)*(0.12f*powf(clamp01(dot(gaze,load3(land.sun))),8));
        total = mix(haze,total,through);
    }
    return total;
}

// A point of the iris. Towards the corners the far end of the barrel cuts it into a cat's eye.
__device__ inline v3 iris(const Params& p, float fx, float fy, Rng& rng) {
    float x = 0, y = 0;
    for (int i=0; i<12; ++i) {
        float2 r = rand2(rng);
        float q = sqrtf(r.y), a = 2*pi*r.x;
        if (p.blades>=3) {
            // Straight blades with slightly rounded edges.
            float wedge = 2*pi/p.blades, in = a-wedge*floorf(a/wedge)-wedge/2;
            float flat = cosf(wedge/2)/cosf(in);
            q *= flat+(1-flat)*0.35f;
            a += p.blade_turn;
        }
        x = q*cosf(a); y = q*sinf(a);
        if (p.cat_eye<=0 || sq(x+fx*p.cat_eye)+sq(y+fy*p.cat_eye)<1) break;
    }
    return mk(x*p.aperture,y*p.aperture,0);
}
} // namespace film

// Share of light a rough mirror gives back, for a reflectance of f0*x+y: 32 angles by 32 roughnesses.
extern "C" __global__ void model_table(const film::Params* p) {
    using namespace film;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=32 || y>=32) return;
    float c = (x+0.5f)/32, a = sq(fmaxf(y/31.0f,0.02f));
    v3 view = mk(sqrtf(1-c*c),0,c);
    float lv = lambda(c,a), e0 = 0, e1 = 0;
    const int n = 4096;
    for (int i=0; i<n; ++i) {
        v3 h = visible_normal(view,a,make_float2((i+0.5f)/n,unit_float(__brev(i))));
        v3 l = h*(2*dot(h,view))-view;
        if (l.z<=0) continue;
        float g = (1+lv)/(1+lv+lambda(l.z,a)), f = schlick(0,dot(h,view));
        e0 += g*(1-f); e1 += g*f;
    }
    p->table[2*(32*y+x)] = e0/n;
    p->table[2*(32*y+x)+1] = e1/n;
}

// Adds `batch` samples per pixel. A frame takes several launches, so the desktop stays alive.
extern "C" __global__ void models(const film::Params* params) {
    using namespace film;
    const Params& p = *params;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    int w = p.land.w, h = p.land.h;
    if (x>=w || y>=h) return;
    int i = y*w+x;
    const Camera& a = p.land.cam;
    const Camera& b = p.closing;
    v3 sum = splat3(0), excess = splat3(0), albedo = splat3(0), normal = splat3(0), wire = splat3(0);
    float closest = 1e9f;
    // The sequence belongs to the pixel. Every frame can be drawn alone, in any order.
    u32 pixel = mix32(i+1337);
    for (int s=p.first; s<p.first+p.batch; ++s) {
        Rng rng = {pixel,(u32)s,0};
        u32 seed = hash2(pixel,s);
        float2 at = rand2(rng);
        float time = rand1(rng);
        v3 eye = mix(load3(a.eye),load3(b.eye),time);
        v3 forward = unit(mix(load3(a.forward),load3(b.forward),time));
        v3 right = unit(mix(load3(a.right),load3(b.right),time));
        v3 up = unit(cross3(right,forward));
        // A tent over neighbouring pixels: softer than a box, like a real sensor behind glass.
        float jx = at.x<0.5f ? sqrtf(2*at.x)-1 : 1-sqrtf(2-2*at.x), jy = at.y<0.5f ? sqrtf(2*at.y)-1 : 1-sqrtf(2-2*at.y);
        float dx = x+0.5f+jx*0.8f-0.5f*w, dy = 0.5f*h-y-0.5f-jy*0.8f;
        float focal = a.focal+(b.focal-a.focal)*time;
        v3 target = (forward+(right*dx+up*dy)*(1/focal))*p.focus;
        v3 q = p.aperture>0 ? iris(p,dx*2/w,dy*2/w,rng) : splat3(0);
        v3 lens = right*q.x+up*q.y, more;
        Seen seen;
        v3 color = follow(p,eye+lens,unit(target-lens),time,rng,seed,seen,more);
        if (!(color.x+color.y+color.z<1e20f)) continue;
        closest = fminf(closest,seen.depth);
        sum = sum+color;
        excess = excess+more;
        albedo = albedo+seen.albedo;
        normal = normal+seen.normal;
        wire = wire+seen.wire;
    }
    float* depth = (float*)p.land.depth;
    if (p.first>0) {
        sum = sum+read3(p.sum,i); excess = excess+read3(p.excess,i); albedo = albedo+read3(p.albedo,i);
        normal = normal+read3(p.normal,i); wire = wire+read3(p.wire,i);
        closest = fminf(closest,depth[i]);
    }
    write3(p.sum,i,sum); write3(p.excess,i,excess); write3(p.albedo,i,albedo); write3(p.normal,i,normal); write3(p.wire,i,wire);
    depth[i] = closest;
}

// The light above the limit, shared out over a patch too wide and faint to see: across, then down.
__device__ inline void spread(const film::Params* p, const float* from, float* to, int dx, int dy) {
    const int reach = 64;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y, w = p->land.w, h = p->land.h;
    if (x>=w || y>=h) return;
    v3 sum = splat3(0);
    float total = 0;
    for (int k=-reach; k<=reach; ++k) {
        float share = expf(-4.5f*k*k/(float)(reach*reach));
        sum = sum+read3(from,(u64)min(h-1,max(0,y+k*dy))*w+min(w-1,max(0,x+k*dx)))*share;
        total += share;
    }
    write3(to,(u64)y*w+x,sum*(1/total));
}
extern "C" __global__ void model_spread_x(const film::Params* p) { spread(p,p->excess,(float*)p->land.color,1,0); }
extern "C" __global__ void model_spread_y(const film::Params* p) { spread(p,(const float*)p->land.color,p->excess,0,1); }

// Means, with the texture divided out.
extern "C" __global__ void model_resolve(const film::Params* p) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    int w = p->land.w, h = p->land.h;
    if (x>=w || y>=h) return;
    int i = y*w+x;
    float k = 1.0f/p->samples;
    v3 albedo = read3(p->albedo,i)*k, c = (read3(p->sum,i)+read3(p->excess,i))*k;
    write3(p->albedo,i,albedo);
    write3(p->normal,i,read3(p->normal,i)*k);
    write3(p->sum,i,mk(c.x/(albedo.x+0.04f),c.y/(albedo.y+0.04f),c.z/(albedo.z+0.04f)));
}

// The texture back on the denoised light, and the page of source over what the sweep has undone.
extern "C" __global__ void model_compose(const film::Params* p) {
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y, i = y*p->land.w+x;
    if (x>=p->land.w || y>=p->land.h) return;
    v3 c = read3((const float*)p->land.color,i)*(read3(p->albedo,i)+0.04f);
    if (p->reveal[6]>0) {
        v3 share = read3(p->wire,i)*(1.0f/p->samples);
        float glow = film::luma(c)*p->code_gain;
        glow = glow/(1+glow);
        // Wire over the dark, then letters as bright as the light they stand in.
        v3 drawn = mk(0.0032f,0.0034f,0.0038f)*share.y+mk(0.95f,0.90f,0.80f)*(share.x*(0.10f+0.9f*glow));
        c = c*(1-share.y)+drawn;
        float ink = 0;
        int row = y+(int)floorf(p->code_y);
        if (p->code && row>=0 && row<p->code_h && x<p->code_w) ink = p->code[2*((u64)row*p->code_w+x)];
        v3 typed = mk(0.0028f,0.0030f,0.0034f)+mk(1.0f,0.93f,0.80f)*(ink*(0.07f+1.1f*glow));
        c = c*(1-share.z)+typed*share.z;
    }
    write3((float*)p->land.color,i,c);
}

// Dust that catches the light. Each speck is lit by the lamps and the sun where it floats, and drawn as the disc its
// distance from the focus makes of it: path tracing would need thousands of samples to find them.
extern "C" __global__ void model_motes(const film::Params* params) {
    using namespace film;
    const Params& p = *params;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y, i = y*512+x;
    if (x>=512 || i>=(int)p.motes[6]) return;
    u32 h = mix32(i*2+77u), seed = h;
    float r[6];
    for (int k=0; k<6; ++k) { h = mix32(h+0x9e3779b9u); r[k] = unit_float(h); }
    float t = p.land.t;
    v3 at = mk(r[0]+(t*(r[3]-0.35f)*0.022f+0.010f*sinf(t*0.7f+r[4]*40))/p.motes[3],r[1]+(-t*(0.004f+0.010f*r[4])+0.008f*sinf(t*0.5f+r[3]*40))/p.motes[4],
        r[2]+(t*(r[5]-0.5f)*0.022f)/p.motes[5]);
    at = load3(p.motes)+mk((at.x-floorf(at.x))*p.motes[3],(at.y-floorf(at.y))*p.motes[4],(at.z-floorf(at.z))*p.motes[5]);
    // Slow eddies that neighbours share, each flake following them as its weight lets it.
    float free = 0.4f+0.9f*r[5];
    at = at+mk(sinf(at.y*7.1f+at.z*4.3f+t*0.53f)+0.5f*sinf(at.z*17-t*0.91f),0.7f*sinf(at.x*6.3f-at.z*5.1f+t*0.47f)+0.4f*sinf(at.x*19+t*1.07f),
        sinf(at.x*5.7f+at.y*6.9f-t*0.39f)+0.5f*sinf(at.y*15+t*0.83f))*(0.035f*free);
    const Camera& c = p.land.cam;
    v3 to = at-load3(c.eye);
    float z = dot(to,load3(c.forward)), distance = length(to);
    if (z<0.06f) return;
    float px = p.land.w*0.5f+dot(to,load3(c.right))*c.focal/z-0.5f, py = p.land.h*0.5f-dot(to,load3(c.up))*c.focal/z-0.5f;
    float disc = sqrtf(sq(p.aperture*c.focal*fabsf(z-p.focus)/(z*p.focus))+0.64f);
    if (disc>70 || px<-disc || py<-disc || px>p.land.w+disc || py>p.land.h+disc) return;
    v3 ray = to*(1/distance), light = splat3(0), l;
    Rng rng = {seed,(u32)(t*240),0};
    for (int k=0; k<p.lights; ++k) {
        float far, density;
        v3 e = lamp_sample(p,p.lamps+lamp_size*k,at,rand2(rng),l,far,density);
        if (top_channel(e)>0) light = light+e*visible(p,at,l,far*0.9995f,0.5f,seed)*phase(dot(l,ray),p.haze[1]);
    }
    v3 sun = load3(p.land.sun_color);
    if (top_channel(sun)>0) light = light+sun*visible(p,at,load3(p.land.sun),1e9f,0.5f,seed)*(pi*phase(dot(load3(p.land.sun),ray),p.haze[1]));
    // Flakes turn over as they fall and flash.
    float flash = 0.35f+1.3f*powf(0.5f+0.5f*sinf(t*(1.5f+5*r[4])+r[3]*60),4), radius = p.motes[7]*(0.35f+0.65f*r[5]*r[5]);
    v3 glow = light*(flash*p.motes[8]*pi*sq(radius*c.focal/distance)/(pi*disc*disc));
    if (!(top_channel(glow)>1e-6f)) return;
    const float* depth = (const float*)p.land.depth;
    float* image = (float*)p.land.color;
    for (int v=max(0,(int)floorf(py-disc)); v<=min(p.land.h-1,(int)ceilf(py+disc)); ++v)
        for (int u=max(0,(int)floorf(px-disc)); u<=min(p.land.w-1,(int)ceilf(px+disc)); ++u) {
            float q = sqrtf(sq(u-px)+sq(v-py)), cover = clamp01(disc+0.5f-q);
            int at_pixel = v*p.land.w+u;
            if (cover<=0 || depth[at_pixel]<z) continue;
            cover *= 0.75f+0.25f*sq(q/disc);
            atomicAdd(image+3*at_pixel,glow.x*cover); atomicAdd(image+3*at_pixel+1,glow.y*cover); atomicAdd(image+3*at_pixel+2,glow.z*cover);
        }
}
