// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Surfaces and lights of the path tracer: layered GGX, glass, and one sample of each kind of light per hit.
namespace film {
struct Surface {
    v3 shine, base, n, ng, glow, f0, thin, absorb, lift;
    float metal, rough, coat, coat_rough, glass, ior, dispersion, emit;
    bool thick, back;
};
struct Basis { v3 x, y, z; };

__device__ inline Basis basis(v3 n) {
    v3 x = unit(cross3(fabsf(n.y)<0.9f ? mk(0,1,0) : mk(1,0,0),n));
    return {x,cross3(n,x),n};
}
__device__ inline v3 to_world(const Basis& b, v3 a) { return b.x*a.x+b.y*a.y+b.z*a.z; }
__device__ inline float luma(v3 c) { return 0.2126f*c.x+0.7152f*c.y+0.0722f*c.z; }
__device__ inline float top_channel(v3 c) { return fmaxf(c.x,fmaxf(c.y,c.z)); }
__device__ inline float linear_channel(float c) {
    return c<=0.04045f ? c/12.92f : powf((c+0.055f)/1.055f,2.4f);
}
__device__ inline v3 linear(float4 c) {
    return mk(linear_channel(c.x),linear_channel(c.y),linear_channel(c.z));
}
__device__ inline v3 power3(v3 c, float k) { return mk(powf(c.x,k),powf(c.y,k),powf(c.z,k)); }

// A number from 0 to 1 that belongs to a cell of space.
__device__ inline float cell_noise(int x, int y, int z) {
    unsigned h = x*73856093u^y*19349663u^z*83492791u;
    h = (h^(h>>13))*1274126177u;
    return ((h^(h>>16))&0xffffffu)/16777216.0f;
}
__device__ inline float patches(v3 q) {
    int x = (int)floorf(q.x), y = (int)floorf(q.y), z = (int)floorf(q.z);
    float u = q.x-x, v = q.y-y, w = q.z-z;
    u *= u*(3-2*u); v *= v*(3-2*v); w *= w*(3-2*w);
    float sum = 0;
    for (int i=0;i<8;i++) sum += cell_noise(x+(i&1),y+(i>>1&1),z+(i>>2))*((i&1) ? u : 1-u)*((i&2) ? v : 1-v)*((i&4) ? w : 1-w);
    return sum;
}
// Dust in patches with specks in them, and dull marks where hands polished and time undid it.
__device__ __noinline__ void settle(Surface& s, v3 pos, float amount) {
    float wide = 0.55f*patches(pos*23)+0.30f*patches(pos*91)+0.15f*patches(pos*390);
    float dull = amount*0.16f*step(0.15f,0.85f,wide)*(1-step(0.2f,0.8f,s.rough));
    if (s.glass>0) return;
    s.rough += dull;
    s.coat_rough = fminf(s.coat_rough+dull,1);
    float up = step(0.15f,0.95f,s.n.y), grain = 0;
    v3 q = pos*900;
    int x = (int)floorf(q.x), y = (int)floorf(q.y), z = (int)floorf(q.z);
    if (cell_noise(x,y,z)<0.05f) {
        v3 off = mk(q.x-x-0.5f,q.y-y-0.5f,q.z-z-0.5f);
        grain = 0.8f*(1-step(0.18f,0.45f,sqrtf(dot(off,off))));
    }
    float cover = clampf(amount*(up*(0.06f+0.16f*step(0.10f,0.90f,wide))+grain*(0.25f+0.75f*up)),0,0.9f);
    s.base = mix(s.base,mk(0.44f,0.40f,0.35f),cover);
    s.f0 = mix(s.f0,splat3(0.03f),cover);
    s.metal *= 1-cover; s.coat *= 1-cover;
    s.rough += (0.9f-s.rough)*cover;
}

__device__ __noinline__ Surface surface(const Params& p, const Hit& hit, v3 pos, v3 d, float time) {
    const float* face = p.faces+4*hit.face;
    const float* a = p.vertices+vertex_size*(int)face[0];
    const float* b = p.vertices+vertex_size*(int)face[1];
    const float* c = p.vertices+vertex_size*(int)face[2];
    const float* mat = p.materials+material_size*(int)face[3];
    const float* m = p.instances+instance_size*hit.instance;
    float r[12];
    rows(m,time,r);
    float4 e4 = p.triangles[3*hit.face+1], g4 = p.triangles[3*hit.face+2];
    v3 flat = turn_back(r,cross3(mk(e4.x,e4.y,e4.z),mk(g4.x,g4.y,g4.z)));
    Surface s;
    s.ng = unit(flat);
    s.back = dot(s.ng,d)>0;
    float w = 1-hit.u-hit.v;
    v3 n = load3(a)*w+load3(b)*hit.u+load3(c)*hit.v;
    v3 along = load3(a+5)*w+load3(b+5)*hit.u+load3(c+5)*hit.v;
    float u, v;
    corner_uv(p,hit.face,hit.u,hit.v,mat,u,v);
    n = dot(n,n)>1e-9f ? unit(turn_back(r,n)) : s.ng;
    // From the flat triangle up to the round surface its corners describe (Hanika 2021). Rays leave from there, so the
    // edge of the light runs smoothly over a coarse mesh.
    v3 e1 = mk(e4.x,e4.y,e4.z), e2 = mk(g4.x,g4.y,g4.z), local = e1*hit.u+e2*hit.v;
    v3 corner[3] = {load3(a),load3(b),load3(c)}, apart[3] = {local,local-e1,local-e2};
    float shares[3] = {w,hit.u,hit.v}, turned_over = s.back ? -1.0f : 1.0f;
    v3 lift = splat3(0);
    for (int i=0; i<3; ++i) {
        float size = dot(corner[i],corner[i]);
        if (size>1e-9f) lift = lift-corner[i]*(shares[i]*fminf(0,dot(apart[i],corner[i])*turned_over)*turned_over/size);
    }
    s.lift = turn_back(r,lift)*(1/(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]));
    if (mat[26]>0 && dot(along,along)>1e-9f) {
        float4 t = texture_at(p,mat+24,u,v);
        v3 x = turn_back(r,along);
        x = unit(x-n*dot(x,n));
        float right_handed = a[8]<0 ? -1.0f : 1.0f;
        n = unit((x*(2*t.x-1)+cross3(n,x)*((2*t.y-1)*right_handed))*mat[10]+n*fmaxf(2*t.z-1,0.05f));
    }
    if (s.back) { s.ng = s.ng*(-1); n = n*(-1); }
    // A bent normal never faces away from the viewer.
    float facing = -dot(n,d);
    if (facing<0.01f) n = unit(n+d*(facing-0.01f));
    s.n = n;
    float4 mr = texture_at(p,mat+16,u,v);
    s.base = load3(mat)*linear(texture_at(p,mat+12,u,v));
    s.glow = load3(mat+4)*linear(texture_at(p,mat+20,u,v))*p.emission;
    s.emit = mat[51];
    s.metal = mat[7]*mr.z;
    s.rough = clampf(mat[8]*mr.y,0.02f,1.0f);
    s.glass = mat[32]*texture_at(p,mat+28,u,v).x*(1-s.metal);
    s.ior = mat[33];
    s.thick = mat[34]>0;
    s.absorb = splat3(0);
    if (mat[35]>0) s.absorb = mk(-logf(fmaxf(mat[36],1e-4f)),-logf(fmaxf(mat[37],1e-4f)),-logf(fmaxf(mat[38],1e-4f)))*(1/mat[35]);
    s.dispersion = mat[39];
    s.coat = mat[40];
    s.coat_rough = clampf(mat[41],0.02f,1.0f);
    s.thin = load3(mat+43)*mat[42];
    s.shine = load3(mat+48);
    s.f0 = mix(load3(mat+48)*(mat[47]*sq((s.ior-1)/(s.ior+1))),s.base,s.metal);
    if (p.dust>0) settle(s,pos,p.dust);
    if (p.reveal[6]>0) {
        // The sweep angle around a vertical axis decides how much of the picture is still there.
        float angle = atan2f(pos.z-p.reveal[2],pos.x-p.reveal[0]);
        float clay = step(0,p.reveal[6],p.reveal[3]-angle);
        s.base = mix(s.base,splat3(0.42f),clay);
        s.f0 = mix(s.f0,splat3(0.03f),clay);
        s.glow = s.glow*(1-clay);
        s.metal *= 1-clay; s.glass *= 1-clay; s.coat *= 1-clay;
        s.rough = s.rough+(0.7f-s.rough)*clay;
        s.n = unit(mix(s.n,dot(load3(a),load3(a))>0 ? unit(turn_back(r,load3(a)*w+load3(b)*hit.u+load3(c)*hit.v))*(s.back ? -1.0f : 1.0f) : s.ng,clay));
    }
    return s;
}

// On a mesh that stands for a round surface, the round one decides which side a direction is on.
__device__ inline bool above(const Surface& s, v3 l) { return dot(s.ng,l)>0 || (dot(s.n,l)>0 && dot(s.lift,s.lift)>0); }

// Directional energy of GGX for a mirror of reflectance f0*x+y, from a table made at start-up.
__device__ inline float2 energy(const Params& p, float cosine, float rough) {
    float x = clampf(cosine*32-0.5f,0,30.999f), y = clampf(rough*31,0,30.999f);
    int i = (int)x, j = (int)y;
    const float* t = p.table+2*(32*j+i);
    float fx = x-i, fy = y-j, out[2];
    for (int k=0; k<2; ++k) out[k] = (t[k]*(1-fx)+t[2+k]*fx)*(1-fy)+(t[64+k]*(1-fx)+t[66+k]*fx)*fy;
    return make_float2(out[0],out[1]);
}
__device__ inline float ggx(float nh, float a) { float a2 = a*a, k = nh*nh*(a2-1)+1; return a2/(pi*k*k); }
__device__ inline float lambda(float c, float a) {
    float c2 = fmaxf(c*c,1e-7f);
    return 0.5f*(sqrtf(1+a*a*(1-c2)/c2)-1);
}
// Visible normals over a spherical cap (Dupuy and Benyoub 2023), view in the local frame.
__device__ inline v3 visible_normal(v3 view, float a, float2 r) {
    v3 v = unit(mk(a*view.x,a*view.y,view.z));
    float phi = 2*pi*r.x, z = (1-r.y)*(1+v.z)-v.z, s = sqrtf(clamp01(1-z*z));
    v3 h = mk(s*cosf(phi),s*sinf(phi),z)+v;
    return unit(mk(a*h.x,a*h.y,fmaxf(1e-6f,h.z)));
}

// Shares of the three opaque layers for one view direction. Each layer only gets what the one above lets through.
struct Layers { float coat, coat_gain, under, gain; v3 spec, diffuse; float pick_coat, pick_spec, pick_thin; };
__device__ inline Layers layers(const Params& p, const Surface& s, float nv) {
    Layers l;
    l.coat = 0; l.coat_gain = 1;
    if (s.coat>0) {
        float2 e = energy(p,nv,s.coat_rough);
        l.coat_gain = 1+0.04f*(1/fmaxf(e.x+e.y,0.05f)-1);
        l.coat = s.coat*(0.04f*e.x+e.y)*l.coat_gain;
    }
    l.under = 1-l.coat;
    float2 e = energy(p,nv,s.rough);
    float lost = 1/fmaxf(e.x+e.y,0.05f)-1;
    l.gain = lost;
    l.spec = (s.f0*e.x+e.y)*(splat3(1)+s.f0*lost);
    l.diffuse = s.base*(splat3(1)-l.spec)*(1-s.metal);
    float ws = luma(l.spec)*l.under, wd = (luma(l.diffuse)+luma(s.thin))*l.under, sum = l.coat+ws+wd+1e-6f;
    l.pick_coat = l.coat/sum;
    l.pick_spec = ws/sum;
    l.pick_thin = luma(s.thin)/fmaxf(luma(l.diffuse)+luma(s.thin),1e-6f);
    return l;
}
__device__ inline v3 mirror_lobe(v3 f0, float a, float nv, float nl, v3 n, v3 view, v3 l, float& pdf) {
    v3 h = unit(view+l);
    float nh = clamp01(dot(n,h)), vh = clamp01(dot(view,h)), d = ggx(nh,a), lv = lambda(nv,a);
    pdf = d/((1+lv)*4*nv);
    float f = schlick(0,vh);
    return (f0*(1-f)+splat3(f))*(d/((1+lv+lambda(nl,a))*4*nv));
}
// A lobe this tight follows its reflections through solid glass, so light sent straight through that leaves it out.
const float sharp_rough = 0.3f;
// Reflectance times cosine, and the density with which scatter() picks `l`.
__device__ __noinline__ v3 evaluate(const Surface& s, const Layers& k, v3 view, v3 l, float& pdf, bool crossed = false) {
    float nv = fmaxf(dot(s.n,view),0.001f), nl = dot(s.n,l);
    bool over = above(s,l);
    float diffuse_share = 1-k.pick_coat-k.pick_spec;
    pdf = 0;
    if (!over) {
        if (top_channel(s.thin)<=0 || nl>=0) return splat3(0);
        pdf = diffuse_share*k.pick_thin*(-nl)/pi;
        return s.thin*(k.under*(-nl)/pi);
    }
    if (nl<=0) return splat3(0);
    float density;
    v3 total = splat3(0);
    if (k.coat>0) {
        total = splat3(1)*mirror_lobe(splat3(0.04f),sq(s.coat_rough),nv,nl,s.n,view,l,density).x*(s.coat*k.coat_gain);
        if (crossed && s.coat_rough<sharp_rough) total = splat3(0);
        pdf += k.pick_coat*density;
    }
    v3 spec = mirror_lobe(s.f0,sq(s.rough),nv,nl,s.n,view,l,density);
    if (crossed && s.rough<sharp_rough) spec = splat3(0);
    pdf += k.pick_spec*density+diffuse_share*(1-k.pick_thin)*nl/pi;
    return total+(spec*(splat3(1)+s.f0*k.gain)+k.diffuse*(nl/pi))*k.under;
}
__device__ __noinline__ v3 scatter(const Surface& s, const Layers& k, v3 view, Rng& rng, bool& sharp) {
    float pick = rand1(rng);
    float2 r = rand2(rng);
    Basis b = basis(s.n);
    sharp = false;
    if (pick<k.pick_coat+k.pick_spec) {
        float rough = pick<k.pick_coat ? s.coat_rough : s.rough, a = sq(rough);
        sharp = rough<sharp_rough;
        v3 v = mk(dot(b.x,view),dot(b.y,view),dot(b.z,view));
        v3 h = to_world(b,visible_normal(v,a,r));
        return h*(2*dot(h,view))-view;
    }
    float phi = 2*pi*r.x, q = sqrtf(r.y);
    bool through = (pick-k.pick_coat-k.pick_spec)/fmaxf(1-k.pick_coat-k.pick_spec,1e-6f)<k.pick_thin;
    return to_world(b,mk(q*cosf(phi),q*sinf(phi),sqrtf(1-r.y)*(through ? -1.0f : 1.0f)));
}

// Reflect or refract at a rough dielectric. `weight` is the colour the path keeps.
__device__ __noinline__ v3 glass(const Params& p, const Surface& s, v3 view, Rng& rng, v3& weight, bool& split) {
    Basis b = basis(s.n);
    float a = sq(s.rough<=0.03f ? 0.0f : s.rough);
    float2 pick = rand2(rng);
    v3 h = a>0 ? to_world(b,visible_normal(mk(dot(b.x,view),dot(b.y,view),dot(b.z,view)),a,rand2(rng))) : s.n;
    float c = clamp01(dot(h,view)), ior = s.ior;
    if (s.dispersion>0 && s.thick && !split) {
        // One primary per path: blue bends more than red.
        int channel = min((int)(pick.y*3),2);
        weight = weight*mk(channel==0 ? 3 : 0,channel==1 ? 3 : 0,channel==2 ? 3 : 0);
        split = true;
    }
    if (s.dispersion>0 && s.thick) ior += (weight.x>0 ? -0.5f : weight.z>0 ? 0.5f : 0.0f)*(s.ior-1)*s.dispersion/20;
    float eta = s.thick && s.back ? ior : 1/ior, k = 1-eta*eta*(1-c*c), fresnel = 1;
    if (k>0) {
        float t = sqrtf(k), rs = (eta*c-t)/(eta*c+t), rp = (c-eta*t)/(c+eta*t);
        fresnel = 0.5f*(rs*rs+rp*rp);
        if (!s.thick) fresnel = 2*fresnel/(1+fresnel);
    }
    v3 l;
    // A coating tints the reflection and lets the rest through.
    v3 shine = k>0 ? s.shine : splat3(1);
    float back = fresnel*(shine.x+shine.y+shine.z)/3;
    if (pick.x<back) {
        weight = weight*shine*(fresnel/back);
        l = h*(2*c)-view;
        if (dot(l,s.ng)<=0) l = l-s.ng*(2*dot(l,s.ng));
    } else {
        l = s.thick ? h*(eta*c-sqrtf(k))-view*eta : view*(-1);
        if (dot(l,s.ng)>=0) l = l-s.ng*(2*dot(l,s.ng));
        weight = weight*s.base*(splat3(1)-shine*fresnel)*(1/(1-back));
    }
    // Light lost between the facets is not taken away: a clear rough glass keeps all it gets.
    return unit(l);
}

__device__ inline v3 turned(v3 d, float angle) {
    float c = cosf(angle), s = sinf(angle);
    return mk(c*d.x+s*d.z,d.y,c*d.z-s*d.x);
}
__device__ inline v3 background(const Params& p, v3 d) {
    if (!p.environment) return sky(p.land,(const float*)p.land.lattice,d)*load3(p.env_tint)*p.env_gain;
    d = turned(d,p.env_turn);
    float u = (atan2f(d.z,d.x)/(2*pi)+0.5f)*p.env_w;
    float v = acosf(clampf(d.y,-1,1))*(p.env_h-1)/pi;
    int x = min((int)u,p.env_w-1), y = min((int)v,p.env_h-1);
    int nx = (x+1)%p.env_w, ny = min(y+1,p.env_h-1);
    v3 a = mix(read3(p.environment,(u64)y*p.env_w+x),read3(p.environment,(u64)y*p.env_w+nx),u-x);
    v3 b = mix(read3(p.environment,(u64)ny*p.env_w+x),read3(p.environment,(u64)ny*p.env_w+nx),u-x);
    return mix(a,b,v-y)*load3(p.env_tint)*p.env_gain;
}
// env_cdf: one running sum per row end, then the running sums inside each row.
__device__ inline float background_density(const Params& p, v3 d) {
    if (!p.environment || p.env_total<=0) return 0;
    d = turned(d,p.env_turn);
    int x = (int)floorf((atan2f(d.z,d.x)/(2*pi)+0.5f)*p.env_w+0.5f)%p.env_w;
    int y = min((int)(acosf(clampf(d.y,-1,1))*(p.env_h-1)/pi+0.5f),p.env_h-1);
    return luma(read3(p.environment,(u64)y*p.env_w+x))/p.env_total;
}
__device__ inline int find(const float* sums, int n, float x) {
    int lo = 0, hi = n-1;
    while (lo<hi) { int mid = (lo+hi)/2; if (sums[mid]>x) hi = mid; else lo = mid+1; }
    return lo;
}
// Emitter: running share, triangle, instance, area.
__device__ inline int find4(const float* list, int n, float x) {
    int lo = 0, hi = n-1;
    while (lo<hi) { int mid = (lo+hi)/2; if (list[4*mid]>x) hi = mid; else lo = mid+1; }
    return lo;
}
__device__ inline v3 background_sample(const Params& p, float2 a, float2 b) {
    const float* rows = p.env_cdf;
    int y = find(rows,p.env_h,a.x*rows[p.env_h-1]);
    const float* row = p.env_cdf+p.env_h+(u64)y*p.env_w;
    int x = find(row,p.env_w,a.y*row[p.env_w-1]);
    float phi = ((x+b.x-0.5f)/p.env_w-0.5f)*2*pi, step_y = pi/(p.env_h-1);
    float top = cosf(fmaxf((y-0.5f)*step_y,0)), bottom = cosf(fminf((y+0.5f)*step_y,pi));
    float c = top+(bottom-top)*b.y, s = sqrtf(clamp01(1-c*c));
    return turned(mk(s*cosf(phi),c,s*sinf(phi)),-p.env_turn);
}

// Lamp: place, colour (irradiance at one metre over pi), axis, radius, cone, half width and height of a projected
// picture at one metre, seen by the camera, and that picture.
const int lamp_size = 20;
__device__ inline v3 lamp_colour(const Params& p, const float* lamp, v3 from) {
    v3 axis = load3(lamp+6), d = unit(from-load3(lamp));
    v3 c = load3(lamp+3);
    float ahead = dot(axis,d);
    if (lamp[10]>-1) c = c*step(lamp[10],fminf(lamp[10]+0.08f,1.0f),ahead);
    if (lamp[11]>0) {
        if (ahead<=0) return splat3(0);
        v3 right = unit(cross3(axis,mk(0,1,0))), up = cross3(right,axis);
        float x = dot(d,right)/(ahead*lamp[11]), y = dot(d,up)/(ahead*lamp[12]);
        float edge = step(0,0.02f,1-fabsf(x))*step(0,0.02f,1-fabsf(y));
        if (edge<=0) return splat3(0);
        c = c*linear(texture_at(p,lamp+14,clampf(0.5f+0.5f*x,0.001f,0.999f),clampf(0.5f-0.5f*y,0.001f,0.999f)))*edge;
    }
    return c;
}
__device__ inline float lamp_weight(const Params& p, const float* lamp, v3 o) {
    v3 d = o-load3(lamp);
    float far = fmaxf(dot(d,d),sq(lamp[9])+1e-4f);
    if (lamp[10]>-1 && dot(load3(lamp+6),unit(d))<lamp[10]-0.02f) return 0;
    return luma(load3(lamp+3))/far;
}
__device__ inline float lamp_choice(const Params& p, v3 o, int lamp) {
    float sum = 0, own = 0;
    for (int i=0; i<p.lights; ++i) { float w = lamp_weight(p,p.lamps+lamp_size*i,o); sum += w; if (i==lamp) own = w; }
    return sum>0 ? own/sum : 0;
}
__device__ inline int choose_lamp(const Params& p, v3 o, float u, float& chance) {
    float sum = 0;
    for (int i=0; i<p.lights; ++i) sum += lamp_weight(p,p.lamps+lamp_size*i,o);
    if (sum<=0) return -1;
    float left = u*sum;
    for (int i=0; i<p.lights; ++i) {
        float w = lamp_weight(p,p.lamps+lamp_size*i,o);
        left -= w;
        if (w>0 && left<=0) { chance = w/sum; return i; }
    }
    return -1;
}
// Light arriving at `o` from a point of the lamp, before its shadow. Returns irradiance for a surface facing it.
__device__ inline v3 lamp_sample(const Params& p, const float* lamp, v3 o, float2 r, v3& l, float& distance, float& density) {
    v3 at = load3(lamp), axis = load3(lamp+6);
    if (lamp[9]>0) {
        Basis b = basis(axis);
        float q = lamp[9]*sqrtf(r.y);
        at = at+(b.x*cosf(2*pi*r.x)+b.y*sinf(2*pi*r.x))*q;
    }
    v3 delta = at-o;
    distance = length(delta);
    l = delta*(1/fmaxf(distance,1e-6f));
    float facing = lamp[9]>0 ? clamp01(-dot(axis,l)) : 1;
    density = lamp[9]>0 && facing>0 ? sq(distance)/(facing*pi*sq(lamp[9])) : 0;
    if (facing<=0) return splat3(0);
    return lamp_colour(p,lamp,o)*(pi*facing/fmaxf(sq(distance),1e-6f));
}
__device__ inline float balance(float a, float b) { return a*a/fmaxf(a*a+b*b,1e-30f); }
__device__ inline float mesh_share(const Params& p) { return p.emitter_count==0 ? 0.0f : p.lights==0 ? 1.0f : 0.5f; }

__device__ inline v3 off(v3 pos, v3 ng) {
    float far = fmaxf(fabsf(pos.x),fmaxf(fabsf(pos.y),fabsf(pos.z)));
    return pos+ng*(1e-5f+4e-7f*far);
}
__device__ inline v3 side(const Surface& s, v3 pos, v3 l) {
    return above(s,l) ? off(pos+s.lift,s.ng) : off(pos,s.ng*(-1));
}

// What of `f` gets through to the light. Chance never finds light behind solid glass, so there `share` does not count.
__device__ inline v3 lit(const Params& p, const Surface& s, const Layers& k, v3 f, v3 pos, v3 view, v3 l, float far, float share, float time, u32& seed) {
    Hit hit;
    v3 light = splat3(1);
    if (trace(p,side(s,pos,l),l,far,time,seed,hit,&light)) return splat3(0);
    float unused;
    return (hit.instance==-2 ? evaluate(s,k,view,l,unused,true) : f*share)*light;
}

// Next-event estimation: one lamp or glowing triangle, one direction of the surroundings, and the sun.
__device__ __noinline__ v3 direct(const Params& p, const Surface& s, const Layers& k, v3 pos, v3 view, float time, Rng& rng, u32& seed) {
    v3 total = splat3(0), l;
    float density, distance, picked = mesh_share(p), chance = 0;
    float2 pick = rand2(rng), at = rand2(rng);
    if (picked>0 && pick.x<picked) {
        const float* e = p.emitters+4*find4(p.emitters,p.emitter_count,pick.y);
        int face = (int)e[1];
        const float* m = p.instances+instance_size*(int)e[2];
        float4 a = p.triangles[3*face], e1 = p.triangles[3*face+1], e2 = p.triangles[3*face+2];
        float q = sqrtf(at.x), u = q*(1-at.y), v = q*at.y;
        v3 local = mk(a.x+e1.x*u+e2.x*v,a.y+e1.y*u+e2.y*v,a.z+e1.z*u+e2.z*v);
        float r[12];
        rows(m,time,r);
        // The transform is a turn, a uniform scale and a move, so its inverse is a scaled transpose.
        float scale2 = r[0]*r[0]+r[1]*r[1]+r[2]*r[2];
        v3 world = turn_back(r,local-mk(r[3],r[7],r[11]))*(1/scale2);
        v3 delta = world-pos;
        distance = length(delta);
        l = delta*(1/fmaxf(distance,1e-6f));
        v3 ng = unit(turn_back(r,cross3(mk(e1.x,e1.y,e1.z),mk(e2.x,e2.y,e2.z))));
        float facing = fabsf(dot(ng,l));
        const float* mat = p.materials+material_size*(int)a.w;
        if (facing>1e-4f) {
            float mu, mv;
            corner_uv(p,face,u,v,mat,mu,mv);
            density = picked*mat[51]/p.emitter_total*sq(distance)/facing;
            float other;
            v3 f = evaluate(s,k,view,l,other);
            if (top_channel(f)>0 && density>0) {
                v3 glow = load3(mat+4)*linear(texture_at(p,mat+20,mu,mv))*p.emission;
                total = total+glow*lit(p,s,k,f,pos,view,l,distance*0.9995f,balance(density,other),time,seed)*(1/density);
            }
        }
    } else if (p.lights>0) {
        int i = choose_lamp(p,pos,pick.y,chance);
        if (i>=0) {
            v3 light = lamp_sample(p,p.lamps+lamp_size*i,pos,at,l,distance,density);
            chance *= 1-picked;
            float other;
            v3 f = evaluate(s,k,view,l,other);
            if (top_channel(f)>0 && top_channel(light)>0)
                total = total+light*lit(p,s,k,f,pos,view,l,distance*0.9995f,density>0 ? balance(density*chance,other) : 1.0f,time,seed)*(1/chance);
        }
    }
    if (p.env_total>0 && p.env_gain>0) {
        l = background_sample(p,rand2(rng),rand2(rng));
        density = background_density(p,l);
        float other;
        v3 f = evaluate(s,k,view,l,other);
        if (density>0 && top_channel(f)>0)
            total = total+background(p,l)*lit(p,s,k,f,pos,view,l,1e9f,balance(density,other),time,seed)*(1/density);
    }
    v3 sun = load3(p.land.sun_color);
    if (top_channel(sun)>0) {
        float2 r = rand2(rng);
        Basis b = basis(load3(p.land.sun));
        float q = p.sun_radius*sqrtf(r.y);
        l = unit(b.z+b.x*(q*cosf(2*pi*r.x))+b.y*(q*sinf(2*pi*r.x)));
        float other;
        v3 f = evaluate(s,k,view,l,other);
        if (top_channel(f)>0) {
            v3 light = lit(p,s,k,f,pos,view,l,1e9f,1,time,seed);
            if (p.land.near_height && top_channel(light)>0) light = light*shadow(p.land,(const float*)p.land.cast_height,pos,l);
            total = total+sun*light*pi;
        }
    }
    return total;
}
} // namespace film
