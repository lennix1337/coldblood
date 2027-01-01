// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Straight-alpha sources, premultiplied filtering, opaque linear-light film canvas.
struct Comp {
    u64 src, dst, aux, depth, lut;
    int w, h, sw, sh, mode, submode, kind, shape, size, encoding, gamut;
    float origin[2], anchor[2], flip[2], transform[4], crop[4];
    float opacity, feather, z, tint[3], key[3], tolerance, softness, spill;
    float low[3], high[3], lift[3], gamma[3], gain[3], exposure, temperature, saturation;
};

__device__ inline float comp_luma(v3 c) { return dot(c, mk(0.2126f, 0.7152f, 0.0722f)); }
__device__ inline float comp_decode(float x, bool srgb) {
    if (srgb) return x < 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
    return x < 0.081f ? x / 4.5f : powf((x + 0.099f) / 1.099f, 1.0f / 0.45f);
}
__device__ inline v3 comp_decode(v3 c, bool srgb) {
    return mk(comp_decode(c.x, srgb), comp_decode(c.y, srgb), comp_decode(c.z, srgb));
}
__device__ inline float comp_video_sample(float x, int transfer) {
    if (transfer == 2) return x;
    if (transfer == 3) {  // ST 2084 absolute luminance, in units of 100 cd/m^2.
        float p = powf(x, 1.0f / 78.84375f);
        return 100.0f * powf(fmaxf(p - 0.8359375f, 0.0f) / (18.8515625f - 18.6875f*p), 1.0f / 0.15930176f);
    }
    if (transfer == 4) {  // HLG relative scene light before the nominal 1000-nit display OOTF.
        return x <= 0.5f ? x*x/3 : (expf((x - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12;
    }
    if (transfer == 5) return powf(x, 2.2f);
    if (transfer == 6) return powf(x, 2.8f);
    if (transfer == 7) return x < 0.0912f ? x/4 : powf((x+0.1115f)/1.1115f, 1.0f/0.45f);
    return comp_decode(x, transfer == 1);
}

__device__ v3 comp_video(const Comp& p, v3 c) {
    c = mk(comp_video_sample(c.x,p.encoding), comp_video_sample(c.y,p.encoding), comp_video_sample(c.z,p.encoding));
    if (p.gamut == 1) c = mk(dot(c,mk(1.66049f,-0.58764f,-0.07285f)), dot(c,mk(-0.12455f,1.1329f,-0.00835f)), dot(c,mk(-0.01815f,-0.10058f,1.11873f)));
    if (p.gamut == 2) c = mk(dot(c,mk(1.22494f,-0.22494f,0)), dot(c,mk(-0.04206f,1.04206f,0)), dot(c,mk(-0.01964f,-0.07864f,1.09827f)));
    if (p.gamut == 3) c = mk(dot(c,mk(0.93954f,0.05018f,0.01028f)), dot(c,mk(0.01777f,0.96579f,0.01644f)), dot(c,mk(-0.00162f,-0.00437f,1.00599f)));
    if (p.gamut == 4) c = mk(dot(c,mk(1.04404f,-0.04404f,0)), c.y, dot(c,mk(0,0.01179f,0.98821f)));
    if (p.encoding == 4) c = c * (10.0f * powf(fmaxf(comp_luma(c), 0.0f), 0.2f));
    // The film is SDR. Preserve chromatic ratios through a luminance shoulder for HDR sources.
    if (p.encoding == 3 || p.encoding == 4) c = c * (1.0f / (1.0f + fmaxf(comp_luma(c), 0.0f)));
    return c;
}

__device__ inline float comp_encode(float x) {
    return x < 0.018f ? x * 4.5f : 1.099f * powf(x, 0.45f) - 0.099f;
}
__device__ inline v3 comp_encode(v3 c) { return mk(comp_encode(c.x), comp_encode(c.y), comp_encode(c.z)); }

__device__ v3 comp_lut(const Comp& p, v3 encoded) {
    float v[3] = {encoded.x, encoded.y, encoded.z}, f[3];
    int ix[3];
    for (int k = 0; k < 3; ++k) {
        float t = (p.size - 1) * clamp01((v[k] - p.low[k]) / (p.high[k] - p.low[k]));
        ix[k] = min((int)t, p.size - 2);
        f[k] = t - ix[k];
    }
    const float* lut = (const float*)p.lut;
    int n = p.size, i = ix[0] + n * (ix[1] + n * ix[2]), plane = n * n;
    v3 a = mix(read3(lut, i), read3(lut, i + 1), f[0]);
    v3 b = mix(read3(lut, i + n), read3(lut, i + n + 1), f[0]);
    v3 c = mix(read3(lut, i + plane), read3(lut, i + plane + 1), f[0]);
    v3 d = mix(read3(lut, i + plane + n), read3(lut, i + plane + n + 1), f[0]);
    return mix(mix(a, b, f[1]), mix(c, d, f[1]), f[2]);
}

__device__ v3 comp_look(const Comp& p, v3 c) {
    const v3 g = load3(p.gamma), lift = load3(p.lift), gain = load3(p.gain);
    if (p.exposure != 0.0f || p.temperature != 0.0f || p.saturation != 1.0f ||
        dot(lift, lift) != 0.0f || dot(gain - splat3(1), gain - splat3(1)) != 0.0f ||
        dot(g - splat3(1), g - splat3(1)) != 0.0f) {
        c = c * exp2f(p.exposure) * mk(exp2f(0.5f * p.temperature), 1.0f, exp2f(-0.5f * p.temperature));
        // Lift pivots around white; gain scales highlights; gamma bends the middle.
        c = (c + lift * (splat3(1) - c)) * gain;
        c = mk(powf(fmaxf(c.x, 0.0f), 1.0f / fmaxf(g.x, 0.0001f)),
               powf(fmaxf(c.y, 0.0f), 1.0f / fmaxf(g.y, 0.0001f)),
               powf(fmaxf(c.z, 0.0f), 1.0f / fmaxf(g.z, 0.0001f)));
        c = mix(splat3(comp_luma(c)), c, p.saturation);
    }
    return p.lut ? comp_decode(comp_lut(p, comp_encode(c)), false) : c;
}

__device__ inline v3 comp_chroma(v3 c) { return c - splat3(comp_luma(c)); }

__device__ v3 comp_texel(const Comp& p, int x, int y, float& alpha) {
    u64 i = (u64)y * p.sw + x;
    alpha = 1.0f;
    v3 c;
    if (p.kind == 0 || p.kind == 3) {
        if (p.kind == 3) alpha = ((const float*)p.src)[i*2];
        return load3(p.tint);
    }
    if (p.kind == 4) return read3((const float*)p.src, i);
    if (p.kind == 1) {
        const unsigned short* rgb = (const unsigned short*)p.src + i * 4;
        c = mk(rgb[0], rgb[1], rgb[2]) * (1.0f / 65535.0f);
        alpha = rgb[3] / 65535.0f;
    } else {
        const unsigned char* rgb = (const unsigned char*)p.src + i * (p.kind == 2 ? 4 : 3);
        c = mk(rgb[0], rgb[1], rgb[2]) * (1.0f / 255.0f);
        if (p.kind == 2) alpha = rgb[3] / 255.0f;
    }
    if (p.tolerance > 0.0f) {
        v3 chroma = comp_chroma(c), key = comp_chroma(load3(p.key));
        alpha *= step(p.tolerance, p.tolerance + fmaxf(p.softness, 1e-5f), length(chroma - key));
        v3 hue = unit(key);
        c = c - hue * (clamp01(p.spill) * fmaxf(dot(hue, chroma), 0.0f));
    }
    return p.kind == 1 ? comp_video(p, c) : comp_decode(c, true);
}

__device__ v3 comp_sample(const Comp& p, int x, int y, u64 i, float& alpha) {
    alpha = 0.0f;
    if (p.opacity <= 0.0f || !p.sw || !p.sh || (p.z > 0.0f && ((const float*)p.depth)[i] < p.z)) return splat3(0);
    const float *t = p.transform, *r = p.crop;
    float dx = x + 0.5f - p.origin[0], dy = y + 0.5f - p.origin[1];
    float u = p.anchor[0] + (t[0] * dx + t[1] * dy) * p.flip[0];
    float v = p.anchor[1] + (t[2] * dx + t[3] * dy) * p.flip[1];
    if (u < r[0] || u >= r[2] || v < r[1] || v >= r[3]) return splat3(0);
    float mask = clamp01(p.opacity) * (p.aux ? ((const float*)p.aux)[i] : 1.0f);
    if (p.shape == 1 && p.feather > 0) {
        mask *= step(0, p.feather, fminf(fminf(u-r[0], r[2]-u), fminf(v-r[1], r[3]-v)));
    } else if (p.shape == 2) {
        float rx = (r[2]-r[0]) * 0.5f, ry = (r[3]-r[1]) * 0.5f;
        float q = sqrtf(sq((u-r[0])/rx-1) + sq((v-r[1])/ry-1));
        mask *= p.feather > 0 ? step(0, p.feather, (1-q)*fminf(rx, ry)) : (q < 1);
    }
    if (mask <= 0.0f) return splat3(0);
    u -= 0.5f; v -= 0.5f;
    int x0 = (int)floorf(u), y0 = (int)floorf(v);
    float fx = u-x0, fy = v-y0;
    int left = clamp_index((int)floorf(r[0]), p.sw), right = clamp_index((int)ceilf(r[2])-1, p.sw);
    int top = clamp_index((int)floorf(r[1]), p.sh), bottom = clamp_index((int)ceilf(r[3])-1, p.sh);
    v3 rgb = splat3(0);
    for (int b = 0; b < 2; ++b) for (int a = 0; a < 2; ++a) {
        float w = (a ? fx : 1-fx) * (b ? fy : 1-fy);
        if (w <= 0) continue;
        float coverage;
        v3 c = comp_texel(p, min(max(x0+a, left), right), min(max(y0+b, top), bottom), coverage);
        alpha += w*coverage;
        rgb = rgb + c*(w*coverage);
    }
    rgb = rgb * (1.0f / fmaxf(alpha, 1e-8f));
    alpha *= mask;
    return alpha > 0 ? comp_look(p, rgb) : rgb;
}

__device__ inline float comp_blend(int mode, float b, float s) {
    if (mode == 1) return b+s;
    if (mode == 2) return b+s-b*s;
    if (mode == 3) return b*s;
    if (mode == 4) return b < 0.5f ? 2*b*s : 1-2*(1-b)*(1-s);
    if (mode == 5) {
        float d = b < 0.25f ? ((16*b-12)*b+4)*b : sqrtf(b);
        return s < 0.5f ? b-(1-2*s)*b*(1-b) : b+(2*s-1)*(d-b);
    }
    return s;
}

__device__ v3 comp_push(const Comp& p, int y, float x, float cut) {
    bool outgoing = x < cut;
    float local = outgoing ? x + p.w-cut : x-cut;
    const float* source = (const float*)(outgoing ? p.src : p.aux);
    int a = (int)floorf(local);
    u64 row = (u64)y * p.w;
    return mix(read3(source, row + clamp_index(a,p.w)), read3(source,row + clamp_index(a+1,p.w)), local-a);
}

extern "C" __global__ void compose_frame(const Comp* params) {
    const Comp& p = *params;
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x >= p.w || y >= p.h) return;
    u64 i = (u64)y*p.w+x;
    if (p.mode == 0) {
        write3((float*)p.dst, i, load3(p.tint));
        ((float*)p.depth)[i] = 1e9f;
    } else if (p.mode == 1) {
        write3((float*)p.dst, i, read3((const float*)p.src, i));
    } else if (p.mode == 2 || p.mode == 3) {
        float a;
        v3 s = comp_sample(p, x, y, i, a);
        if (p.mode == 3) ((float*)p.dst)[i] = a*(p.submode == 1 ? clamp01(comp_luma(s)) : 1.0f);
        else if (a > 0.0f) {
            v3 b = read3((const float*)p.dst, i);
            if (p.submode) s = mk(comp_blend(p.submode,b.x,s.x), comp_blend(p.submode,b.y,s.y), comp_blend(p.submode,b.z,s.z));
            write3((float*)p.dst, i, mix(b, s, a));
        }
    } else if (p.mode == 4) {
        v3 a = read3((const float*)p.src, i), b = read3((const float*)p.aux, i), c;
        float t = p.opacity, cut = p.w * (1-t);
        if (t <= 0.0f) c = a;
        else if (t >= 1.0f) c = b;
        else if (p.submode == 1) c = t < 0.5f ? mix(a,load3(p.tint),t*2) : mix(load3(p.tint),b,t*2-1);
        else if (p.submode == 2) {
            float edge = fmaxf(p.feather, 0.01f);
            float sweep = (p.w+2*edge)*t-edge;
            c = mix(a,b,1-step(sweep-edge,sweep+edge,x+0.5f));
        } else if (p.submode == 3) c = comp_push(p,y,x,cut);
        else if (p.submode == 4) {
            const float radius = fmaxf(p.feather, 0.0f) * sinf(3.14159265f*t);
            c = splat3(0);
            for (int j = -4; j <= 4; ++j) c = c + comp_push(p,y,x+j*radius/4,cut)*(5-abs(j));
            c = c * (1.0f/25);
        } else c = mix(a,b,t);
        write3((float*)p.dst,i,c);
    } else if (p.mode == 5) {
        float gap = p.feather > 0 ? fmaxf(0, (p.h - p.w/p.feather)*0.5f) : 0.0f;
        v3 c = y+0.5f < gap || y+0.5f >= p.h-gap ? splat3(0) : comp_encode(comp_look(p, read3((const float*)p.src, i)));
        unsigned char* out = (unsigned char*)p.dst + i*3;
        out[0] = (unsigned char)(clamp01(c.x)*255+0.5f);
        out[1] = (unsigned char)(clamp01(c.y)*255+0.5f);
        out[2] = (unsigned char)(clamp01(c.z)*255+0.5f);
        if (p.aux) {
            unsigned short* wide = (unsigned short*)p.aux + i*3;
            wide[0] = (unsigned short)(clamp01(c.x)*65535+0.5f);
            wide[1] = (unsigned short)(clamp01(c.y)*65535+0.5f);
            wide[2] = (unsigned short)(clamp01(c.z)*65535+0.5f);
        }
    } else if (p.mode == 6) {
        const unsigned char* src = (const unsigned char*)p.src + i*3;
        unsigned short* dst = (unsigned short*)p.dst + i*3;
        for (int k = 0; k < 3; ++k) dst[k] = src[k]*257u;
    }
}
