// Copyright (c) 2027 lennix1337. PolyForm Noncommercial 1.0.0; commercial use needs a paid license.
// Flat pictures filmed by a moving camera: resampling and filtering, paintings cut into depth planes, a sheet of
// paper on a table, flakes in front of the lens and the grade of the finished picture. Sampling follows OpenCV's
// conventions (pixel centres, cubic with a = -0.75, coverage-weighted area), in 8-bit display values.

struct Img {
    u64 src, dst, a, b, c;
    int w, h, sw, sh;
    int i0, i1, i2, i3;
    float f[16];
};

__device__ inline float to_byte(float v) { return clampf(floorf(v + 0.5f), 0.0f, 255.0f); }

__device__ inline void cubic_weights(float x, float* w) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1.0f) - 5.0f * A) * (x + 1.0f) + 8.0f * A) * (x + 1.0f) - 4.0f * A;
    w[1] = ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
    w[2] = ((A + 2.0f) * (1.0f - x) - (A + 3.0f)) * (1.0f - x) * (1.0f - x) + 1.0f;
    w[3] = 1.0f - w[0] - w[1] - w[2];
}

__device__ inline int clamp_index(int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); }
__device__ inline int mirror(int v, int n) {  // fedcba|abcdefgh|hgfedcb
    int m = v % (2 * n);
    if (m < 0) m += 2 * n;
    return m >= n ? 2 * n - 1 - m : m;
}
__device__ inline int mirror101(int v, int n) {  // gfedcb|abcdefgh|gfedcba
    if (n == 1) return 0;
    int m = v % (2 * n - 2);
    if (m < 0) m += 2 * n - 2;
    return m >= n ? 2 * n - 2 - m : m;
}

// Cubic sample of a one-channel float image with clamped edges.
__device__ inline float cubic_clamped(const float* src, int sw, int sh, float x, float y) {
    float xf = floorf(x), yf = floorf(y), wx[4], wy[4], sum = 0.0f;
    cubic_weights(x - xf, wx);
    cubic_weights(y - yf, wy);
    for (int j = 0; j < 4; j++) {
        const float* row = src + (u64)clamp_index((int)yf + j - 1, sh) * sw;
        float line = 0.0f;
        for (int i = 0; i < 4; i++) line += wx[i] * row[clamp_index((int)xf + i - 1, sw)];
        sum += wy[j] * line;
    }
    return sum;
}

// Resizes. i0 channels, i1 source is float, i2 result is float, i3 filter (0 area, 1 linear, 2 cubic).
// f0, f1: source pixels per output pixel; f2: if f3 is set, the result is 255 where the value exceeds f2, else 0;
// f4: exponent applied to source values as fractions of 255 (1 leaves them).
extern "C" __global__ void img_resize(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    int n = P->i0, sw = P->sw, sh = P->sh;
    float sx = P->f[0], sy = P->f[1], gamma = P->f[4];
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto read = [&](int i, int j, int c) {
        u64 at = ((u64)j * sw + i) * n + c;
        float v = P->i1 ? ((const float*)P->src)[at] : (float)((const unsigned char*)P->src)[at];
        return gamma == 1.0f ? v : powf(v / 255.0f, gamma) * 255.0f;
    };
    if (P->i3 == 0) {
        float x0 = x * sx, x1 = fminf(x0 + sx, (float)sw), y0 = y * sy, y1 = fminf(y0 + sy, (float)sh), total = 0.0f;
        for (int j = (int)y0; j < sh && j < y1; j++) {
            float wy = fminf(y1, j + 1.0f) - fmaxf(y0, (float)j);
            if (wy <= 1e-4f) continue;
            for (int i = (int)x0; i < sw && i < x1; i++) {
                float w = (fminf(x1, i + 1.0f) - fmaxf(x0, (float)i)) * wy;
                if (w <= 1e-4f) continue;
                for (int c = 0; c < n; c++) sum[c] += w * read(i, j, c);
                total += w;
            }
        }
        for (int c = 0; c < n; c++) sum[c] /= total;
    } else {
        float px = (x + 0.5f) * sx - 0.5f, py = (y + 0.5f) * sy - 0.5f;
        float xf = floorf(px), yf = floorf(py), wx[4], wy[4];
        int first = 0, taps = 4;
        if (P->i3 == 1) {
            first = 1;
            taps = 2;
            wx[1] = 1.0f - (px - xf);
            wx[2] = px - xf;
            wy[1] = 1.0f - (py - yf);
            wy[2] = py - yf;
        } else {
            cubic_weights(px - xf, wx);
            cubic_weights(py - yf, wy);
        }
        for (int j = first; j < first + taps; j++) {
            int row = clamp_index((int)yf + j - 1, sh);
            for (int i = first; i < first + taps; i++) {
                int col = clamp_index((int)xf + i - 1, sw);
                for (int c = 0; c < n; c++) sum[c] += wx[i] * wy[j] * read(col, row, c);
            }
        }
    }
    for (int c = 0; c < n; c++) {
        u64 at = ((u64)y * P->w + x) * n + c;
        float v = sum[c];
        if (P->f[3] != 0.0f) v = v > P->f[2] ? 255.0f : 0.0f;
        if (P->i2) ((float*)P->dst)[at] = v;
        else ((unsigned char*)P->dst)[at] = (unsigned char)to_byte(v);
    }
}

// One pass of a separable filter. i0 axis (0 across, 1 down), i1 radius, i2 channels, i3 source type
// (0 byte, 1 float, 2 unsigned int); f0 set writes floats, else rounded bytes; a: 2 * radius + 1 weights.
extern "C" __global__ void img_blur(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const float* weights = (const float*)P->a;
    int n = P->i2, r = P->i1;
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int k = -r; k <= r; k++) {
        int i = P->i0 ? x : mirror101(x + k, P->w), j = P->i0 ? mirror101(y + k, P->h) : y;
        u64 at = ((u64)j * P->w + i) * n;
        float w = weights[k + r];
        for (int c = 0; c < n; c++) {
            float v = P->i3 == 1 ? ((const float*)P->src)[at + c]
                    : P->i3 == 2 ? (float)((const u32*)P->src)[at + c]
                                 : (float)((const unsigned char*)P->src)[at + c];
            sum[c] += w * v;
        }
    }
    for (int c = 0; c < n; c++) {
        u64 at = ((u64)y * P->w + x) * n + c;
        if (P->f[0] != 0.0f) ((float*)P->dst)[at] = sum[c];
        else ((unsigned char*)P->dst)[at] = (unsigned char)to_byte(sum[c]);
    }
}

// One pass of a dilation of a grey byte image. i0 axis, i1 radius.
extern "C" __global__ void img_dilate(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    const unsigned char* src = (const unsigned char*)P->src;
    unsigned char most = 0;
    for (int k = -P->i1; k <= P->i1; k++) {
        int i = P->i0 ? x : x + k, j = P->i0 ? y + k : y;
        if (i < 0 || j < 0 || i >= P->w || j >= P->h) continue;
        unsigned char v = src[(u64)j * P->w + i];
        if (v > most) most = v;
    }
    ((unsigned char*)P->dst)[(u64)y * P->w + x] = most;
}

// One depth plane as RGBA bytes. src: the picture (RGB); a: what is behind the nearer things (RGB) and b: where it
// shows (grey), both 0 for none; c: the alpha of the plane (grey), 0 for opaque.
extern "C" __global__ void img_plane(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    u64 at = (u64)y * P->w + x;
    const unsigned char* image = (const unsigned char*)P->src + 3 * at;
    unsigned char* out = (unsigned char*)P->dst + 4 * at;
    float keep = P->b ? ((const unsigned char*)P->b)[at] / 255.0f : 0.0f;
    for (int c = 0; c < 3; c++) {
        float v = image[c];
        if (P->a) v = v * (1.0f - keep) + ((const unsigned char*)P->a)[3 * at + c] * keep;
        out[c] = (unsigned char)v;
    }
    out[3] = P->c ? ((const unsigned char*)P->c)[at] : 255;
}

// A window of an RGBA plane over the float picture. f0: source pixels per output pixel, f1, f2: source position of
// the first output pixel; i0 set draws the farthest plane, else the plane is laid over what is there.
extern "C" __global__ void layer_view(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    float px = P->f[0] * x + P->f[1], py = P->f[0] * y + P->f[2];
    float xf = floorf(px), yf = floorf(py), wx[4], wy[4], sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cubic_weights(px - xf, wx);
    cubic_weights(py - yf, wy);
    for (int j = 0; j < 4; j++) {
        const unsigned char* row = (const unsigned char*)P->src + 4 * (u64)clamp_index((int)yf + j - 1, P->sh) * P->sw;
        for (int i = 0; i < 4; i++) {
            const unsigned char* p = row + 4 * clamp_index((int)xf + i - 1, P->sw);
            float w = wx[i] * wy[j];
            for (int c = 0; c < 4; c++) sum[c] += w * p[c];
        }
    }
    float* out = (float*)P->dst + 3 * ((u64)y * P->w + x);
    float a = to_byte(sum[3]) / 255.0f;
    for (int c = 0; c < 3; c++) out[c] = P->i0 ? to_byte(sum[c]) : out[c] * (1.0f - a) + to_byte(sum[c]) * a;
}

// A sheet laid on a wooden table, as RGB bytes. src: the sheet (float RGB, sw x sh) at offset i0 in both axes;
// a: 12 x 18 uneven tone of the paper; b: 14 x 900 grain of the wood; c: the sheet's shadow along x (w values) and
// along y (h values). f0..f2: colour of the paper, f3..f5: colour of the wood.
extern "C" __global__ void sheet_table(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    unsigned char* out = (unsigned char*)P->dst + 3 * ((u64)y * P->w + x);
    int i = x - P->i0, j = y - P->i0;
    float rgb[3];
    if (i >= 0 && j >= 0 && i < P->sw && j < P->sh) {
        float blot = cubic_clamped((const float*)P->a, 12, 18, (i + 0.5f) * 12.0f / P->sw - 0.5f,
                                   (j + 0.5f) * 18.0f / P->sh - 0.5f);
        const float* sheet = (const float*)P->src + 3 * ((u64)j * P->sw + i);
        for (int c = 0; c < 3; c++) rgb[c] = sheet[c] * (0.86f + 0.24f * blot) * P->f[c];
    } else {
        float wood = cubic_clamped((const float*)P->b, 14, 900, (x + 0.5f) * 14.0f / P->w - 0.5f,
                                   (y + 0.5f) * 900.0f / P->h - 0.5f);
        const float* shadow = (const float*)P->c;
        float shade = 1.0f - 0.7f * shadow[x] * shadow[P->w + y];
        for (int c = 0; c < 3; c++) rgb[c] = (0.5f + wood) * P->f[3 + c] * shade;
    }
    for (int c = 0; c < 3; c++) out[c] = (unsigned char)clampf(rgb[c], 0.0f, 255.0f);
}

// The table in perspective. f0..f8: the matrix from picture pixels to table pixels.
extern "C" __global__ void sheet_view(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    float d = P->f[6] * x + P->f[7] * y + P->f[8];
    float px = (P->f[0] * x + P->f[1] * y + P->f[2]) / d, py = (P->f[3] * x + P->f[4] * y + P->f[5]) / d;
    float xf = floorf(px), yf = floorf(py), wx[4], wy[4], sum[3] = {0.0f, 0.0f, 0.0f};
    cubic_weights(px - xf, wx);
    cubic_weights(py - yf, wy);
    for (int j = 0; j < 4; j++) {
        const unsigned char* row = (const unsigned char*)P->src + 3 * (u64)mirror((int)yf + j - 1, P->sh) * P->sw;
        for (int i = 0; i < 4; i++) {
            const unsigned char* p = row + 3 * mirror((int)xf + i - 1, P->sw);
            for (int c = 0; c < 3; c++) sum[c] += wx[i] * wy[j] * p[c];
        }
    }
    float* out = (float*)P->dst + 3 * ((u64)y * P->w + x);
    for (int c = 0; c < 3; c++) out[c] = to_byte(sum[c]);
}

__device__ inline float candle(const Img* P, int gx, int gy) {
    float dx = gx * 4.0f - P->f[0], dy = gy * 4.0f - P->f[1];
    return P->f[2] + P->f[3] / (1.0f + (dx * dx + dy * dy) / (P->f[4] * P->f[4]));
}

// Soft toward the far and near edges (a: a blurred copy), then one lamp on the table. f0, f1 lamp position in pixels,
// f2 light everywhere, f3 light of the lamp, f4 its reach, f5..f7 tint.
extern "C" __global__ void sheet_light(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    u64 at = 3 * ((u64)y * P->w + x);
    float row = fabsf(-1.0f + 2.0f * y / (P->h - 1));
    float soft = clamp01((row - 0.45f) / 0.55f);
    // The light is computed every fourth pixel and interpolated.
    int cw = (P->w + 3) / 4, ch = (P->h + 3) / 4;
    float lx = (x + 0.5f) * cw / P->w - 0.5f, ly = (y + 0.5f) * ch / P->h - 0.5f;
    int x0 = (int)floorf(lx), y0 = (int)floorf(ly);
    float fx = lx - x0, fy = ly - y0;
    int xa = clamp_index(x0, cw), xb = clamp_index(x0 + 1, cw), ya = clamp_index(y0, ch), yb = clamp_index(y0 + 1, ch);
    float light = (candle(P, xa, ya) * (1.0f - fx) + candle(P, xb, ya) * fx) * (1.0f - fy) +
                  (candle(P, xa, yb) * (1.0f - fx) + candle(P, xb, yb) * fx) * fy;
    float* out = (float*)P->dst + at;
    const float* blurred = (const float*)P->a + at;
    for (int c = 0; c < 3; c++) out[c] = (out[c] * (1.0f - soft) + blurred[c] * soft) * light * P->f[5 + c];
}

// Coverage of a thick line with round ends. f0, f1 and f2, f3: its ends in pixels; f4: half its width.
extern "C" __global__ void chalk_line(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    float ax = P->f[0], ay = P->f[1], bx = P->f[2] - ax, by = P->f[3] - ay;
    float k = clamp01(((x - ax) * bx + (y - ay) * by) / (bx * bx + by * by + 1e-6f));
    float dx = x - ax - k * bx, dy = y - ay - k * by;
    ((float*)P->dst)[(u64)y * P->w + x] = clamp01(P->f[4] + 0.5f - sqrtf(dx * dx + dy * dy));
}

// Chalk of colour f1..f3 over the float picture where a (coverage) says, at most f0 opaque.
extern "C" __global__ void chalk_over(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    u64 at = (u64)y * P->w + x;
    float cover = ((const float*)P->a)[at] * P->f[0];
    float* out = (float*)P->dst + 3 * at;
    for (int c = 0; c < 3; c++) out[c] = out[c] * (1.0f - cover) + out[c] * P->f[1 + c] * cover;
}

// Anti-aliased discs, one thread each. a: x, y, radius of i0 discs; dst: unsigned int coverage 0..255.
extern "C" __global__ void flake_draw(const Img* P) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= P->i0) return;
    const float* d = (const float*)P->a + 3 * k;
    float cx = d[0], cy = d[1], r = d[2] + 1.0f;
    for (int y = max((int)(cy - r), 0); y <= min((int)(cy + r) + 1, P->h - 1); y++)
        for (int x = max((int)(cx - r), 0); x <= min((int)(cx + r) + 1, P->w - 1); x++) {
            float cover = clamp01(r - sqrtf(sq(x - cx) + sq(y - cy)));
            if (cover > 0.0f) atomicMax((u32*)P->dst + (u64)y * P->w + x, (u32)(cover * 255.0f + 0.5f));
        }
}

extern "C" __global__ void flake_clear(const Img* P) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (u64)P->w * P->h) ((u32*)P->dst)[i] = 0u;
}

// Lays the blurred coverage (a, bytes) over the float picture in one colour (f0..f2) with strength f3.
extern "C" __global__ void flake_over(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    u64 at = (u64)y * P->w + x;
    float a = ((const unsigned char*)P->a)[at] / 255.0f * P->f[3];
    float* out = (float*)P->dst + 3 * at;
    for (int c = 0; c < 3; c++) out[c] = out[c] * (1.0f - a) + P->f[c] * a;
}

// A coarse field (a: sw x sh) stretched over the picture with its first cell at f0, f1 and cells of f2 x f3 pixels.
// As OpenCV 5 does, a source column further left than one field width is read as that column.
extern "C" __global__ void field_view(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    float px = fmaxf((x - P->f[0]) / P->f[2], -(float)P->sw), py = (y - P->f[1]) / P->f[3];
    float xf = floorf(px), yf = floorf(py), wx[4], wy[4], sum = 0.0f;
    cubic_weights(px - xf, wx);
    cubic_weights(py - yf, wy);
    for (int j = 0; j < 4; j++) {
        const float* row = (const float*)P->a + (u64)mirror((int)yf + j - 1, P->sh) * P->sw;
        for (int i = 0; i < 4; i++) sum += wx[i] * wy[j] * row[mirror((int)xf + i - 1, P->sw)];
    }
    ((float*)P->dst)[(u64)y * P->w + x] = sum;
}

__device__ inline float stretched(const float* src, int sw, int sh, int x, int y, int w, int h) {
    float px = (x + 0.5f) * sw / w - 0.5f, py = (y + 0.5f) * sh / h - 0.5f;
    int x0 = (int)floorf(px), y0 = (int)floorf(py);
    float fx = px - x0, fy = py - y0;
    int xa = clamp_index(x0, sw), xb = clamp_index(x0 + 1, sw), ya = clamp_index(y0, sh), yb = clamp_index(y0 + 1, sh);
    return (src[ya * sw + xa] * (1.0f - fx) + src[ya * sw + xb] * fx) * (1.0f - fy) +
           (src[yb * sw + xa] * (1.0f - fx) + src[yb * sw + xb] * fx) * fy;
}

// The float picture (src) to finished bytes (dst): cloud shadow (a: float field, 0 for none), lift, contrast, tint,
// vignette (b: sw x sh) and grain (c: half-size normal noise). f0..f2 tint, f3 lift, f4 depth of the cloud shadow.
extern "C" __global__ void develop(const Img* P) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= P->w || y >= P->h) return;
    u64 i = (u64)y * P->w + x;
    const float* in = (const float*)P->src + 3 * i;
    unsigned char* out = (unsigned char*)P->dst + 3 * i;
    float shade = P->a ? 1.0f - P->f[4] + 2.0f * P->f[4] * ((const float*)P->a)[i] : 1.0f;
    float fall = stretched((const float*)P->b, P->sw, P->sh, x, y, P->w, P->h);
    float grain = stretched((const float*)P->c, P->w / 2, P->h / 2, x, y, P->w, P->h) * 3.2f;
    for (int c = 0; c < 3; c++) {
        float v = clamp01(in[c] / 255.0f * shade * P->f[3]);
        v = v * 0.55f + v * v * (3.0f - 2.0f * v) * 0.45f;
        out[c] = (unsigned char)clampf(v * P->f[c] * fall * 255.0f + grain, 0.0f, 255.0f);
    }
}
