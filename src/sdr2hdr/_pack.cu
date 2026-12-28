// Match core._torch_linear_to_pq and color.yuv420p10_planes exactly.
// Disable FMA contraction to preserve the rounding of individual torch operations.
// Input is nonnegative linear BT.2020 RGB after gain and peak limiting.
constexpr float kr = 0.2627f, kg = 0.6780f, kb = 0.0593f;
__device__ float pq(float v, float scale, float top) {
    const float p = powf(fminf(top, fmaxf(0.f, v * scale)), 2610.f / 16384.f);
    return powf((3424.f / 4096.f + 2413.f / 128.f * p) / (1.f + 2392.f / 128.f * p), 2523.f / 32.f);
}
__device__ float clip(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }
__device__ float2 interpolate(const float2 *p, int w, int h, int x, int y) {
    // Chroma centers are at (2*col, 2*row + 0.5). Replicate outside edges.
    int row = y / 2, col = x / 2;
    int neighbor = min(h - 1, max(0, row + ((y & 1) ? 1 : -1)));
    float2 a = p[row * w + col], b = p[neighbor * w + col];
    float2 c = make_float2(.75f * a.x + .25f * b.x, .75f * a.y + .25f * b.y);
    if ((x & 1) && col + 1 < w) {
        a = p[row * w + col + 1];
        b = p[neighbor * w + col + 1];
        c = make_float2((c.x + (.75f * a.x + .25f * b.x)) * .5f,
                        (c.y + (.75f * a.y + .25f * b.y)) * .5f);
    }
    return c;
}
__device__ float light(float b, float r) {
    float g = -(kb * b + kr * r) * (float)(1.0 / .678);
    return kb * expf(10.f * b) + kr * expf(10.f * r) + kg * expf(10.f * g);
}
__device__ unsigned short code(float x, float lo, float hi) {
    return (unsigned short)__float2int_rn(clip(x, lo, hi));
}
extern "C" __global__ void convert(int stage, int w, int h, const float *rgb, float4 *full,
                                   float2 *low, float2 *corrected, const float *noise,
                                   unsigned short *out, double scale, double top, int dither) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int size = w * h;
    // Stage 0 writes Y, B-Y, R-Y, exp(Y * 5.5 * log(2)) at full resolution.
    if (stage == 0) {
        if (i >= size)
            return;
        float r = pq(rgb[3 * i], scale, top), g = pq(rgb[3 * i + 1], scale, top),
              b = pq(rgb[3 * i + 2], scale, top);
        float y = kr * r + kg * g + kb * b;
        full[i] = make_float4(y, b - y, r - y, expf(y * (float)3.8123094930796992));
    } else if (stage == 1 || stage == 2) {
        if (i >= size / 4)
            return;
        // Stage 1 downsamples across two rows with a [1,2,1]/4 horizontal filter.
        // Stage 2 repeats it on the reconstruction for a bounded residual correction.
        int x = 2 * (i % (w / 2)), y = 2 * (i / (w / 2));
        float db = 0, dr = 0, weight = 0;
#pragma unroll
        for (int u = 0; u < 3; u++) {
            int xx = max(x + (u == 2 ? -1 : u), 0);
            float4 a = full[y * w + xx], b = full[(y + 1) * w + xx];
            float2 ca = stage == 1 ? make_float2(a.y, a.z) : interpolate(low, w / 2, h / 2, xx, y);
            float2 cb =
                stage == 1 ? make_float2(b.y, b.z) : interpolate(low, w / 2, h / 2, xx, y + 1);
            float k = (u == 0 ? .25f : .125f);
            db += k * (a.w * ca.x + b.w * cb.x);
            dr += k * (a.w * ca.y + b.w * cb.y);
            weight += k * (a.w + b.w);
        }
        db /= weight;
        dr /= weight;
        if (stage == 1)
            low[i] = make_float2(db, dr);
        else {
            float2 p = low[i];
            float b = p.x + clip(p.x - db, -.03f, .03f);
            float r = p.y + clip(p.y - dr, -.03f, .03f);
            corrected[i] = make_float2(b, r);
            out[size + i] = code(512.f + b * (float)(448. / (1. - .0593)), 64, 960);
            out[size + size / 4 + i] = code(512.f + r * (float)(448. / (1. - .2627)), 64, 960);
        }
    } else {
        if (i >= size)
            return;
        // Stage 3 compensates luma for the reconstructed chroma before dither.
        float4 a = full[i];
        float2 c = interpolate(corrected, w / 2, h / 2, i % w, i / w);
        float y = a.x + clip(logf(light(a.y, a.z) / light(c.x, c.y)), -1, 1) * .1f;
        if (dither)
            y += noise[i] * clip(y * 1023.f, 0, 1);
        out[i] = code(64.f + 876.f * y, 64, 940);
    }
}
