// Pointwise part of SDRToHDRProcessor._torch_masks. All inputs are linear
// BT.709 float32. Read RGB once and keep shared intermediates in registers.
__device__ float unit(float x) { return fminf(1.f, fmaxf(0.f, x)); }

extern "C" __global__ void masks(int w, int h, int planar, const float *rgb, const float *luma,
                                 const float *chroma, const float *maximum,
                                 const float *blur, const float *vertical,
                                 double floor_value, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = w * h;
    if (i >= n)
        return;
    int base = planar ? i : 3 * i, stride = planar ? n : 1;
    float r = rgb[base], g = rgb[base + stride], b = rgb[base + 2 * stride];
    float y = luma[i], spread = chroma[i], detail = fabsf(y - blur[i]);
    float sum = fmaxf(r + g + b, 1e-6f);
    float rn = r / sum, gn = g / sum, bn = b / sum;
    float neutral = 1.f - unit(spread / fmaxf(y, 1e-4f));

    // Skin, noise, specular highlights and sky.
    out[i] = rn > .32f && rn < .55f && gn > .24f && gn < .42f && r > b && g > b * .85f;
    float noise = unit(detail / fmaxf(y + .05f, .05f) * 6.f);
    out[n + i] = noise * unit(((float)floor_value - y) * (float)(1. / fmax(floor_value, .0001)));
    out[2*n + i] = unit(unit((y - .58f) * (float)(1. / .42)) * (.45f + .55f * neutral));
    out[3*n + i] = b > g && g > r ? unit((b - r) * 2.4f) * vertical[i / w] : 0.f;

    // Clipped white and highly saturated midtones.
    float bright = unit((y - .72f) * (float)(1. / .22));
    float flat = 1.f - unit(detail * (float)(1. / .035));
    out[4*n + i] = unit(bright * (.5f + .5f * neutral) * flat);
    float saturation = spread / fmaxf(maximum[i], .0001f);
    float mid = 1.f - unit(fabsf(y - .45f) * (float)(1. / .45));
    out[5*n + i] = unit((saturation - .18f) * (float)(1. / .42)) * (.35f + .65f * mid);

    // Memory colours.
    float foliage = gn > rn && gn > bn && gn > .34f ? unit((gn - bn) * 3.2f) : 0.f;
    float warm = rn > gn && gn > bn && rn > .38f ? unit((rn - bn) * 2.8f) : 0.f;
    float cyan = bn > rn && bn > .32f ? unit((bn - rn) * 3.f) : 0.f;
    float valid = unit((y - .08f) * (float)(1. / .22)) * (1.f - unit((y - .92f) * (float)(1. / .08)));
    out[6*n + i] = fmaxf(fmaxf(foliage, warm), cyan) * valid;
}
