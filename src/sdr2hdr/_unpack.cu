// At 2:1 subsampling, all supported chroma coordinates are exact quarters.
// Cubic convolution (a = -0.75), weights for taps [-1, 0, 1, 2] times 256.
__device__ __constant__ int taps[4][4] = {
    {0, 256, 0, 0}, {-27, 225, 67, -9}, {-24, 152, 152, -24}, {-9, 67, 225, -27}
};

template <typename T>
__device__ void interpolate(const T *p, int w, int h, int qx, int qy,
                            int neutral, float &u, float &v) {
    // Subtract the phase before division so negative edge coordinates floor.
    int x = (qx - (qx & 3)) / 4, y = (qy - (qy & 3)) / 4;
    u = v = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float cb = 0.f, cr = 0.f;
        int row = min(h - 1, max(0, y + j - 1)) * w;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = row + min(w - 1, max(0, x + k - 1));
            float weight = taps[qx & 3][k] / 256.f;
            cb += weight * (p[i] - neutral);
            cr += weight * (p[i + w*h] - neutral);
        }
        float weight = taps[qy & 3][j] / 256.f;
        u += weight * cb;
        v += weight * cr;
    }
}

extern "C" __global__ void unpack(int w, int h, int high, int dx, int dy,
                                  int black, int neutral, double scale, double rv,
                                  double gu, double gv, double bu,
                                  const unsigned char *data, float *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w*h)
        return;
    int qx = 2 * (i % w) - dx, qy = 2 * (i / w) - dy;
    const unsigned short *words = reinterpret_cast<const unsigned short *>(data);
    float y = ((high ? words[i] : data[i]) - black) * (float)scale;
    float u, v;
    if (high)
        interpolate(words + w*h, w/2, h/2, qx, qy, neutral, u, v);
    else
        interpolate(data + w*h, w/2, h/2, qx, qy, neutral, u, v);
    out[3*i]     = y + (float)rv * v;
    out[3*i + 1] = y + (float)gu * u + (float)gv * v;
    out[3*i + 2] = y + (float)bu * u;
}
