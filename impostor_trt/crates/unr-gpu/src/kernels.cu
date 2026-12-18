// kernels.cu - warp / feature / compose kernels for the TensorRT impostor runner.
// Compiled at start-up with NVRTC (no nvcc needed). Port of train_neural_impostor.warp_sources_cam + view_impostor_3d.panels.
//
// Layout conventions (identical to the PyTorch code):
//   * every source view is stored as uint8 [NCH=11][Ws][Ws]: 0-2 rgb, 3-5 normals, 6-8 pad(rgb), 9/10 fp16 depth lo/hi byte
//   * nrm16  = world-space, normalised, masked normals as fp16 [view][3][Ws][Ws]   (built once by k_prep_views)
//   * depth16 = depth / R as fp16 bits [view][Ws][Ws]; mask = depth > 0
//   * rot is row-major rot[i][j] = axis_j[i]  (columns are the camera x/y/z axes in world), world = rot * cam
//   * camera space looks down -Z, +Y up, +X right
//
// Cameras. SOURCE views are always the full frame at Ws x Ws: pixel (px,py) -> ray ((px+.5-Ws/2)/f_s, -(py+.5-Ws/2)/f_s, -1)
// with f_s = (Ws/2)/h_full. The TARGET camera is (Wt, ht): a Wt x Wt grid whose frame spans +-ht in tangent space,
// ray = (xn*ht, yn*ht, -1), xn = (px+.5)/Wt*2-1, yn = 1-(py+.5)/Wt*2. ht = h_full and Wt = Ws is the classic same-camera
// case; a smaller ht is a tight crop (--multires models), and Wt may be any resolution up to Ws.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;

// Self-contained 3-vector so the file never depends on NVRTC's predefined vector types.
struct Vec3 { float x, y, z; };
__device__ __forceinline__ Vec3 mk3(float x, float y, float z) { Vec3 v; v.x = x; v.y = y; v.z = z; return v; }
#define float3 Vec3
#define make_float3 mk3

#define NCH 11
#define NFEAT 13
#define INF_BITS 0x7F800000u

// ---- per-frame parameter block (float[40], uploaded once per frame) ---------------------------------------------
#define P_TPOS 0      // target camera position (R units)        [3]
#define P_TROT 3      // target camera rotation, row-major       [9]
#define P_IDX 12      // source view indices                     [6]
#define P_BARY 18     // barycentric weights                     [6]
#define P_VALID 24    // source valid flags (0/1)                [6]
#define P_VIEW_T 30   // dataset view shown as the "original"
#define P_CHAN 31     // 0 rgb, 1 normals, 2 rgb|normals, 3 depth, 4 rgb|normals|depth
#define P_SRC 32      // 0 neural, 1 original, 2 compare, 3 error
#define P_HT 33       // target camera half-extent in tangent units (h_full = tan(fov/2) is the full frame)
#define P_REL 34      // ht / h_full: the central fraction of the full source frame the target camera spans

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

extern "C" {

// ------------------------------------------------------------------------------------------------------------
// Asset upload helpers
// ------------------------------------------------------------------------------------------------------------
// raw u8 [n][NCH][HW]  ->  depth16 [n][HW] and nrm16 [n][3][HW] (world space, normalised, masked), like prepare_batch.
__global__ void k_prep_views(const u8* raw, const float* vrot, u16* nrm16, u16* depth16, int n, int HW, int cam_space) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int v = blockIdx.y;
    if (p >= HW || v >= n) return;
    const u8* base = raw + (size_t)v * NCH * HW;
    u16 d = (u16)base[9 * HW + p] | ((u16)base[10 * HW + p] << 8);
    depth16[(size_t)v * HW + p] = d;
    float m = h2f(d) > 0.f ? 1.f : 0.f;

    float x[3];
#pragma unroll
    for (int c = 0; c < 3; c++) x[c] = (float)base[(3 + c) * HW + p] / 255.0f * 2.0f - 1.0f;
    float nn = sqrtf(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    float inv = 1.0f / fmaxf(nn, 1e-6f);
#pragma unroll
    for (int c = 0; c < 3; c++) x[c] *= inv;
    if (cam_space) {
        const float* R = vrot + v * 9;
        float y0 = R[0] * x[0] + R[1] * x[1] + R[2] * x[2];
        float y1 = R[3] * x[0] + R[4] * x[1] + R[5] * x[2];
        float y2 = R[6] * x[0] + R[7] * x[1] + R[8] * x[2];
        x[0] = y0; x[1] = y1; x[2] = y2;
    }
#pragma unroll
    for (int c = 0; c < 3; c++) nrm16[((size_t)v * 3 + c) * HW + p] = f2h(x[c] * m);
}

// ------------------------------------------------------------------------------------------------------------
// Warp stage 1: z-buffered forward splat of the K source depth maps into the target camera
// ------------------------------------------------------------------------------------------------------------
__global__ void k_fill_u32(u32* buf, u32 v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = v;
}

// Engines without a depth output (impostor): the warp's fused depth (0 = hole) stands in for the network depth in the viewer.
__global__ void k_d0_to_half(const float* d0, u16* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2h(d0[i]);
}

// Signature model (no warp): the 16-d target viewpoint the network is conditioned on, built from the frame parameters.
// Same layout as train_neural_texture_geometry_signature.view_vector(pos, rot):
//   [0..3) d = pos / max(|pos|, 1e-6)                         (only the direction: the dolly distance is invisible to this model)
//   [3..6) camera x axis = column 0 of rot, [6..9) y axis = column 1, [9..12) z axis = column 2     (rot row-major: R[r*3 + c])
//   [12] sin(elevation) = d.z   [13] cos(elevation) = sqrt(1 - d.z^2)   [14] sin(azimuth)   [15] cos(azimuth), azimuth = atan2(d.y, d.x)
// One thread per output element (each recomputes the few scalars it needs); launched with 16 threads.
__global__ void k_view_vec(const float* P, u16* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16) return;
    const float* pt = P + P_TPOS;
    const float* R = P + P_TROT;
    float inv = 1.0f / fmaxf(sqrtf(pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]), 1e-6f);
    float d0 = pt[0] * inv, d1 = pt[1] * inv, d2 = pt[2] * inv;
    float v;
    if (i < 3) {
        v = (i == 0) ? d0 : ((i == 1) ? d1 : d2);
    } else if (i < 12) {
        int axis = (i - 3) / 3, row = (i - 3) % 3;
        v = R[row * 3 + axis];
    } else {
        float el_s = clampf(d2, -1.0f, 1.0f);
        float az = atan2f(d1, d0);
        v = (i == 12) ? el_s : ((i == 13) ? sqrtf(fmaxf(1.0f - el_s * el_s, 0.0f)) : ((i == 14) ? sinf(az) : cosf(az)));
    }
    out[i] = f2h(v);
}

// one thread per SOURCE pixel (grid Ws*Ws x K); the z-buffer lives in the TARGET grid (K x Wt*Wt)
__global__ void k_splat(const u16* depth16, const float* vpos, const float* vrot, const float* P, u32* zbuf, int K,
                        int Ws, int Wt, float f_s) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    int HWs = Ws * Ws, HWt = Wt * Wt;
    if (p >= HWs || k >= K) return;
    if (P[P_VALID + k] < 0.5f) return;
    int vi = (int)P[P_IDX + k];
    float d = h2f(depth16[(size_t)vi * HWs + p]);
    if (!(d > 0.f)) return;

    float cxs = 0.5f * (float)Ws;
    float u = (float)(p % Ws) + 0.5f, v = (float)(p / Ws) + 0.5f;
    float cs[3] = {(u - cxs) / f_s * d, -(v - cxs) / f_s * d, -d};

    const float* Rs = vrot + vi * 9;
    const float* ps = vpos + vi * 3;
    const float* Rt = P + P_TROT;
    const float* pt = P + P_TPOS;
    float dp[3] = {ps[0] - pt[0], ps[1] - pt[1], ps[2] - pt[2]};

    float ct[3];
#pragma unroll
    for (int i = 0; i < 3; i++) {
        float m0 = Rt[0 * 3 + i] * Rs[0 * 3 + 0] + Rt[1 * 3 + i] * Rs[1 * 3 + 0] + Rt[2 * 3 + i] * Rs[2 * 3 + 0];
        float m1 = Rt[0 * 3 + i] * Rs[0 * 3 + 1] + Rt[1 * 3 + i] * Rs[1 * 3 + 1] + Rt[2 * 3 + i] * Rs[2 * 3 + 1];
        float m2 = Rt[0 * 3 + i] * Rs[0 * 3 + 2] + Rt[1 * 3 + i] * Rs[1 * 3 + 2] + Rt[2 * 3 + i] * Rs[2 * 3 + 2];
        ct[i] = m0 * cs[0] + m1 * cs[1] + m2 * cs[2] +
                (Rt[0 * 3 + i] * dp[0] + Rt[1 * 3 + i] * dp[1] + Rt[2 * 3 + i] * dp[2]);
    }
    float dt = -ct[2];
    if (!(dt > 1e-3f)) return;
    float ht = P[P_HT];
    float half = 0.5f * (float)Wt;
    float fx = half * (1.f + ct[0] / (dt * ht));
    float fy = half * (1.f - ct[1] / (dt * ht));
    if (!(fx >= 0.f && fx < (float)Wt && fy >= 0.f && fy < (float)Wt)) return;   // floor(x) in [0, Wt)
    int ix = (int)floorf(fx), iy = (int)floorf(fy);
    atomicMin(&zbuf[(size_t)k * HWt + iy * Wt + ix], __float_as_uint(dt));  // positive floats order like uints
}

// one pass of close_holes: an empty (+inf) pixel takes the min of its 3x3 neighbourhood
__device__ __forceinline__ u32 close_px(const u32* z, int p, int W, int H) {
    u32 v = z[p];
    if (v != INF_BITS) return v;
    int px = p % W, py = p / W;
    u32 m = INF_BITS;
    for (int dy = -1; dy <= 1; dy++) {
        int y = py + dy;
        if (y < 0 || y >= H) continue;
        for (int dx = -1; dx <= 1; dx++) {
            int x = px + dx;
            if (x < 0 || x >= W) continue;
            u32 q = z[y * W + x];
            m = q < m ? q : m;
        }
    }
    return m;
}

// target grid (W = H = Wt)
__global__ void k_close(const u32* zin, u32* zout, int K, int W, int H) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y;
    int HW = W * H;
    if (p >= HW || k >= K) return;
    zout[(size_t)k * HW + p] = close_px(zin + (size_t)k * HW, p, W, H);
}

// last close pass fused with the min over the K views -> fused target depth (0 = hole)
__global__ void k_close_min(const u32* zin, float* d0, int K, int W, int H) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = W * H;
    if (p >= HW) return;
    u32 best = INF_BITS;
    for (int k = 0; k < K; k++) {
        u32 v = close_px(zin + (size_t)k * HW, p, W, H);
        best = v < best ? v : best;
    }
    d0[p] = best == INF_BITS ? 0.f : __uint_as_float(best);
}

// ------------------------------------------------------------------------------------------------------------
// Warp stage 2: backward-sample every source at the target surface points -> network input tensors
// ------------------------------------------------------------------------------------------------------------
// grid_sample(bilinear, zeros padding, align_corners=False) of rgb(pad)/255, normals and mask at pixel-space (fx,fy)
__device__ __forceinline__ void bilinear7(const u8* base, const u16* nrm, const u16* dep, int W, int H, float fx,
                                          float fy, float* o) {
#pragma unroll
    for (int i = 0; i < 7; i++) o[i] = 0.f;
    float x0f = floorf(fx), y0f = floorf(fy);
    if (x0f < -1.f || x0f > (float)W || y0f < -1.f || y0f > (float)H) return;
    int x0 = (int)x0f, y0 = (int)y0f;
    float ax = fx - x0f, ay = fy - y0f;
    int HW = W * H;
#pragma unroll
    for (int dy = 0; dy < 2; dy++) {
#pragma unroll
        for (int dx = 0; dx < 2; dx++) {
            int xx = x0 + dx, yy = y0 + dy;
            if (xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
            float w = (dx ? ax : 1.f - ax) * (dy ? ay : 1.f - ay);
            int q = yy * W + xx;
#pragma unroll
            for (int c = 0; c < 3; c++) {
                o[c] += w * ((float)base[(6 + c) * HW + q] / 255.0f);
                o[3 + c] += w * h2f(nrm[c * HW + q]);
            }
            o[6] += w * (h2f(dep[q]) > 0.f ? 1.f : 0.f);
        }
    }
}

// one thread per TARGET pixel (Wt*Wt); sources are sampled on their own Ws grid
__global__ void k_warp(const u8* raw, const u16* nrm16, const u16* depth16, const float* vpos, const float* vrot,
                       const float* P, const float* d0buf, u16* feats, u16* glob, u16* wrgb_o, u16* wnrm_o, u16* vv_o,
                       int K, int Ws, int Wt, float f_s, float vis_tol) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int HWt = Wt * Wt, HWs = Ws * Ws;
    if (p >= HWt) return;
    float cxs = 0.5f * (float)Ws;
    float ht = P[P_HT];
    float xn = ((float)(p % Wt) + 0.5f) / (float)Wt * 2.f - 1.f;
    float yn = 1.f - ((float)(p / Wt) + 0.5f) / (float)Wt * 2.f;
    float d0 = d0buf[p];
    float vt = d0 > 0.f ? 1.f : 0.f;
    const float* tR = P + P_TROT;
    const float* tp = P + P_TPOS;

    float r0 = xn * ht, r1 = yn * ht;
    float cam[3] = {r0 * d0, r1 * d0, -d0};
    float world[3];
#pragma unroll
    for (int i = 0; i < 3; i++) world[i] = tR[i * 3 + 0] * cam[0] + tR[i * 3 + 1] * cam[1] + tR[i * 3 + 2] * cam[2] + tp[i];

    // global channels: depth/3, valid, world-space unit ray
    float rn = sqrtf(r0 * r0 + r1 * r1 + 1.f);
    float ru[3] = {r0 / rn, r1 / rn, -1.f / rn};
    glob[0 * HWt + p] = f2h(d0 / 3.0f);
    glob[1 * HWt + p] = f2h(vt);
#pragma unroll
    for (int i = 0; i < 3; i++)
        glob[(2 + i) * HWt + p] = f2h(tR[i * 3 + 0] * ru[0] + tR[i * 3 + 1] * ru[1] + tR[i * 3 + 2] * ru[2]);

    float tn = sqrtf(tp[0] * tp[0] + tp[1] * tp[1] + tp[2] * tp[2]);
    float dir_t[3] = {tp[0] / fmaxf(tn, 1e-12f), tp[1] / fmaxf(tn, 1e-12f), tp[2] / fmaxf(tn, 1e-12f)};
    float vtv[3] = {tp[0] - world[0], tp[1] - world[1], tp[2] - world[2]};
    float vtn = fmaxf(sqrtf(vtv[0] * vtv[0] + vtv[1] * vtv[1] + vtv[2] * vtv[2]), 1e-6f);
    vtv[0] /= vtn; vtv[1] /= vtn; vtv[2] /= vtn;

    for (int k = 0; k < K; k++) {
        int vi = (int)P[P_IDX + k];
        bool valid = P[P_VALID + k] > 0.5f;
        float bary = P[P_BARY + k];
        const float* sp = vpos + vi * 3;
        const float* sR = vrot + vi * 9;
        if (p == 0) vv_o[k] = f2h(valid ? 1.f : 0.f);

        float rel[3] = {world[0] - sp[0], world[1] - sp[1], world[2] - sp[2]};
        float cs[3];
#pragma unroll
        for (int i = 0; i < 3; i++) cs[i] = sR[0 * 3 + i] * rel[0] + sR[1 * 3 + i] * rel[1] + sR[2 * 3 + i] * rel[2];
        float zs = -cs[2];
        float zsc = fmaxf(zs, 1e-3f);
        float uu = cxs + f_s * cs[0] / zsc;
        float vv = cxs - f_s * cs[1] / zsc;
        bool inb = (uu >= 0.f) && (uu < (float)Ws) && (vv >= 0.f) && (vv < (float)Ws) && (zs > 1e-3f);

        // F.grid_sample(align_corners=False): grid = 2*u/W - 1 -> pixel = ((grid + 1) * W - 1) / 2
        float gx = 2.f * uu / (float)Ws - 1.f, gy = 2.f * vv / (float)Ws - 1.f;
        float fx = ((gx + 1.f) * (float)Ws - 1.f) * 0.5f;
        float fy = ((gy + 1.f) * (float)Ws - 1.f) * 0.5f;

        const u8* base = raw + (size_t)vi * NCH * HWs;
        const u16* nrm = nrm16 + (size_t)vi * 3 * HWs;
        const u16* dep = depth16 + (size_t)vi * HWs;
        float s[7];
        bilinear7(base, nrm, dep, Ws, Ws, fx, fy, s);

        // nearest depth sample (round half to even, zero outside)
        float ixn = rintf(fx), iyn = rintf(fy);
        float dsamp = 0.f;
        if (ixn >= 0.f && ixn < (float)Ws && iyn >= 0.f && iyn < (float)Ws) dsamp = h2f(dep[(int)iyn * Ws + (int)ixn]);

        float dz = zs - dsamp;
        bool have = inb && (dsamp > 0.f) && (vt > 0.5f);
        float vis = (have && fabsf(dz) < vis_tol && valid) ? 1.f : 0.f;
        float dz_c = have ? clampf(dz / vis_tol, -2.f, 2.f) : 0.f;

        float vsv[3] = {sp[0] - world[0], sp[1] - world[1], sp[2] - world[2]};
        float vsn = fmaxf(sqrtf(vsv[0] * vsv[0] + vsv[1] * vsv[1] + vsv[2] * vsv[2]), 1e-6f);
        vsv[0] /= vsn; vsv[1] /= vsn; vsv[2] /= vsn;
        float cos_t = clampf(s[3] * vtv[0] + s[4] * vtv[1] + s[5] * vtv[2], -1.f, 1.f);
        float cos_s = clampf(s[3] * vsv[0] + s[4] * vsv[1] + s[5] * vsv[2], -1.f, 1.f);

        float sn = sqrtf(sp[0] * sp[0] + sp[1] * sp[1] + sp[2] * sp[2]);
        float dir_s[3] = {sp[0] / fmaxf(sn, 1e-12f), sp[1] / fmaxf(sn, 1e-12f), sp[2] / fmaxf(sn, 1e-12f)};
        float ang = acosf(clampf(dir_s[0] * dir_t[0] + dir_s[1] * dir_t[1] + dir_s[2] * dir_t[2], -1.f, 1.f)) / 0.5f;

        // un-masked samples feed the blend; the feature tensor is masked by the target validity
#pragma unroll
        for (int c = 0; c < 3; c++) {
            wrgb_o[((size_t)k * 3 + c) * HWt + p] = f2h(s[c]);
            wnrm_o[((size_t)k * 3 + c) * HWt + p] = f2h(s[3 + c]);
        }
        float ft[NFEAT] = {s[0], s[1], s[2], s[3], s[4], s[5], vis, s[6], dz_c, bary, ang, cos_t, cos_s};
        u16* fo = feats + (size_t)k * NFEAT * HWt + p;
#pragma unroll
        for (int c = 0; c < NFEAT; c++) fo[(size_t)c * HWt] = f2h(ft[c] * vt);
    }
}

// ------------------------------------------------------------------------------------------------------------
// Compose: network output (Wt grid) + ground-truth view (Ws grid, cropped to the target frame) -> display image
// (panel layout, upscale, error heat-maps), packed 0x00RRGGBB
// ------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float3 heat(float x) {
    const float pal[5][3] = {{0.f, 0.f, 4.f}, {87.f, 16.f, 110.f}, {188.f, 55.f, 84.f}, {249.f, 142.f, 9.f}, {252.f, 255.f, 164.f}};
    x = clampf(x, 0.f, 1.f) * 4.f;
    int i = (int)floorf(x);
    i = i > 3 ? 3 : i;
    float f = x - (float)i;
    return make_float3(((1.f - f) * pal[i][0] + f * pal[i + 1][0]) / 255.f,
                       ((1.f - f) * pal[i][1] + f * pal[i + 1][1]) / 255.f,
                       ((1.f - f) * pal[i][2] + f * pal[i + 1][2]) / 255.f);
}

// depth in R units (camera at 2.5 R, the object within ~1.15 R of the centre) -> palette, near = bright
__device__ __forceinline__ float3 depth_col(float d) { return heat(1.f - (d - 1.3f) / 2.4f); }

// what is interpolated between neighbouring pixels
struct NetS { float3 col; float3 n; float al; float d; };   // display colour of the network output, its normal, alpha, depth
struct GtS { float3 col; float3 n; float m; float d; };     // display colour of the ground truth, its normal, foreground mask, depth

__device__ __forceinline__ float3 mix3(float3 a, float3 b, float t) {
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}
__device__ __forceinline__ NetS mixN(NetS a, NetS b, float t) {
    NetS r; r.col = mix3(a.col, b.col, t); r.n = mix3(a.n, b.n, t); r.al = a.al + (b.al - a.al) * t; r.d = a.d + (b.d - a.d) * t; return r;
}
__device__ __forceinline__ GtS mixG(GtS a, GtS b, float t) {
    GtS r; r.col = mix3(a.col, b.col, t); r.n = mix3(a.n, b.n, t); r.m = a.m + (b.m - a.m) * t; r.d = a.d + (b.d - a.d) * t; return r;
}

// network pixel q (chan: 0 rgb composited over the background / 1 normals / 2 depth)
__device__ NetS net_at(int chan, int q, int HW, const u16* o_rgb, const u16* o_nrm, const u16* o_alpha, const u16* o_depth, float3 bg) {
    NetS s;
    s.al = 1.f / (1.f + expf(-h2f(o_alpha[q])));
    float r[3], n[3];
    for (int i = 0; i < 3; i++) {
        r[i] = h2f(o_rgb[i * HW + q]);
        n[i] = h2f(o_nrm[i * HW + q]);
    }
    s.n = make_float3(n[0], n[1], n[2]);
    s.d = h2f(o_depth[q]);
    if (chan == 0)
        s.col = make_float3(s.al * r[0] + (1.f - s.al) * bg.x, s.al * r[1] + (1.f - s.al) * bg.y, s.al * r[2] + (1.f - s.al) * bg.z);
    else if (chan == 1)
        s.col = make_float3(s.al * (n[0] * .5f + .5f) + (1.f - s.al) * .5f, s.al * (n[1] * .5f + .5f) + (1.f - s.al) * .5f,
                            s.al * (n[2] * .5f + .5f) + (1.f - s.al) * .5f);
    else {
        float3 dc = depth_col(s.d);
        s.col = make_float3(s.al * dc.x + (1.f - s.al) * .5f, s.al * dc.y + (1.f - s.al) * .5f, s.al * dc.z + (1.f - s.al) * .5f);
    }
    return s;
}

// ground-truth pixel q of dataset view vt. Normals are stored masked (0 outside), so colour = 0.5 + 0.5 n shows grey there.
__device__ GtS gt_at(int chan, int vt, int q, int HW, const u8* raw, const u16* nrm16, const u16* depth16) {
    GtS g;
    g.d = h2f(depth16[(size_t)vt * HW + q]);
    g.m = g.d > 0.f ? 1.f : 0.f;
    float n[3];
    for (int i = 0; i < 3; i++) n[i] = h2f(nrm16[((size_t)vt * 3 + i) * HW + q]);
    g.n = make_float3(n[0], n[1], n[2]);
    if (chan == 0)
        g.col = make_float3((float)raw[((size_t)vt * NCH + 0) * HW + q] / 255.0f, (float)raw[((size_t)vt * NCH + 1) * HW + q] / 255.0f,
                            (float)raw[((size_t)vt * NCH + 2) * HW + q] / 255.0f);
    else if (chan == 1)
        g.col = make_float3(n[0] * .5f + .5f, n[1] * .5f + .5f, n[2] * .5f + .5f);
    else
        g.col = g.m > 0.5f ? depth_col(g.d) : make_float3(.5f, .5f, .5f);
    return g;
}

__global__ void k_compose(const u16* o_rgb, const u16* o_nrm, const u16* o_alpha, const u16* o_depth, const u8* raw, const u16* nrm16,
                          const u16* depth16, const float* P, u32* out, int Ws, int Wt, int tile, int cols, int rows,
                          int smooth, float bg0, float bg1, float bg2) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int OW = cols * tile, OH = rows * tile;
    if (ox >= OW || oy >= OH) return;
    int HWt = Wt * Wt, HWs = Ws * Ws;
    int col = ox / tile, row = oy / tile;
    float lx = (float)(ox - col * tile) + 0.5f, ly = (float)(oy - row * tile) + 0.5f;

    int chanmode = (int)P[P_CHAN], srcmode = (int)P[P_SRC], vt = (int)P[P_VIEW_T];
    int nsrc = srcmode == 2 ? 2 : (srcmode == 3 ? 3 : 1);
    // channel modes: 0 rgb, 1 normals, 2 rgb|normals, 3 depth, 4 rgb|normals|depth. Panel channel: 0 rgb, 1 normals, 2 depth.
    int nch = chanmode == 2 ? 2 : (chanmode == 4 ? 3 : 1);
    int chan, src;
    if (nsrc == 1) {                       // one source: channels side by side
        chan = nch == 1 ? (chanmode == 3 ? 2 : chanmode) : col;
        src = srcmode == 1 ? 1 : 0;
    } else {                               // several sources: one row per channel
        chan = nch == 1 ? (chanmode == 3 ? 2 : chanmode) : row;
        src = col;
    }
    float3 bg = make_float3(bg0, bg1, bg2);

    // network sample position (pixel space of the Wt grid) and ground-truth sample position (pixel space of the Ws grid).
    // The target frame is the central `rel` fraction of the full source frame (crop_resize in the training code).
    float sx = lx * (float)Wt / (float)tile - 0.5f, sy = ly * (float)Wt / (float)tile - 0.5f;
    float rel = P[P_REL];
    float gx = (lx / (float)tile * 2.f - 1.f) * rel, gy = (ly / (float)tile * 2.f - 1.f) * rel;
    float tx = ((gx + 1.f) * (float)Ws - 1.f) * 0.5f, ty = ((gy + 1.f) * (float)Ws - 1.f) * 0.5f;

    bool need_net = src != 1, need_gt = src != 0;
    NetS ns; ns.col = make_float3(0.f, 0.f, 0.f); ns.n = ns.col; ns.al = 0.f; ns.d = 0.f;
    GtS gs; gs.col = ns.col; gs.n = ns.col; gs.m = 0.f; gs.d = 0.f;
    if (smooth) {
        if (need_net) {
            float x0f = floorf(sx), y0f = floorf(sy);
            float ax = sx - x0f, ay = sy - y0f;
            int x0 = (int)x0f, y0 = (int)y0f;
            int xa = min(max(x0, 0), Wt - 1), xb = min(max(x0 + 1, 0), Wt - 1);
            int ya = min(max(y0, 0), Wt - 1), yb = min(max(y0 + 1, 0), Wt - 1);
            NetS c00 = net_at(chan, ya * Wt + xa, HWt, o_rgb, o_nrm, o_alpha, o_depth, bg);
            NetS c10 = net_at(chan, ya * Wt + xb, HWt, o_rgb, o_nrm, o_alpha, o_depth, bg);
            NetS c01 = net_at(chan, yb * Wt + xa, HWt, o_rgb, o_nrm, o_alpha, o_depth, bg);
            NetS c11 = net_at(chan, yb * Wt + xb, HWt, o_rgb, o_nrm, o_alpha, o_depth, bg);
            ns = mixN(mixN(c00, c10, ax), mixN(c01, c11, ax), ay);
        }
        if (need_gt) {
            float x0f = floorf(tx), y0f = floorf(ty);
            float ax = tx - x0f, ay = ty - y0f;
            int x0 = (int)x0f, y0 = (int)y0f;
            int xa = min(max(x0, 0), Ws - 1), xb = min(max(x0 + 1, 0), Ws - 1);
            int ya = min(max(y0, 0), Ws - 1), yb = min(max(y0 + 1, 0), Ws - 1);
            GtS c00 = gt_at(chan, vt, ya * Ws + xa, HWs, raw, nrm16, depth16);
            GtS c10 = gt_at(chan, vt, ya * Ws + xb, HWs, raw, nrm16, depth16);
            GtS c01 = gt_at(chan, vt, yb * Ws + xa, HWs, raw, nrm16, depth16);
            GtS c11 = gt_at(chan, vt, yb * Ws + xb, HWs, raw, nrm16, depth16);
            gs = mixG(mixG(c00, c10, ax), mixG(c01, c11, ax), ay);
        }
    } else {
        if (need_net) {
            int xn = min(max((int)floorf(sx + 0.5f), 0), Wt - 1), yn = min(max((int)floorf(sy + 0.5f), 0), Wt - 1);
            ns = net_at(chan, yn * Wt + xn, HWt, o_rgb, o_nrm, o_alpha, o_depth, bg);
        }
        if (need_gt) {
            int xn = min(max((int)floorf(tx + 0.5f), 0), Ws - 1), yn = min(max((int)floorf(ty + 0.5f), 0), Ws - 1);
            gs = gt_at(chan, vt, yn * Ws + xn, HWs, raw, nrm16, depth16);
        }
    }

    float3 c;
    if (src == 0) {
        c = ns.col;
    } else if (src == 1) {
        c = gs.col;
    } else if (chan == 0) {
        c = heat((fabsf(ns.col.x - gs.col.x) + fabsf(ns.col.y - gs.col.y) + fabsf(ns.col.z - gs.col.z)) / 3.f / 0.25f);
    } else if (chan == 1) {
        float nl = fmaxf(sqrtf(ns.n.x * ns.n.x + ns.n.y * ns.n.y + ns.n.z * ns.n.z), 1e-6f);
        float gl = fmaxf(sqrtf(gs.n.x * gs.n.x + gs.n.y * gs.n.y + gs.n.z * gs.n.z), 1e-6f);
        float d = (ns.n.x * gs.n.x + ns.n.y * gs.n.y + ns.n.z * gs.n.z) / (nl * gl);
        float ang = acosf(clampf(d, -1.f, 1.f)) * (180.f / 3.14159265358979f);
        c = heat(gs.m > 0.5f ? ang / 30.f : (ns.al > 0.5f ? 1.f : 0.f));
    } else {                               // depth: |network - ground truth| in R units, 0.1 R = full scale
        c = heat(gs.m > 0.5f ? fabsf(ns.d - gs.d) / 0.1f : (ns.al > 0.5f ? 1.f : 0.f));
    }
    u32 r = (u32)(clampf(c.x, 0.f, 1.f) * 255.f + 0.5f);
    u32 g = (u32)(clampf(c.y, 0.f, 1.f) * 255.f + 0.5f);
    u32 b = (u32)(clampf(c.z, 0.f, 1.f) * 255.f + 0.5f);
    out[(size_t)oy * OW + ox] = (r << 16) | (g << 8) | b;
}

// ------------------------------------------------------------------------------------------------------------
// SCENE MODE: first-person camera, floor, light blocks, and the neural impostors composited with a z-buffer.
// Nothing here is rasterised: the floor / sky / light cubes are ray-traced analytically per pixel, and every placed
// asset arrives as the network output (rgb, normal, alpha, depth) of ITS OWN warp + TensorRT run (k_sprite).
// ------------------------------------------------------------------------------------------------------------
// scene parameter block (float[]), uploaded once per frame. SP_*, LIGHT_STRIDE, MAX_LIGHTS and the other caps come from the generated
// header (unr-gpu/src/scene_layout.rs). A light record is: pos[3], half size, colour[3], intensity, range,
// mode (0 normal, 1 ghost, 2 highlighted), pad[2]

__device__ __forceinline__ float3 add3(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 scl3(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3 mul3(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }

// the sky / fog colour follows the ambient light, so lowering it gives a night scene in which the light blocks shine
__device__ __forceinline__ float sky_k(float amb) { return 0.08f + 0.92f * clampf(amb, 0.f, 1.f); }

// Lambert light of all (non-ghost) light blocks at world point X with unit normal N
__device__ float3 scene_light(const float* P, float3 X, float3 N) {
    float3 acc = make_float3(0.f, 0.f, 0.f);
    int nl = (int)P[SP_NLIGHT];
    for (int i = 0; i < nl && i < MAX_LIGHTS; i++) {
        const float* L = P + SP_LIGHTS + i * LIGHT_STRIDE;
        if (L[9] > 0.5f && L[9] < 1.5f) continue;              // the placement ghost casts no light
        float lx = L[0] - X.x, ly = L[1] - X.y, lz = L[2] - X.z;
        float d2 = lx * lx + ly * ly + lz * lz;
        float r2 = L[8] * L[8];
        if (d2 >= r2) continue;
        float d = sqrtf(d2) + 1e-6f;
        float nd = fmaxf((N.x * lx + N.y * ly + N.z * lz) / d, 0.f);
        float f = 1.f - d2 / r2;
        float k = L[7] * nd * f * f;
        acc.x += L[4] * k;
        acc.y += L[5] * k;
        acc.z += L[6] * k;
    }
    return acc;
}

// one thread per screen pixel: sky, checker floor (z = 0) and the light cubes -> colour + scene z-depth
__global__ void k_scene_base(const float* P, float* sc, float* sz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int W = (int)P[SP_W], H = (int)P[SP_H];
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    const float* Rc = P + SP_CAM_ROT;
    const float* C = P + SP_CAM_POS;
    float rx = (((float)x + 0.5f) / (float)W * 2.f - 1.f) * P[SP_TH_H];
    float ry = (1.f - ((float)y + 0.5f) / (float)H * 2.f) * P[SP_TH_V];
    float dw[3];                       // world ray whose camera-space z is exactly -1, so its parameter t IS the z-depth
#pragma unroll
    for (int i = 0; i < 3; i++) dw[i] = Rc[i * 3 + 0] * rx + Rc[i * 3 + 1] * ry - Rc[i * 3 + 2];
    float amb = P[SP_AMBIENT], fogd = P[SP_FOG], sk = sky_k(amb);

    float dn = sqrtf(dw[0] * dw[0] + dw[1] * dw[1] + dw[2] * dw[2]);
    float el = clampf(dw[2] / dn, 0.f, 1.f);
    float3 hor = make_float3(0.70f * sk, 0.78f * sk, 0.88f * sk);
    float3 top = make_float3(0.26f * sk, 0.44f * sk, 0.80f * sk);
    float3 col = mix3(hor, top, sqrtf(el));
    float z = __uint_as_float(INF_BITS);

    if (dw[2] < -1e-4f && C[2] > 0.f) {
        float t = -C[2] / dw[2];
        float wx = C[0] + t * dw[0], wy = C[1] + t * dw[1];
        float fx = wx - floorf(wx), fy = wy - floorf(wy);
        float chk = ((((int)floorf(wx)) + ((int)floorf(wy))) & 1) ? 1.f : 0.f;
        float line = (fx < 0.03f || fy < 0.03f) ? 1.f : 0.f;
        float3 alb = mix3(make_float3(0.46f, 0.50f, 0.47f), make_float3(0.58f, 0.62f, 0.59f), chk);
        alb = mix3(alb, make_float3(0.30f, 0.33f, 0.33f), line * 0.6f);
        float3 lit = add3(make_float3(amb, amb, amb), scene_light(P, make_float3(wx, wy, 0.f), make_float3(0.f, 0.f, 1.f)));
        float f = 1.f - expf(-fogd * t);
        col = mix3(mul3(alb, lit), hor, f);
        z = t;
    }

    int nl = (int)P[SP_NLIGHT];
    for (int i = 0; i < nl && i < MAX_LIGHTS; i++) {
        const float* L = P + SP_LIGHTS + i * LIGHT_STRIDE;
        float hs = L[3];
        float tmin = -1e30f, tmax = 1e30f;
        int ax = 0;
        float sgn = 1.f;
        for (int a = 0; a < 3; a++) {
            float inv = 1.f / (fabsf(dw[a]) < 1e-9f ? 1e-9f : dw[a]);
            float t1 = (L[a] - hs - C[a]) * inv, t2 = (L[a] + hs - C[a]) * inv;
            float tn = fminf(t1, t2), tf = fmaxf(t1, t2);
            if (tn > tmin) { tmin = tn; ax = a; sgn = dw[a] > 0.f ? -1.f : 1.f; }
            tmax = fminf(tmax, tf);
        }
        if (!(tmin > 0.f && tmin < tmax && tmin < z)) continue;
        float e = 0.f;
        for (int a = 0; a < 3; a++) {
            float u = (C[a] + tmin * dw[a] - L[a]) / hs;
            if (a != ax) e = fmaxf(e, fabsf(u));
        }
        float shade = (ax == 2) ? (sgn > 0.f ? 1.15f : 0.55f) : (ax == 0 ? 0.9f : 0.75f);
        float k = shade * (e > 0.86f ? 0.45f : 1.f);                   // dark edges so the block reads as a block
        float3 lc = make_float3(L[4], L[5], L[6]);
        float3 cc = scl3(mix3(lc, make_float3(1.f, 1.f, 1.f), 0.35f), k);
        if (L[9] > 1.5f) cc = add3(cc, make_float3(0.18f, 0.18f, 0.18f));   // highlighted (under the crosshair)
        float al = (L[9] > 0.5f && L[9] < 1.5f) ? 0.55f : 1.f;           // ghost: translucent
        float f = 1.f - expf(-fogd * tmin);
        cc = mix3(cc, hor, f);
        col = mix3(col, cc, al);
        z = tmin;
    }
    sc[3 * idx + 0] = col.x;
    sc[3 * idx + 1] = col.y;
    sc[3 * idx + 2] = col.z;
    sz[idx] = z;
}

// Composites one neural-rendered object into the scene. Launched over the object's screen bounding rectangle.
// The sprite camera sits at the eye position (rotated to look at the object, optionally at a clamped virtual distance),
// so a screen pixel maps to a sprite pixel by a pure rotation (+ a zoom for the virtual distance).
// O = per-object record: [0] ht (sprite half extent, tangent), [1] object scale, [2] cos(yaw), [3] sin(yaw),
//     [4..13) sprite camera axes in WORLD space (row-major), [13] alpha multiplier, [14..17) additive tint,
//     [17] D/D' (real distance / virtual distance of the sprite camera), [18] D - D' in R units.
// aov: 0 = the lit picture; 1 = the surface NORMAL in world space (0.5 + 0.5 n); 2 = the sprite's ALPHA as grey. Both debug views still
// depth-test against the scene z, so they show exactly the pixels the lit picture would have covered (the Depth view needs no mode: it
// is `k_aov_depth` over the scene z after compositing).
__global__ void k_sprite(const float* P, const float* O, const u16* o_rgb, const u16* o_nrm, const u16* o_alpha, const u16* o_depth,
                         float* sc, float* sz, int Wt, int x0, int y0, int bw, int bh, int aov) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= bw || by >= bh) return;
    int W = (int)P[SP_W], H = (int)P[SP_H];
    int x = x0 + bx, y = y0 + by;
    if (x < 0 || y < 0 || x >= W || y >= H) return;
    int idx = y * W + x;
    const float* Rc = P + SP_CAM_ROT;
    const float* C = P + SP_CAM_POS;
    float rx = (((float)x + 0.5f) / (float)W * 2.f - 1.f) * P[SP_TH_H];
    float ry = (1.f - ((float)y + 0.5f) / (float)H * 2.f) * P[SP_TH_V];
    float dw[3];
#pragma unroll
    for (int i = 0; i < 3; i++) dw[i] = Rc[i * 3 + 0] * rx + Rc[i * 3 + 1] * ry - Rc[i * 3 + 2];

    const float* Rs = O + 4;
    float ds[3];                       // the ray in the sprite camera frame
#pragma unroll
    for (int j = 0; j < 3; j++) ds[j] = Rs[0 * 3 + j] * dw[0] + Rs[1 * 3 + j] * dw[1] + Rs[2 * 3 + j] * dw[2];
    if (!(ds[2] < -1e-5f)) return;
    float ht = O[0], zi = O[17];
    float a = ds[0] / (-ds[2]) * zi / ht, b = ds[1] / (-ds[2]) * zi / ht;
    if (!(a > -1.f && a < 1.f && b > -1.f && b < 1.f)) return;

    // sprite pixel (same convention as k_warp: xn = (px + .5) / Wt * 2 - 1, yn = 1 - (py + .5) / Wt * 2)
    float fx = (a + 1.f) * 0.5f * (float)Wt - 0.5f;
    float fy = (1.f - b) * 0.5f * (float)Wt - 0.5f;
    float x0f = floorf(fx), y0f = floorf(fy);
    float ax = fx - x0f, ay = fy - y0f;
    int HW = Wt * Wt;
    // alpha-weighted bilinear filtering: transparent texels (whose rgb / normal / depth are meaningless) do not bleed in
    float asum = 0.f, rgb[3] = {0.f, 0.f, 0.f}, nn[3] = {0.f, 0.f, 0.f}, dd = 0.f;
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int xx = min(max((int)x0f + dx, 0), Wt - 1), yy = min(max((int)y0f + dy, 0), Wt - 1);
            int q = yy * Wt + xx;
            float w = (dx ? ax : 1.f - ax) * (dy ? ay : 1.f - ay);
            float al = 1.f / (1.f + expf(-h2f(o_alpha[q])));
            float wa = w * al;
            asum += wa;
#pragma unroll
            for (int c = 0; c < 3; c++) {
                rgb[c] += wa * h2f(o_rgb[c * HW + q]);
                nn[c] += wa * h2f(o_nrm[c * HW + q]);
            }
            dd += wa * h2f(o_depth[q]);
        }
    }
    if (asum < 0.02f) return;
    float inv = 1.f / asum;
    float d = dd * inv;
    if (!(d > 0.f)) return;
    // scene z-depth of the surface point: its distance along the sprite axis (R units, shifted for the virtual camera),
    // converted to metres, divided by how much of the real ray points along that axis
    float t = O[1] * (d + O[18]) / (-ds[2]);
    if (!(t > 1e-3f) || !(t < sz[idx])) return;

    float nx = nn[0] * inv, ny = nn[1] * inv, nz = nn[2] * inv;
    float nl = fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), 1e-6f);
    nx /= nl; ny /= nl; nz /= nl;
    float cy = O[2], sy = O[3];
    float3 N = make_float3(cy * nx - sy * ny, sy * nx + cy * ny, nz);          // object-local -> world (yaw about Z)
    float3 X = make_float3(C[0] + t * dw[0], C[1] + t * dw[1], C[2] + t * dw[2]);
    float amb = P[SP_AMBIENT], sk = sky_k(amb);
    float3 lit = add3(make_float3(amb, amb, amb), scene_light(P, X, N));
    float3 alb = make_float3(fmaxf(rgb[0] * inv, 0.f), fmaxf(rgb[1] * inv, 0.f), fmaxf(rgb[2] * inv, 0.f));
    float3 col = add3(mul3(alb, lit), make_float3(O[14], O[15], O[16]));
    float f = 1.f - expf(-P[SP_FOG] * t);
    col = mix3(col, make_float3(0.70f * sk, 0.78f * sk, 0.88f * sk), f);

    float alpha = fminf(asum, 1.f) * O[13];
    if (aov == 1) {
        col = make_float3(N.x * 0.5f + 0.5f, N.y * 0.5f + 0.5f, N.z * 0.5f + 0.5f);
        alpha = fminf(asum, 1.f);
    } else if (aov == 2) {
        col = make_float3(1.f, 1.f, 1.f);
        alpha = fminf(asum, 1.f);
    }
    float* dst = sc + 3 * idx;
    dst[0] = dst[0] * (1.f - alpha) + col.x * alpha;
    dst[1] = dst[1] * (1.f - alpha) + col.y * alpha;
    dst[2] = dst[2] * (1.f - alpha) + col.z * alpha;
    if (asum >= 0.5f) sz[idx] = t;
}

// debug views of the scene buffers (`ScenePass::Aov`): fill the colour buffer with one grey level (the background of the normal / alpha
// views: the base pass's z is kept, so sprites still depth-test against the floor and the light cubes)
__global__ void k_aov_fill(float* sc, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 3 * n) sc[i] = v;
}

// Depth view: the scene z-depth (metres along the camera axis) as a palette, near = bright, `range` metres = black. Pixels nothing covers
// (sky, z = inf) are black. Reads the z the base and composite passes produced, so it is exactly what the picture was depth-tested with.
__global__ void k_aov_depth(const float* sz, float* sc, int W, int H, float range) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    float z = sz[i];
    float3 c = make_float3(0.f, 0.f, 0.f);
    if (z < range) c = heat(1.f - fmaxf(z, 0.f) / range);
    sc[3 * i + 0] = c.x;
    sc[3 * i + 1] = c.y;
    sc[3 * i + 2] = c.z;
}

// ------------------------------------------------------------------------------------------------------------
// DLSS SUPER RESOLUTION (scene mode, see pipeline/scene_gpu.rs and dlss/sr.rs)
// An object that needs more pixels than the highest native network resolution is rendered by the network at that resolution, with a
// sub-pixel jittered sprite camera, EVERY frame. k_sr_pack turns the network output into DLSS' inputs, DLSS upscales colour + alpha
// (history is kept per object), and k_sprite_sr composites that result; normals and depth stay at the native resolution.
//
// per-object parameter block B (float[32]):
//   [0..13)  current sprite camera: position[3], right[3], up[3], forward[3] (world, metres), half extent in tangent units (real window)
//   [13..26) the same camera one frame ago (equal to the current one on the first frame)
//   [26] metres per R, [27] D - D' (R units), [28] near, [29] far, [30] 1 = a previous frame exists, [31] motion-vector sign (+1 = previous - current)
// Output layouts (rows padded to 256 B): colour RGBA16F (straight colour 0..1 + alpha), depth R32F (hardware depth, 0 near .. 1 far,
// background 1), motion RG32F (render-grid pixels, jitter NOT included).
// ------------------------------------------------------------------------------------------------------------
__global__ void k_sr_pack(const float* B, const u16* o_rgb, const u16* o_alpha, const u16* o_depth,
                          u8* color, u8* depth_out, u8* mvec, int R, int pc, int pd, int pm) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= R || y >= R) return;
    int q = y * R + x, HW = R * R;
    float al = 1.f / (1.f + expf(-h2f(o_alpha[q])));
    float d = h2f(o_depth[q]);
    bool fg = al > 0.5f && d > 0.f;

    // colour: straight (non-premultiplied); the colour of transparent texels is meaningless, so it is zeroed
    u16* c = (u16*)(color + (size_t)y * pc) + 4 * x;
    float keep = al >= 0.02f ? 1.f : 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) c[i] = f2h(clampf(h2f(o_rgb[i * HW + q]), 0.f, 1.f) * keep);
    c[3] = f2h(al);

    const float* cp = B;
    const float* pp = B + 13;
    float z = B[26] * (d + B[27]);                  // distance along the sprite axis, metres
    float near_ = B[28], far_ = B[29];
    float hd = 1.f;
    if (fg) {
        float zc = fmaxf(z, near_ * 1.0001f);
        hd = clampf(far_ * (zc - near_) / ((far_ - near_) * zc), 0.f, 1.f);
    }
    *((float*)(depth_out + (size_t)y * pd) + x) = hd;

    float mvx = 0.f, mvy = 0.f;
    if (fg && B[30] > 0.5f) {
        float px = (float)x + 0.5f, py = (float)y + 0.5f;
        float nx = px / (float)R * 2.f - 1.f, ny = 1.f - py / (float)R * 2.f;
        float vx = nx * cp[12] * z, vy = ny * cp[12] * z;
        float rel[3];
#pragma unroll
        for (int i = 0; i < 3; i++) rel[i] = cp[i] + cp[3 + i] * vx + cp[6 + i] * vy + cp[9 + i] * z - pp[i];   // world point - previous eye
        float qx = rel[0] * pp[3] + rel[1] * pp[4] + rel[2] * pp[5];
        float qy = rel[0] * pp[6] + rel[1] * pp[7] + rel[2] * pp[8];
        float qz = rel[0] * pp[9] + rel[1] * pp[10] + rel[2] * pp[11];
        if (qz > 1e-4f) {
            float sx = ((qx / (qz * pp[12])) * 0.5f + 0.5f) * (float)R;
            float sy = (1.f - ((qy / (qz * pp[12])) * 0.5f + 0.5f)) * (float)R;
            mvx = (sx - px) * B[31];
            mvy = (sy - py) * B[31];
        }
    }
    float* m = (float*)(mvec + (size_t)y * pm) + 2 * x;
    m[0] = mvx;
    m[1] = mvy;
}

// k_sprite for an object upscaled by DLSS: colour + alpha come from DLSS' output (Wo x Wo, RGBA16F, row pitch `pitch` bytes, covering
// the same sprite window as the native sprite), normal / depth from the native Wt x Wt sprite. Lighting and fog are applied after the
// upscale, exactly as in k_sprite.
__global__ void k_sprite_sr(const float* P, const float* O, const u16* o_nrm, const u16* o_alpha, const u16* o_depth,
                            const u8* srcol, int pitch, int Wo, float* sc, float* sz, int Wt, int x0, int y0, int bw, int bh) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x;
    int by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx >= bw || by >= bh) return;
    int W = (int)P[SP_W], H = (int)P[SP_H];
    int x = x0 + bx, y = y0 + by;
    if (x < 0 || y < 0 || x >= W || y >= H) return;
    int idx = y * W + x;
    const float* Rc = P + SP_CAM_ROT;
    const float* C = P + SP_CAM_POS;
    float rx = (((float)x + 0.5f) / (float)W * 2.f - 1.f) * P[SP_TH_H];
    float ry = (1.f - ((float)y + 0.5f) / (float)H * 2.f) * P[SP_TH_V];
    float dw[3];
#pragma unroll
    for (int i = 0; i < 3; i++) dw[i] = Rc[i * 3 + 0] * rx + Rc[i * 3 + 1] * ry - Rc[i * 3 + 2];

    const float* Rs = O + 4;
    float ds[3];
#pragma unroll
    for (int j = 0; j < 3; j++) ds[j] = Rs[0 * 3 + j] * dw[0] + Rs[1 * 3 + j] * dw[1] + Rs[2 * 3 + j] * dw[2];
    if (!(ds[2] < -1e-5f)) return;
    float ht = O[0], zi = O[17];
    float a = ds[0] / (-ds[2]) * zi / ht, b = ds[1] / (-ds[2]) * zi / ht;
    if (!(a > -1.f && a < 1.f && b > -1.f && b < 1.f)) return;

    // native sprite: normal + depth (alpha-weighted bilinear, like k_sprite)
    float fx = (a + 1.f) * 0.5f * (float)Wt - 0.5f;
    float fy = (1.f - b) * 0.5f * (float)Wt - 0.5f;
    float x0f = floorf(fx), y0f = floorf(fy);
    float ax = fx - x0f, ay = fy - y0f;
    int HW = Wt * Wt;
    float asum = 0.f, nn[3] = {0.f, 0.f, 0.f}, dd = 0.f;
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int xx = min(max((int)x0f + dx, 0), Wt - 1), yy = min(max((int)y0f + dy, 0), Wt - 1);
            int q = yy * Wt + xx;
            float w = (dx ? ax : 1.f - ax) * (dy ? ay : 1.f - ay);
            float al = 1.f / (1.f + expf(-h2f(o_alpha[q])));
            float wa = w * al;
            asum += wa;
#pragma unroll
            for (int c = 0; c < 3; c++) nn[c] += wa * h2f(o_nrm[c * HW + q]);
            dd += wa * h2f(o_depth[q]);
        }
    }
    if (asum < 0.02f) return;
    float inv = 1.f / asum;
    float d = dd * inv;
    if (!(d > 0.f)) return;
    float t = O[1] * (d + O[18]) / (-ds[2]);
    if (!(t > 1e-3f) || !(t < sz[idx])) return;

    // DLSS result: straight colour + alpha, bilinear weighted by alpha
    float fxo = (a + 1.f) * 0.5f * (float)Wo - 0.5f;
    float fyo = (1.f - b) * 0.5f * (float)Wo - 0.5f;
    float xo0 = floorf(fxo), yo0 = floorf(fyo);
    float bxo = fxo - xo0, byo = fyo - yo0;
    float sa = 0.f, srgb[3] = {0.f, 0.f, 0.f};
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            int xx = min(max((int)xo0 + dx, 0), Wo - 1), yy = min(max((int)yo0 + dy, 0), Wo - 1);
            const u16* px = (const u16*)(srcol + (size_t)yy * pitch) + 4 * xx;
            float w = (dx ? bxo : 1.f - bxo) * (dy ? byo : 1.f - byo);
            float al = clampf(h2f(px[3]), 0.f, 1.f);
            sa += w * al;
#pragma unroll
            for (int c = 0; c < 3; c++) srgb[c] += w * al * h2f(px[c]);
        }
    }
    if (sa < 0.01f) return;
    float inv_s = 1.f / sa;

    float nx = nn[0] * inv, ny = nn[1] * inv, nz = nn[2] * inv;
    float nl = fmaxf(sqrtf(nx * nx + ny * ny + nz * nz), 1e-6f);
    nx /= nl; ny /= nl; nz /= nl;
    float cy = O[2], sy = O[3];
    float3 N = make_float3(cy * nx - sy * ny, sy * nx + cy * ny, nz);
    float3 X = make_float3(C[0] + t * dw[0], C[1] + t * dw[1], C[2] + t * dw[2]);
    float amb = P[SP_AMBIENT], sk = sky_k(amb);
    float3 lit = add3(make_float3(amb, amb, amb), scene_light(P, X, N));
    float3 alb = make_float3(fmaxf(srgb[0] * inv_s, 0.f), fmaxf(srgb[1] * inv_s, 0.f), fmaxf(srgb[2] * inv_s, 0.f));
    float3 col = add3(mul3(alb, lit), make_float3(O[14], O[15], O[16]));
    float f = 1.f - expf(-P[SP_FOG] * t);
    col = mix3(col, make_float3(0.70f * sk, 0.78f * sk, 0.88f * sk), f);

    float alpha = fminf(sa, 1.f) * O[13];
    float* dst = sc + 3 * idx;
    dst[0] = dst[0] * (1.f - alpha) + col.x * alpha;
    dst[1] = dst[1] * (1.f - alpha) + col.y * alpha;
    dst[2] = dst[2] * (1.f - alpha) + col.z * alpha;
    if (sa >= 0.5f) sz[idx] = t;
}

// plain device-to-device copy of fp16 data (scene mode keeps every object's network output in its own sprite slot)
__global__ void k_copy_u16(const u16* src, u16* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// float RGB scene -> packed 0x00RRGGBB display image
__global__ void k_scene_present(const float* sc, u32* out, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    u32 r = (u32)(clampf(sc[3 * i + 0], 0.f, 1.f) * 255.f + 0.5f);
    u32 g = (u32)(clampf(sc[3 * i + 1], 0.f, 1.f) * 255.f + 0.5f);
    u32 b = (u32)(clampf(sc[3 * i + 2], 0.f, 1.f) * 255.f + 0.5f);
    out[i] = (r << 16) | (g << 8) | b;
}

// ------------------------------------------------------------------------------------------------------------
// FU7FUNCTEST (curve-only pilot of Co6Funcnet; see pipeline/fu7.rs and train_fu7functest.py)
// The model works on POINTS along curves, not on pixels. Frame parameters are reused: P_IDX / P_BARY / P_VALID = the K source views,
// P_TPOS / P_TROT = the target camera, P_HT = h_full (the warped depth d0 is a FULL-frame target depth), P_REL = the tight crop of the
// target frame as a fraction of the full frame (the training script's per-asset half_ext / h_full), P_CHAN = the display mode:
//   0 learned curves | 1 learned + dropped candidates (grey) | 2 baseline 3 (visibility test only, no learning)
//   3 baseline (magenta, under) vs learned | 4 every candidate point (grey, under) + learned
// ------------------------------------------------------------------------------------------------------------
#define FU7_F_IN 24

// One thread per network point: n < K*Ps are the source views' points (every S-th of Pp), then Qs skeleton points (every Qstride-th).
// Writes the 23 features (masked by validity), the network's xy input (fp16, clamped), validity, and the float state for drawing.
// Port of build_inputs() in train_fu7functest.py: same projection, same visibility rule (3x3 min of the warped depth, tolerance
// vis_tol, x2 for contours), same feature order.
__global__ void k_fu7_features(const float* P, const float* vpos, const float* vrot,
                               const float* pos, const float* tg, const u8* typ_, const u8* vis_, const u8* cor_, const u8* val_, const int* cid_,
                               const float* sk_pos, const float* sk_tg, const u8* sk_typ, const u8* sk_val, const int* sk_cid,
                               const float* d0, u16* x_out, u16* xy_out, u16* valid_out, float* xy32, u32* flags, int* cid_out,
                               int K, int Pp, int S, int Ps, int Qs, int Qstride, int W, float h_full, float vis_tol) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int N = K * Ps + Qs;
    if (n >= N) return;
    const float* tp = P + P_TPOS;
    const float* tR = P + P_TROT;
    float hc = fmaxf(P[P_REL], 1e-4f) * h_full;      // half extent of the (tight) target frame, tangent units

    bool skel = n >= K * Ps;
    float p[3], t[3];
    int ty, slot, cidv;
    float visv, corv, angf = 0.f, bary = 0.f, skelf = 0.f, sx = 0.f, sy = 0.f;
    bool pv;
    if (!skel) {
        slot = n / Ps;
        int j = (n % Ps) * S;
        int vi = max((int)P[P_IDX + slot], 0);
        size_t o = (size_t)vi * Pp + j;
#pragma unroll
        for (int c = 0; c < 3; c++) { p[c] = pos[o * 3 + c]; t[c] = tg[o * 3 + c]; }
        ty = typ_[o];
        visv = (float)vis_[o] / 255.0f;
        corv = (float)cor_[o];
        cidv = cid_[o];
        pv = val_[o] != 0 && P[P_VALID + slot] > 0.5f;
        bary = P[P_BARY + slot];
        const float* sp = vpos + vi * 3;
        const float* sR = vrot + vi * 9;
        float rel[3] = {p[0] - sp[0], p[1] - sp[1], p[2] - sp[2]};
        float cs0 = 0.f, cs1 = 0.f, cs2 = 0.f;
#pragma unroll
        for (int i = 0; i < 3; i++) { cs0 += rel[i] * sR[i * 3 + 0]; cs1 += rel[i] * sR[i * 3 + 1]; cs2 += rel[i] * sR[i * 3 + 2]; }
        float dz = fmaxf(-cs2, 1e-3f);
        sx = cs0 / (dz * h_full);                    // where the point sits in its own source image
        sy = cs1 / (dz * h_full);
        float sn = fmaxf(sqrtf(sp[0] * sp[0] + sp[1] * sp[1] + sp[2] * sp[2]), 1e-12f);
        float tn = fmaxf(sqrtf(tp[0] * tp[0] + tp[1] * tp[1] + tp[2] * tp[2]), 1e-12f);
        angf = acosf(clampf((sp[0] * tp[0] + sp[1] * tp[1] + sp[2] * tp[2]) / (sn * tn), -1.f, 1.f)) / 0.5f;
    } else {
        slot = K;
        int j = (n - K * Ps) * Qstride;
#pragma unroll
        for (int c = 0; c < 3; c++) { p[c] = sk_pos[j * 3 + c]; t[c] = sk_tg[j * 3 + c]; }
        ty = sk_typ[j];
        visv = 1.f;
        corv = 0.f;
        cidv = sk_cid[j];
        pv = sk_val[j] != 0;
        skelf = 1.f;
    }

    // through the target camera: camera coords = (p - tp) @ tR (rot is row-major, columns are the camera axes in world)
    float rl[3] = {p[0] - tp[0], p[1] - tp[1], p[2] - tp[2]};
    float c[3] = {0.f, 0.f, 0.f}, tc[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 3; i++) {
#pragma unroll
        for (int j = 0; j < 3; j++) { c[j] += rl[i] * tR[i * 3 + j]; tc[j] += t[i] * tR[i * 3 + j]; }
    }
    float d = fmaxf(-c[2], 1e-3f);
    float xy0 = c[0] / (d * hc), xy1 = c[1] / (d * hc);
    float d20 = (tc[0] / d + c[0] * tc[2] / (d * d)) / hc;       // projected tangent direction in the target image
    float d21 = (tc[1] / d + c[1] * tc[2] / (d * d)) / hc;
    float dn = fmaxf(sqrtf(d20 * d20 + d21 * d21), 1e-9f);
    d20 /= dn; d21 /= dn;
    bool inb = fabsf(xy0) < 1.f && fabsf(xy1) < 1.f && c[2] < -1e-3f;
    bool pvalid = pv && inb;
    bool src_ok = visv > 0.5f;

    // visibility against the warped target depth (full-frame target camera, like Geom.splat + close_holes + 3x3 min-pool)
    float half = 0.5f * (float)W;
    float u = half * (1.f + c[0] / (d * h_full)), v = half * (1.f - c[1] / (d * h_full));
    bool inim = u >= 0.f && u < (float)W && v >= 0.f && v < (float)W;
    float havef = 0.f, vis_t = 0.f, dz_c = 0.f;
    if (inim) {
        int iu = min(max((int)floorf(u), 0), W - 1), iv = min(max((int)floorf(v), 0), W - 1);
        float m = 3.4e38f;
        for (int dy = -1; dy <= 1; dy++) {
            int yy = iv + dy;
            if (yy < 0 || yy >= W) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int xx = iu + dx;
                if (xx < 0 || xx >= W) continue;
                float q = d0[yy * W + xx];
                if (q > 0.f && q < m) m = q;
            }
        }
        if (m < 3.4e38f) {
            havef = 1.f;
            float dz = d - m;
            float tol = vis_tol * (1.f + ((ty == 0 || ty == 3) ? 1.f : 0.f));      // contours and interior curves are grazing: 2x
            vis_t = dz <= tol ? 1.f : 0.f;
            dz_c = clampf(dz / vis_tol, -2.f, 2.f);
        }
    }

    int tc3 = min(ty, 3);
    float xv[FU7_F_IN] = {xy0, xy1, d - 2.5f, d20, d21,
                          tc3 == 0 ? 1.f : 0.f, tc3 == 1 ? 1.f : 0.f, tc3 == 2 ? 1.f : 0.f, tc3 == 3 ? 1.f : 0.f,
                          src_ok ? 1.f : 0.f, dz_c, havef, vis_t, inb ? 1.f : 0.f, angf, bary, skelf,
                          clampf(sx, -3.f, 3.f), clampf(sy, -3.f, 3.f), corv,
                          slot == 0 ? 1.f : 0.f, slot == 1 ? 1.f : 0.f, slot == 2 ? 1.f : 0.f, slot == 3 ? 1.f : 0.f};
    float m = pvalid ? 1.f : 0.f;
#pragma unroll
    for (int i = 0; i < FU7_F_IN; i++) x_out[(size_t)n * FU7_F_IN + i] = f2h(xv[i] * m);
    xy_out[2 * n + 0] = f2h(clampf(xy0, -4.f, 4.f));
    xy_out[2 * n + 1] = f2h(clampf(xy1, -4.f, 4.f));
    valid_out[n] = f2h(m);
    xy32[2 * n + 0] = xy0;
    xy32[2 * n + 1] = xy1;
    bool keep0 = src_ok && vis_t > 0.5f && pvalid;      // the non-learned prior: the gate logit starts at 4 * (keep0 - 0.5)
    flags[n] = (pvalid ? 1u : 0u) | (keep0 ? 2u : 0u) | ((u32)tc3 << 2) | ((u32)min(slot, 15) << 4);
    cid_out[n] = cidv;
}

// ---- drawing ---------------------------------------------------------------------------------------------------
// The canvas is 0x00RRGGBB with the top byte used as a draw PRIORITY while a frame is drawn (atomicMax on the whole word, so a higher
// priority always wins and, within one priority, the brighter colour): contours 4 > creases 3 > material boundaries 2 > dim layers 1.
// k_fu7_finish clears the priority byte afterwards.
__device__ __forceinline__ u32 fu7_rgb(int ty) { return ty == 0 ? 0xF2F4F8u : (ty == 1 ? 0xFFB04Au : (ty == 2 ? 0x4FC3F7u : 0xB794F6u)); }
__device__ __forceinline__ u32 fu7_prio(int ty) { return ty == 0 ? 4u : (ty == 1 ? 3u : 2u); }

// anti-aliased disc of radius r pixels at pixel position (x, y)
__device__ void fu7_dot(u32* out, int T, float x, float y, float r, u32 rgb, u32 prio) {
    int x0 = max((int)floorf(x - r - 0.5f), 0), x1 = min((int)ceilf(x + r + 0.5f), T - 1);
    int y0 = max((int)floorf(y - r - 0.5f), 0), y1 = min((int)ceilf(y + r + 0.5f), T - 1);
    for (int yy = y0; yy <= y1; yy++) {
        for (int xx = x0; xx <= x1; xx++) {
            float dx = ((float)xx + 0.5f) - x, dy = ((float)yy + 0.5f) - y;
            float cov = clampf(r + 0.5f - sqrtf(dx * dx + dy * dy), 0.f, 1.f);
            if (cov <= 0.f) continue;
            u32 R = (u32)((float)((rgb >> 16) & 255u) * cov), G = (u32)((float)((rgb >> 8) & 255u) * cov), B = (u32)((float)(rgb & 255u) * cov);
            atomicMax(&out[yy * T + xx], (prio << 24) | (R << 16) | (G << 8) | B);
        }
    }
}

// a point of the layer, or - when the next point continues the same curve and is in the same layer - the segment up to it (frame
// coordinates in [-1, 1], y up)
__device__ void fu7_emit(u32* out, int T, bool on_a, bool on_b, bool link, float ax, float ay, float bx, float by, float r, u32 rgb, u32 prio) {
    if (!on_a) return;
    float px = (ax * 0.5f + 0.5f) * (float)T, py = (0.5f - ay * 0.5f) * (float)T;
    if (link && on_b) {
        float qx = (bx * 0.5f + 0.5f) * (float)T, qy = (0.5f - by * 0.5f) * (float)T;
        float dx = qx - px, dy = qy - py;
        float len = sqrtf(dx * dx + dy * dy);
        if (len < 0.08f * (float)T) {              // a longer jump is a gap between visible pieces, not a continuation
            int steps = min((int)ceilf(len / fmaxf(0.5f * r, 0.4f)), 256);
            for (int s = 0; s <= steps; s++) {
                float f = steps > 0 ? (float)s / (float)steps : 0.f;
                fu7_dot(out, T, px + dx * f, py + dy * f, r, rgb, prio);
            }
            return;
        }
    }
    fu7_dot(out, T, px, py, r, rgb, prio);
}

struct Fu7Pt { float bx, by, lx, ly; int ty, slot; bool valid, learn, drop, base; };

// state of point n: its projected place (b), its learned place (l = b + offset), and which layers it belongs to.
// cm != 0 = Fu8Curves: the point head only decides the STATIC curves (creases, material boundaries); contours (type 0) and interior curves
// (type 3) are predicted as B-spline curve slots (k_fu8_curve_draw), so those points are neither kept nor dropped here.
__device__ Fu7Pt fu7_pt(int n, const float* xy32, const u32* flags, const u16* dl, const u16* off, int cm) {
    Fu7Pt q;
    u32 f = flags[n];
    q.valid = (f & 1u) != 0u;
    bool keep0 = (f & 2u) != 0u;
    q.ty = (int)((f >> 2) & 3u);
    q.slot = (int)((f >> 4) & 15u);
    q.bx = xy32[2 * n]; q.by = xy32[2 * n + 1];
    q.lx = q.bx + h2f(off[2 * n]); q.ly = q.by + h2f(off[2 * n + 1]);
    float logit = (keep0 ? 2.f : -2.f) + h2f(dl[n]);   // 4 * (keep0 - 0.5) + learned residual, like predict() in the training script
    bool head = !(cm != 0 && (q.ty == 0 || q.ty == 3));
    q.learn = q.valid && head && logit > 0.f;
    q.drop = q.valid && head && !q.learn;
    q.base = q.valid && keep0;
    return q;
}

// ground truth for the snapped view: the asset's own visible curves of dataset view P_VIEW_T, projected through the target camera (which IS
// that view's camera when the viewer is snapped). Within FU7_TOL (frame units, 1 = half the frame; ~0.8% of the canvas) counts as a match.
#define FU7_TOL 0.016f
__device__ bool fu7_near_gt(float x, float y, const float* gt_xy, const u32* gt_flags, int Pp) {
    for (int j = 0; j < Pp; j++) {
        if (!(gt_flags[j] & 1u)) continue;
        float dx = gt_xy[2 * j] - x, dy = gt_xy[2 * j + 1] - y;
        if (dx * dx + dy * dy < FU7_TOL * FU7_TOL) return true;
    }
    return false;
}

// Fu8Curves: is (x, y) within FU7_TOL of any PRESENT curve of one family (presence logit > 0)? Distance to the polyline through the samples
// (not to the samples themselves: 48 samples over a long silhouette are further apart than the tolerance). `closed` = the last sample
// joins the first (silhouette loops).
__device__ bool fu8_near(const u16* pres, const u16* ys, int J, int Tn, int closed, float x, float y) {
    for (int j = 0; j < J; j++) {
        if (!(h2f(pres[j]) > 0.f)) continue;
        for (int t = 0; t < Tn; t++) {
            int t2 = t + 1;
            if (t2 >= Tn) {
                if (!closed) break;
                t2 = 0;
            }
            int a = j * Tn + t, b = j * Tn + t2;
            float ax = h2f(ys[3 * a]), ay = h2f(ys[3 * a + 1]);
            float ex = h2f(ys[3 * b]) - ax, ey = h2f(ys[3 * b + 1]) - ay;
            float l2 = ex * ex + ey * ey;
            float u = l2 > 1e-12f ? clampf(((x - ax) * ex + (y - ay) * ey) / l2, 0.f, 1.f) : 0.f;
            float dx = ax + u * ex - x, dy = ay + u * ey - y;
            if (dx * dx + dy * dy < FU7_TOL * FU7_TOL) return true;
        }
    }
    return false;
}

__global__ void k_fu7_gt_prep(const float* P, const float* pos, const u8* typ_, const u8* vis_, const u8* val_, const int* cid_,
                              float* gt_xy, u32* gt_flags, int* gt_cid, int Pp, float h_full) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= Pp) return;
    int vi = max((int)P[P_VIEW_T], 0);
    size_t o = (size_t)vi * Pp + j;
    const float* tp = P + P_TPOS;
    const float* tR = P + P_TROT;
    float hc = fmaxf(P[P_REL], 1e-4f) * h_full;
    float rl[3] = {pos[o * 3] - tp[0], pos[o * 3 + 1] - tp[1], pos[o * 3 + 2] - tp[2]};
    float c0 = 0.f, c1 = 0.f, c2 = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) { c0 += rl[i] * tR[i * 3 + 0]; c1 += rl[i] * tR[i * 3 + 1]; c2 += rl[i] * tR[i * 3 + 2]; }
    float d = fmaxf(-c2, 1e-3f);
    float x = c0 / (d * hc), y = c1 / (d * hc);
    bool ok = val_[o] != 0 && vis_[o] > 127 && fabsf(x) < 1.f && fabsf(y) < 1.f && c2 < -1e-3f;
    gt_xy[2 * j] = x;
    gt_xy[2 * j + 1] = y;
    gt_flags[j] = (ok ? 1u : 0u) | ((u32)min((int)typ_[o], 3) << 2);
    gt_cid[j] = cid_[o];
}

// P_SRC: 0 = model only | 1 = original only | 2 = compare: original (green, under) + model | 3 = error: model points without an original curve
// nearby are red (drawn in k_fu7_draw), original points the model missed are blue (here), agreeing model points dim green
__global__ void k_fu7_gt_draw(const float* P, const float* gt_xy, const u32* gt_flags, const int* gt_cid,
                              const float* xy32, const u32* flags, const u16* dl, const u16* off, u32* disp, int Pp, int N, int T, float lw,
                              int cm, const u16* ps, const u16* ys, int Js, const u16* pi, const u16* yi, int Ji, int Tn) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= Pp) return;
    int src = (int)P[P_SRC];
    if (src < 1) return;
    u32 f = gt_flags[j];
    if (!(f & 1u)) return;
    int ty = (int)((f >> 2) & 3u);
    float x = gt_xy[2 * j], y = gt_xy[2 * j + 1], nx = x, ny = y;
    bool link = false;
    if (j + 1 < Pp) {
        u32 g = gt_flags[j + 1];
        if ((g & 1u) && gt_cid[j + 1] == gt_cid[j]) { link = true; nx = gt_xy[2 * j + 2]; ny = gt_xy[2 * j + 3]; }
    }
    float r = ty == 0 ? lw : 0.75f * lw;
    if (src == 1) { fu7_emit(disp, T, true, true, link, x, y, nx, ny, r, fu7_rgb(ty), fu7_prio(ty)); return; }
    if (src == 2) { fu7_emit(disp, T, true, true, link, x, y, nx, ny, 0.9f * lw, 0x3DDC84u, 1u); return; }
    bool miss = true;
    for (int n = 0; n < N && miss; n++) {
        Fu7Pt a = fu7_pt(n, xy32, flags, dl, off, cm);
        if (!a.learn) continue;
        float dx = a.lx - x, dy = a.ly - y;
        if (dx * dx + dy * dy < FU7_TOL * FU7_TOL) miss = false;
    }
    if (miss && cm != 0) {                // Fu8Curves: contours and interior curves are covered by the predicted curve slots
        if (fu8_near(ps, ys, Js, Tn, 1, x, y) || fu8_near(pi, yi, Ji, Tn, 0, x, y)) miss = false;
    }
    fu7_emit(disp, T, miss, miss, link, x, y, nx, ny, 1.1f * lw, 0x3B82F6u, 5u);
}

__global__ void k_fu7_draw(const float* P, const float* xy32, const u32* flags, const int* cidn, const u16* dl, const u16* off, u32* disp,
                           int N, int T, float lw, const float* gt_xy, const u32* gt_flags, int Pp, int cm) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    Fu7Pt a = fu7_pt(n, xy32, flags, dl, off, cm);
    if (!a.valid) return;
    Fu7Pt b = a;
    bool link = false;
    if (n + 1 < N) {
        b = fu7_pt(n + 1, xy32, flags, dl, off, cm);
        link = b.valid && b.slot == a.slot && cidn[n + 1] == cidn[n];
    }
    int src = (int)P[P_SRC];
    if (src == 1) return;                 // original only: k_fu7_gt_draw draws it
    if (src == 3) {                       // error view: model points with no original curve nearby are red, the others dim green
        bool fa = a.learn && !fu7_near_gt(a.lx, a.ly, gt_xy, gt_flags, Pp);
        bool fb = link && b.learn && !fu7_near_gt(b.lx, b.ly, gt_xy, gt_flags, Pp);
        fu7_emit(disp, T, a.learn && !fa, link && b.learn && !fb, link, a.lx, a.ly, b.lx, b.ly, 0.7f * lw, 0x2E7D5Bu, 1u);
        fu7_emit(disp, T, fa, fb, link, a.lx, a.ly, b.lx, b.ly, 1.1f * lw, 0xFF3B30u, 5u);
        return;
    }
    int mode = (int)P[P_CHAN];
    float r = a.ty == 0 ? lw : 0.75f * lw;
    u32 rgb = fu7_rgb(a.ty), pr = fu7_prio(a.ty);
    if (mode == 4) fu7_emit(disp, T, true, true, link, a.bx, a.by, b.bx, b.by, 0.7f * lw, 0x4A4F57u, 1u);
    if (mode == 1) fu7_emit(disp, T, a.drop, b.drop, link, a.lx, a.ly, b.lx, b.ly, 0.7f * lw, 0x4A4F57u, 1u);
    if (mode == 3) fu7_emit(disp, T, a.base, b.base, link, a.bx, a.by, b.bx, b.by, 0.9f * lw, 0xB0407Cu, 1u);
    if (mode == 2) fu7_emit(disp, T, a.base, b.base, link, a.bx, a.by, b.bx, b.by, r, rgb, pr);
    else fu7_emit(disp, T, a.learn, b.learn, link, a.lx, a.ly, b.lx, b.ly, r, rgb, pr);
}

__global__ void k_fu7_finish(u32* disp, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) disp[i] &= 0x00FFFFFFu;
}

// ------------------------------------------------------------------------------------------------------------
// FU8CURVES (train_fu8curves.py): Fu7Functest's input + point head (kept for the static creases / material boundaries) plus a set decoder
// that emits CURVE SLOTS: n_sil closed silhouette loops (type 0) and n_int open interior curves (type 3). A slot is one presence logit and
// `Tn` samples (x, y, depth) of its cubic B-spline in target-frame units (the unit of the point positions: 1 = half the frame, y up); the
// network evaluates the spline basis, so the samples arrive ready to draw. A slot is drawn when its presence logit is > 0.
// One thread per (slot, sample): the segment to the next sample (the first one again for a closed loop). Same display modes as k_fu7_draw
// (P_SRC: 1 original only draws nothing here, 3 error view colours the segments, P_CHAN 2 = baseline only draws no curves).
// ------------------------------------------------------------------------------------------------------------
// segment a -> b in frame coordinates as anti-aliased dots; curve samples can be far apart on a long silhouette, so the jump rule of
// fu7_emit (a gap between visible pieces) does not apply here: a slot is one continuous curve
__device__ void fu8_seg(u32* out, int T, float ax, float ay, float bx, float by, bool link, float r, u32 rgb, u32 prio) {
    float px = (ax * 0.5f + 0.5f) * (float)T, py = (0.5f - ay * 0.5f) * (float)T;
    if (!link) { fu7_dot(out, T, px, py, r, rgb, prio); return; }
    float qx = (bx * 0.5f + 0.5f) * (float)T, qy = (0.5f - by * 0.5f) * (float)T;
    float dx = qx - px, dy = qy - py;
    float len = sqrtf(dx * dx + dy * dy);
    if (!(len < 8.f * (float)T)) return;      // NaN / absurd sample: nothing sensible to draw
    int steps = min((int)ceilf(len / fmaxf(0.5f * r, 0.4f)), 512);
    for (int s = 0; s <= steps; s++) {
        float f = steps > 0 ? (float)s / (float)steps : 0.f;
        fu7_dot(out, T, px + dx * f, py + dy * f, r, rgb, prio);
    }
}

__global__ void k_fu8_curve_draw(const float* P, const u16* pres, const u16* ys, int J, int Tn, int ty, int closed, u32* disp, int T, float lw,
                                 const float* gt_xy, const u32* gt_flags, int Pp) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= J * Tn) return;
    int j = n / Tn, t = n % Tn;
    if (!(h2f(pres[j]) > 0.f)) return;                // slot not present
    int src = (int)P[P_SRC];
    if (src == 1) return;                             // original only
    if ((int)P[P_CHAN] == 2) return;                  // baseline 3 only (no learning)
    int t2 = t + 1;
    bool link = true;
    if (t2 >= Tn) {
        if (closed) t2 = 0; else link = false;
    }
    int m = j * Tn + t2;
    float ax = h2f(ys[3 * n]), ay = h2f(ys[3 * n + 1]);
    float bx = link ? h2f(ys[3 * m]) : ax, by = link ? h2f(ys[3 * m + 1]) : ay;
    if (src == 3) {                                   // error view: a segment with no original curve nearby is red, the others dim green
        bool bad = !fu7_near_gt(ax, ay, gt_xy, gt_flags, Pp) || (link && !fu7_near_gt(bx, by, gt_xy, gt_flags, Pp));
        if (bad) fu8_seg(disp, T, ax, ay, bx, by, link, 1.1f * lw, 0xFF3B30u, 5u);
        else fu8_seg(disp, T, ax, ay, bx, by, link, 0.7f * lw, 0x2E7D5Bu, 1u);
        return;
    }
    fu8_seg(disp, T, ax, ay, bx, by, link, ty == 0 ? lw : 0.75f * lw, fu7_rgb(ty), fu7_prio(ty));
}

// ------------------------------------------------------------------------------------------------------------
// FU9 SILMASK (train_silmask.py; see pipeline/fu9.rs). Port of build_x: z holds the K hole-closed source layers.
// ------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ bool fu9_hit(u32 v) { return v != INF_BITS && __uint_as_float(v) > 0.f && __uint_as_float(v) < 1e6f; }

// channels 0..5 of x [7][HW] and the eroded mask (min over the in-bounds neighbourhood, like -max_pool2d(-mask))
__global__ void k_fu9_input(const u32* z, u16* x, float* ero, int K, int W, int erode) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = W * W;
    if (p >= HW) return;
    float best = 3.4e38f, count = 0.f;
    for (int k = 0; k < K; k++) {
        u32 v = z[(size_t)k * HW + p];
        bool h = fu9_hit(v);
        x[(size_t)(2 + k) * HW + p] = f2h(h ? 1.f : 0.f);
        if (h) { best = fminf(best, __uint_as_float(v)); count += 1.f; }
    }
    bool valid = count > 0.f;
    x[p] = f2h(valid ? 1.f : 0.f);
    x[(size_t)HW + p] = f2h(valid ? best - 2.5f : 0.f);
    x[(size_t)5 * HW + p] = f2h(count / (float)K);
    int px = p % W, py = p / W;
    float e = 1.f;
    for (int y = max(py - erode, 0); y <= min(py + erode, W - 1) && e > 0.f; y++) {
        for (int xx = max(px - erode, 0); xx <= min(px + erode, W - 1); xx++) {
            bool any = false;
            for (int k = 0; k < K; k++) any = any || fu9_hit(z[(size_t)k * HW + y * W + xx]);
            if (!any) { e = 0.f; break; }
        }
    }
    ero[p] = e;
}

// channel 6: Gaussian blur with replicate padding (the 2D form of ref_silhouette_msq.gaussian_blur)
__global__ void k_fu9_blur(const float* ero, u16* x, int W, float sigma) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = W * W;
    if (p >= HW) return;
    float v = ero[p];
    if (sigma > 0.f) {
        int r = max(1, (int)ceilf(3.f * sigma));
        int px = p % W, py = p / W;
        float sum = 0.f, wsum = 0.f;
        for (int dy = -r; dy <= r; dy++) {
            int yy = min(max(py + dy, 0), W - 1);
            for (int dx = -r; dx <= r; dx++) {
                int xx = min(max(px + dx, 0), W - 1);
                float w = expf(-0.5f * (float)(dx * dx + dy * dy) / (sigma * sigma));
                sum += w * ero[yy * W + xx];
                wsum += w;
            }
        }
        v = sum / wsum;
    }
    x[(size_t)6 * HW + p] = f2h(v);
}

// The field whose zero level is an outline, at pixel-centre position (sx, sy). kind: 0 = logits, 1 = baseline (channel - level),
// 2 = original mask of a dataset view (depth > 0)
__device__ float fu9_field(const u16* src, int kind, float level, int W, float sx, float sy) {
    sx = clampf(sx, 0.f, (float)(W - 1));
    sy = clampf(sy, 0.f, (float)(W - 1));
    int x0 = min((int)floorf(sx), W - 2), y0 = min((int)floorf(sy), W - 2);
    float ax = sx - (float)x0, ay = sy - (float)y0;
    float v[4];
    for (int i = 0; i < 4; i++) {
        float h = h2f(src[(y0 + (i >> 1)) * W + x0 + (i & 1)]);
        v[i] = kind == 2 ? (h > 0.f ? 0.5f : -0.5f) : h - level;
    }
    float top = v[0] + (v[1] - v[0]) * ax, bot = v[2] + (v[3] - v[2]) * ax;
    return top + (bot - top) * ay;
}

// anti-aliased coverage of the zero contour with half width r (display pixels); step = source pixels per display pixel
__device__ float fu9_line(const u16* src, int kind, float level, int W, float sx, float sy, float step, float r) {
    float v = fu9_field(src, kind, level, W, sx, sy);
    float gx = fu9_field(src, kind, level, W, sx + 0.5f, sy) - fu9_field(src, kind, level, W, sx - 0.5f, sy);
    float gy = fu9_field(src, kind, level, W, sx, sy + 0.5f) - fu9_field(src, kind, level, W, sx, sy - 0.5f);
    float g = sqrtf(gx * gx + gy * gy) * step;
    if (!(g > 1e-6f)) return 0.f;
    return clampf(r + 0.5f - fabsf(v) / g, 0.f, 1.f);
}

// does the outline pass within `rad` source pixels of (sx, sy)?
__device__ bool fu9_near(const u16* src, int kind, int W, float sx, float sy, float rad) {
    bool in = false, out = false;
    for (int i = 0; i < 9; i++) {
        float v = fu9_field(src, kind, 0.f, W, sx + (float)(i % 3 - 1) * rad, sy + (float)(i / 3 - 1) * rad);
        in = in || v >= 0.f;
        out = out || v < 0.f;
    }
    return in && out;
}

__device__ __forceinline__ u32 fu9_blend(u32 a, u32 b, float t) {
    u32 o = 0;
    for (int s = 0; s <= 16; s += 8) {
        float ca = (float)((a >> s) & 255u), cb = (float)((b >> s) & 255u);
        o |= (u32)(ca + (cb - ca) * t + 0.5f) << s;
    }
    return o;
}

// one thread per display pixel. P_SRC: 0 model | 1 original | 2 compare (original green under model) | 3 error (model red where no
// original outline is near, else dim green; missed original blue). P_CHAN: 2 = step 1 baseline only, 3 = baseline (magenta) under model.
// The canvas shows the central P_REL part of the full frame.
__global__ void k_fu9_draw(const float* P, const u16* x, const u16* logits, const u16* depth16, u32* disp, int W, int T, float level,
                           float lw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * T) return;
    int src = (int)P[P_SRC], mode = (int)P[P_CHAN];
    float rel = P[P_REL];
    float sx = (((float)(i % T) + 0.5f) / (float)T * 2.f - 1.f) * rel;
    float sy = (((float)(i / T) + 0.5f) / (float)T * 2.f - 1.f) * rel;
    sx = (sx + 1.f) * 0.5f * (float)W - 0.5f;
    sy = (sy + 1.f) * 0.5f * (float)W - 0.5f;
    float step = rel * (float)W / (float)T;
    const u16* gt = depth16 + (size_t)max((int)P[P_VIEW_T], 0) * W * W;
    const u16* base = x + (size_t)6 * W * W;
    const u16* model = mode == 2 ? base : logits;
    int kind = mode == 2 ? 1 : 0;
    float lv = mode == 2 ? level : 0.f;
    u32 c = 0x101418u;
    if (src == 1) {
        c = fu9_blend(c, 0xF2F4F8u, fu9_line(gt, 2, 0.f, W, sx, sy, step, lw));
    } else if (src == 3) {
        float tol = 0.008f * (float)T * step;       // ~0.8% of the canvas, in source pixels
        float m = fu9_line(logits, 0, 0.f, W, sx, sy, step, lw);
        float g = fu9_line(gt, 2, 0.f, W, sx, sy, step, lw);
        if (g > 0.f && !fu9_near(logits, 0, W, sx, sy, tol)) c = fu9_blend(c, 0x3B82F6u, g);
        if (m > 0.f) c = fu9_blend(c, fu9_near(gt, 2, W, sx, sy, tol) ? 0x2E7D5Bu : 0xFF3B30u, m);
    } else {
        if (src == 2) c = fu9_blend(c, 0x3DDC84u, fu9_line(gt, 2, 0.f, W, sx, sy, step, lw));
        if (mode == 3) c = fu9_blend(c, 0xB0407Cu, fu9_line(base, 1, level, W, sx, sy, step, lw));
        c = fu9_blend(c, 0xF2F4F8u, fu9_line(model, kind, lv, W, sx, sy, step, src == 2 ? 0.7f * lw : lw));
    }
    disp[i] = c;
}

// ============================================================================================================
// Co1 + Fu9 sharpening (deterministic, no weights). Pipeline::enable_sharpen, pipeline/sharpen.rs.
//
// Fu9's logits are a smooth field whose zero level is the silhouette. Near that contour logit / |grad logit| is the signed distance
// to it (> 0 inside) in logit-grid pixels, so a one pixel wide anti-aliased edge needs no contour extraction at all:
//     alpha = clamp(0.5 + d, 0, 1),   d = logit / |grad logit| in OUTPUT pixels.
// Co1's outputs are re-gridded to N x N (N = the output resolution, may exceed the network resolution). Within `band` network pixels of the
// contour alpha comes from the curve; a pixel the curve newly covers (or that sits within `margin` px of the contour) takes its
// colour / normal / depth from the point `margin - d` pixels further inside along the logit gradient, so no background halo bleeds in.
// Far outside the band the network alpha is kept (times 1 - cut); far inside it is kept as it is: Fu9 can only trim or add edge
// pixels, it never removes interior detail.
// ============================================================================================================

// Fu9 runs on the full source frame (ht = h_full, rel = 1) whatever crop Co1 renders: copy the frame parameters and override those two.
__global__ void k_sharp_params(const float* P, float* P2, float h_full) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 40) return;
    float v = P[i];
    if (i == P_HT) v = h_full;
    if (i == P_REL) v = 1.f;
    P2[i] = v;
}

__device__ __forceinline__ float sh_sig(float x) { return 1.f / (1.f + expf(-x)); }

// bilinear fetch of a W x W fp16 plane at pixel-centre position (x, y), clamped to the grid
__device__ __forceinline__ float sh_bil(const u16* pl, int W, float x, float y) {
    x = clampf(x, 0.f, (float)(W - 1));
    y = clampf(y, 0.f, (float)(W - 1));
    int x0 = min((int)floorf(x), W - 2), y0 = min((int)floorf(y), W - 2);
    if (W < 2) return h2f(pl[0]);
    float ax = x - (float)x0, ay = y - (float)y0;
    float a = h2f(pl[y0 * W + x0]), b = h2f(pl[y0 * W + x0 + 1]), c = h2f(pl[(y0 + 1) * W + x0]), d = h2f(pl[(y0 + 1) * W + x0 + 1]);
    float top = a + (b - a) * ax, bot = c + (d - c) * ax;
    return top + (bot - top) * ay;
}

// same, for a logit plane: the probabilities are interpolated (as k_compose does), not the logits
__device__ __forceinline__ float sh_bil_alpha(const u16* pl, int W, float x, float y) {
    x = clampf(x, 0.f, (float)(W - 1));
    y = clampf(y, 0.f, (float)(W - 1));
    int x0 = min((int)floorf(x), W - 2), y0 = min((int)floorf(y), W - 2);
    if (W < 2) return sh_sig(h2f(pl[0]));
    float ax = x - (float)x0, ay = y - (float)y0;
    float a = sh_sig(h2f(pl[y0 * W + x0])), b = sh_sig(h2f(pl[y0 * W + x0 + 1]));
    float c = sh_sig(h2f(pl[(y0 + 1) * W + x0])), d = sh_sig(h2f(pl[(y0 + 1) * W + x0 + 1]));
    float top = a + (b - a) * ax, bot = c + (d - c) * ax;
    return top + (bot - top) * ay;
}

// one thread per OUTPUT pixel (N x N). o_* = Co1's outputs at Wt x Wt; logits = Fu9's at Wf x Wf (full frame); P = Co1's frame parameters
// (P_REL = the central fraction of the full frame the crop spans). Outputs are planar fp16 at N x N; s_alpha is a logit like o_alpha.
__global__ void k_sharpen(const u16* o_rgb, const u16* o_nrm, const u16* o_alpha, const u16* o_depth, const u16* logits, const float* P,
                          u16* s_rgb, u16* s_nrm, u16* s_alpha, u16* s_depth, int Wt, int Wf, int N, const float* cfg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * N) return;
    int ox = i % N, oy = i / N;
    float rel = P[P_REL];
    // cfg lives on the device so the viewer can change it without re-capturing the CUDA graph:
    // [0] band, [1] margin (both in NETWORK pixels: the halo is a few network pixels wide), [2] cut, [3] pull (> 0.5 = on)
    float sc = (float)N / (float)Wt;
    float band = cfg[0] * sc, margin = cfg[1] * sc, cut = cfg[2];
    int pull = cfg[3] > 0.5f;
    // output pixel -> network grid (own position) and -> Fu9 grid (the crop window inside the full frame)
    float nx = ((float)ox + 0.5f) * (float)Wt / (float)N - 0.5f, ny = ((float)oy + 0.5f) * (float)Wt / (float)N - 0.5f;
    float gx_ = (((float)ox + 0.5f) / (float)N * 2.f - 1.f) * rel, gy_ = (((float)oy + 0.5f) / (float)N * 2.f - 1.f) * rel;
    float fx = (gx_ + 1.f) * 0.5f * (float)Wf - 0.5f, fy = (gy_ + 1.f) * 0.5f * (float)Wf - 0.5f;
    float step = rel * (float)Wf / (float)N;   // Fu9 pixels per output pixel

    float v = fu9_field(logits, 0, 0.f, Wf, fx, fy);
    float gx = fu9_field(logits, 0, 0.f, Wf, fx + 0.5f, fy) - fu9_field(logits, 0, 0.f, Wf, fx - 0.5f, fy);
    float gy = fu9_field(logits, 0, 0.f, Wf, fx, fy + 0.5f) - fu9_field(logits, 0, 0.f, Wf, fx, fy - 0.5f);
    float gl = sqrtf(gx * gx + gy * gy);       // |grad| per Fu9 pixel
    bool have = gl * step > 1e-6f;
    float d = have ? v / (gl * step) : 0.f;    // signed distance to the contour in output pixels, > 0 inside

    float a = sh_bil_alpha(o_alpha, Wt, nx, ny);
    float sx = nx, sy = ny;
    if (have) {
        if (fabsf(d) <= band) a = clampf(0.5f + d, 0.f, 1.f);
        else if (d < -band) a = a * (1.f - cut);
        if (pull && d < margin && d >= -band) {
            // move inward along the logit gradient by margin - d output pixels (in network pixels: * Wt / N)
            float t = (margin - d) * (float)Wt / (float)N;
            sx = nx + gx / gl * t;
            sy = ny + gy / gl * t;
        }
    }
    int HWt = Wt * Wt, HWn = N * N;
    for (int c = 0; c < 3; c++) {
        s_rgb[c * HWn + i] = f2h(sh_bil(o_rgb + c * HWt, Wt, sx, sy));
        s_nrm[c * HWn + i] = f2h(sh_bil(o_nrm + c * HWt, Wt, sx, sy));
    }
    s_depth[i] = f2h(sh_bil(o_depth, Wt, sx, sy));
    float pa = clampf(a, 1e-4f, 1.f - 1e-4f);
    s_alpha[i] = f2h(logf(pa / (1.f - pa)));
}

}  // extern "C"
