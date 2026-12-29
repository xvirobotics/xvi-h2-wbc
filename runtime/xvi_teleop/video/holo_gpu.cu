// Lens rectification + live colour correction of the holographic picture in one GPU pass.
// Built by scripts/build_holo_gpu.sh into build/libholo_gpu.so, used through video/gpu.py (ctypes).
// The look is defined in video/grade.py; this file only applies the curves it is given.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

#define HG_ABI 1
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  snprintf(g_err, sizeof(g_err), "%s: %s", #x, cudaGetErrorString(e_)); return 1; } } while (0)

static char g_err[512] = "";
constexpr int kRadius = 15;          // sigma 5 at 1/8 size
constexpr float kSigma = 5.0f;

struct Plane { uint8_t* p = nullptr; size_t pitch = 0; cudaTextureObject_t tex = 0; int w = 0, h = 0; };
struct Eye { Plane src[3], rect[3]; float2 *map_y = nullptr, *map_c = nullptr;
             float *luma = nullptr, *low = nullptr, *tmp = nullptr; cudaTextureObject_t low_tex = 0; size_t low_pitch = 0; };
struct Ctx { int iw, ih, ow, oh, eyes; Eye eye[2]; uint8_t* out = nullptr; uint8_t* out_host = nullptr;
             uint8_t* in_host = nullptr; float* curves = nullptr; uint8_t* sample = nullptr; int sample_n = 0; cudaStream_t s = nullptr; };

static __device__ float clampf(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }
static __device__ uint8_t to_u8(float v) { return (uint8_t)clampf(v + 0.5f, 0.f, 255.f); }
static __device__ float curve(const float* c, float v) {   // 256 points, linear in between
  v = clampf(v, 0.f, 255.f); int i = min((int)v, 254); float f = v - i; return c[i] + f * (c[i + 1] - c[i]);
}
static __device__ float3 graded_bgr(const float* c, float y, float u, float v) {
  float l = 1.16438f * (y - 16.f); u -= 128.f; v -= 128.f;
  return make_float3(curve(c, l + 2.01723f * u), curve(c + 256, l - 0.39176f * u - 0.81297f * v), curve(c + 512, l + 1.59603f * v));
}

__global__ void k_remap(cudaTextureObject_t src, const float2* map, int sw, int sh, int border, uint8_t* dst, size_t pitch, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float2 m = map[y * w + x];
  bool in = m.x >= 0.f && m.y >= 0.f && m.x <= sw - 1.f && m.y <= sh - 1.f;
  dst[y * pitch + x] = in ? to_u8(255.f * tex2D<float>(src, m.x + .5f, m.y + .5f)) : (uint8_t)border;
}
__global__ void k_sample(const uint8_t* y, size_t py, const uint8_t* u, size_t pu, const uint8_t* v, size_t pv, uint8_t* out, int w, int h) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, n = w * h; if (i >= n) return;
  int c = i % w, r = i / w;
  out[i] = y[(8 + 32 * r) * py + 8 + 16 * c]; out[n + i] = u[(4 + 16 * r) * pu + 4 + 8 * c]; out[2 * n + i] = v[(4 + 16 * r) * pv + 4 + 8 * c];
}
__global__ void k_luma(const uint8_t* ys, size_t py, cudaTextureObject_t ut, cudaTextureObject_t vt, const float* c, float* out, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float cx = (x + .5f) * .5f, cy = (y + .5f) * .5f;
  float3 g = graded_bgr(c, ys[y * py + x], 255.f * tex2D<float>(ut, cx, cy), 255.f * tex2D<float>(vt, cx, cy));
  out[y * w + x] = 16.f + .09791f * g.x + .50413f * g.y + .25679f * g.z;
}
__global__ void k_box8(const float* in, int w, float* out, int lw, int lh) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= lw || y >= lh) return;
  float s = 0; for (int j = 0; j < 8; ++j) for (int i = 0; i < 8; ++i) s += in[(y * 8 + j) * w + x * 8 + i];
  out[y * lw + x] = s / 64.f;
}
__global__ void k_blur(const float* in, size_t in_stride, float* out, size_t out_stride, int w, int h, int dx, int dy) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  float s = 0, n = 0;
  for (int k = -kRadius; k <= kRadius; ++k) {
    float g = expf(-.5f * k * k / (kSigma * kSigma));
    int xx = min(max(x + k * dx, 0), w - 1), yy = min(max(y + k * dy, 0), h - 1);
    s += g * in[yy * in_stride + xx]; n += g;
  }
  out[y * out_stride + x] = s / n;
}
__global__ void k_luma_out(const float* in, cudaTextureObject_t low, float s, uint8_t* out, int w, int h, int stride, int dup) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  int l = max(x - 1, 0), r = min(x + 1, w - 1); const float *a = in + max(y - 1, 0) * w, *b = in + y * w, *c = in + min(y + 1, h - 1) * w;
  float v = b[x], blur = (a[l] + a[r] + c[l] + c[r] + 2.f * (a[x] + c[x] + b[l] + b[r]) + 4.f * v) / 16.f;
  float far_ = tex2D<float>(low, (x + .5f) / 8.f, (y + .5f) / 8.f);
  uint8_t o = to_u8(clampf(v + .18f * s * (v - far_) + .3f * s * (v - blur), 16.f, 235.f));
  out[y * stride + x] = o; if (dup) out[y * stride + x + w] = o;
}
__global__ void k_chroma_out(const uint8_t* ys, size_t py, const uint8_t* us, size_t pu, const uint8_t* vs, size_t pv, const float* c, float s, float sat,
                             uint8_t* uo, uint8_t* vo, int w, int h, int stride, int dup) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  const uint8_t *a = ys + 2 * y * py + 2 * x, *b = a + py;
  float3 g = graded_bgr(c, .25f * (a[0] + a[1] + b[0] + b[1]), us[y * pu + x], vs[y * pv + x]);
  float u = .43922f * g.x - .29099f * g.y - .14822f * g.z, v = -.07143f * g.x - .36779f * g.y + .43922f * g.z;
  float k = sat / (1.f + fmaxf(sqrtf(u * u + v * v) - 12.f, 0.f) / 230.f); k = 1.f + s * (k - 1.f);
  uint8_t U = to_u8(clampf(u * k + 128.f, 16.f, 240.f)), V = to_u8(clampf(v * k + 128.f, 16.f, 240.f));
  uo[y * stride + x] = U; vo[y * stride + x] = V; if (dup) { uo[y * stride + x + w] = U; vo[y * stride + x + w] = V; }
}
__global__ void k_copy(const uint8_t* in, size_t pitch, uint8_t* out, int w, int h, int stride, int dup) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;
  uint8_t o = in[y * pitch + x]; out[y * stride + x] = o; if (dup) out[y * stride + x + w] = o;
}

static int make_tex(void* p, size_t pitch, int w, int h, bool is_float, cudaTextureObject_t* t) {
  cudaResourceDesc r{}; r.resType = cudaResourceTypePitch2D; r.res.pitch2D.devPtr = p; r.res.pitch2D.pitchInBytes = pitch;
  r.res.pitch2D.width = w; r.res.pitch2D.height = h; r.res.pitch2D.desc = is_float ? cudaCreateChannelDesc<float>() : cudaCreateChannelDesc<uint8_t>();
  cudaTextureDesc d{}; d.addressMode[0] = d.addressMode[1] = cudaAddressModeClamp; d.filterMode = cudaFilterModeLinear;
  d.readMode = is_float ? cudaReadModeElementType : cudaReadModeNormalizedFloat; d.normalizedCoords = 0;
  CK(cudaCreateTextureObject(t, &r, &d, nullptr)); return 0;
}
static int make_plane(Plane& q, int w, int h) {
  q.w = w; q.h = h; void* p; CK(cudaMallocPitch(&p, &q.pitch, w, h)); q.p = (uint8_t*)p; return make_tex(p, q.pitch, w, h, false, &q.tex);
}
static dim3 blocks(int w, int h) { return dim3((w + 31) / 32, (h + 7) / 8); }
static const dim3 kB(32, 8);

static int build(Ctx* c, const float* maps_y, const float* maps_c) {
  cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);  // sleep instead of spinning; harmless if already set
  CK(cudaSetDevice(0)); CK(cudaStreamCreate(&c->s));
  const size_t ny = (size_t)c->ow * c->oh, nc = ny / 4, in_bytes = (size_t)c->iw * c->ih * 3 / 2;
  for (int e = 0; e < c->eyes; ++e) {
    Eye& q = c->eye[e];
    for (int k = 0; k < 3; ++k) {
      int d = k ? 2 : 1; if (make_plane(q.src[k], c->iw / d, c->ih / d) || make_plane(q.rect[k], c->ow / d, c->oh / d)) return 1;
    }
    CK(cudaMalloc(&q.map_y, ny * 8)); CK(cudaMalloc(&q.map_c, nc * 8)); CK(cudaMalloc(&q.luma, ny * 4)); CK(cudaMalloc(&q.tmp, ny / 64 * 4 * 2));
    void* p; CK(cudaMallocPitch(&p, &q.low_pitch, c->ow / 8 * 4, c->oh / 8)); q.low = (float*)p;
    if (make_tex(p, q.low_pitch, c->ow / 8, c->oh / 8, true, &q.low_tex)) return 1;
    CK(cudaMemcpy(q.map_y, maps_y + e * ny * 2, ny * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(q.map_c, maps_c + e * nc * 2, nc * 8, cudaMemcpyHostToDevice));
  }
  c->sample_n = (c->oh / 32) * (c->ow / 16) * 3;
  CK(cudaMalloc(&c->out, ny * 3)); CK(cudaHostAlloc((void**)&c->out_host, ny * 3 + c->eyes * c->sample_n, cudaHostAllocDefault));
  CK(cudaHostAlloc((void**)&c->in_host, in_bytes * c->eyes, cudaHostAllocDefault));
  CK(cudaMalloc(&c->sample, c->eyes * c->sample_n)); CK(cudaMalloc(&c->curves, 768 * 4)); return 0;
}

static int run(Ctx* c, const uint8_t* const* src, const float* curves, float strength, float sat, uint8_t* dst, uint8_t* sample) {
  CK(cudaSetDevice(0));
  const int ow = c->ow, oh = c->oh, hw = ow / 2, hh = oh / 2, lw = ow / 8, lh = oh / 8, dup = c->eyes == 1;
  const size_t in_bytes = (size_t)c->iw * c->ih * 3 / 2, ny = (size_t)ow * oh;
  if (curves) CK(cudaMemcpyAsync(c->curves, curves, 768 * 4, cudaMemcpyHostToDevice, c->s));
  for (int e = 0; e < c->eyes; ++e) {
    Eye& q = c->eye[e]; uint8_t* h = c->in_host + e * in_bytes; memcpy(h, src[e], in_bytes);
    for (int k = 0; k < 3; ++k) {
      Plane &a = q.src[k], &b = q.rect[k];
      CK(cudaMemcpy2DAsync(a.p, a.pitch, h, a.w, a.w, a.h, cudaMemcpyHostToDevice, c->s)); h += (size_t)a.w * a.h;
      k_remap<<<blocks(b.w, b.h), kB, 0, c->s>>>(a.tex, k ? q.map_c : q.map_y, a.w, a.h, k ? 128 : 16, b.p, b.pitch, b.w, b.h);
    }
    k_sample<<<dim3((c->sample_n / 3 + 255) / 256), dim3(256), 0, c->s>>>(q.rect[0].p, q.rect[0].pitch, q.rect[1].p, q.rect[1].pitch, q.rect[2].p, q.rect[2].pitch,
                                                                      c->sample + e * c->sample_n, ow / 16, oh / 32);
    uint8_t *yo = c->out + e * ow, *uo = c->out + 2 * ny + e * hw, *vo = c->out + 2 * ny + ny / 2 + e * hw;
    if (!curves) {
      k_copy<<<blocks(ow, oh), kB, 0, c->s>>>(q.rect[0].p, q.rect[0].pitch, yo, ow, oh, 2 * ow, dup);
      k_copy<<<blocks(hw, hh), kB, 0, c->s>>>(q.rect[1].p, q.rect[1].pitch, uo, hw, hh, ow, dup);
      k_copy<<<blocks(hw, hh), kB, 0, c->s>>>(q.rect[2].p, q.rect[2].pitch, vo, hw, hh, ow, dup);
      continue;
    }
    k_luma<<<blocks(ow, oh), kB, 0, c->s>>>(q.rect[0].p, q.rect[0].pitch, q.rect[1].tex, q.rect[2].tex, c->curves, q.luma, ow, oh);
    k_box8<<<blocks(lw, lh), kB, 0, c->s>>>(q.luma, ow, q.tmp, lw, lh);
    k_blur<<<blocks(lw, lh), kB, 0, c->s>>>(q.tmp, lw, q.tmp + lw * lh, lw, lw, lh, 1, 0);
    k_blur<<<blocks(lw, lh), kB, 0, c->s>>>(q.tmp + lw * lh, lw, q.low, q.low_pitch / 4, lw, lh, 0, 1);
    k_luma_out<<<blocks(ow, oh), kB, 0, c->s>>>(q.luma, q.low_tex, strength, yo, ow, oh, 2 * ow, dup);
    k_chroma_out<<<blocks(hw, hh), kB, 0, c->s>>>(q.rect[0].p, q.rect[0].pitch, q.rect[1].p, q.rect[1].pitch, q.rect[2].p, q.rect[2].pitch, c->curves, strength, sat,
                                                  uo, vo, hw, hh, ow, dup);
  }
  CK(cudaMemcpyAsync(c->out_host, c->out, ny * 3, cudaMemcpyDeviceToHost, c->s));
  CK(cudaMemcpyAsync(c->out_host + ny * 3, c->sample, c->eyes * c->sample_n, cudaMemcpyDeviceToHost, c->s));
  CK(cudaStreamSynchronize(c->s)); CK(cudaGetLastError());
  memcpy(dst, c->out_host, ny * 3); memcpy(sample, c->out_host + ny * 3, c->eyes * c->sample_n); return 0;
}

extern "C" {
int hg_abi() { return HG_ABI; }
const char* hg_error() { return g_err; }
void hg_destroy(void* v) {
  Ctx* c = (Ctx*)v; if (!c) return; cudaSetDevice(0); if (c->s) cudaStreamSynchronize(c->s);
  for (Eye& q : c->eye) {
    for (Plane* g : {q.src, q.rect}) for (int k = 0; k < 3; ++k) { if (g[k].tex) cudaDestroyTextureObject(g[k].tex); cudaFree(g[k].p); }
    if (q.low_tex) cudaDestroyTextureObject(q.low_tex);
    cudaFree(q.map_y); cudaFree(q.map_c); cudaFree(q.luma); cudaFree(q.tmp); cudaFree(q.low);
  }
  cudaFree(c->out); cudaFree(c->sample); cudaFree(c->curves); cudaFreeHost(c->out_host); cudaFreeHost(c->in_host);
  if (c->s) cudaStreamDestroy(c->s); delete c;
}
// Sizes must be multiples of 16 wide / 32 high for the sparse sample and the 1/8 size plane.
void* hg_create(int iw, int ih, int ow, int oh, int eyes, const float* maps_y, const float* maps_c) {
  if (iw < 16 || ih < 16 || ow < 64 || oh < 64 || iw % 2 || ih % 2 || ow % 16 || oh % 8 || eyes < 1 || eyes > 2) { snprintf(g_err, sizeof(g_err), "unsupported size"); return nullptr; }
  Ctx* c = new Ctx(); c->iw = iw; c->ih = ih; c->ow = ow; c->oh = oh; c->eyes = eyes;
  if (build(c, maps_y, maps_c)) { hg_destroy(c); return nullptr; } return c;
}
int hg_sample_bytes(void* v) { return ((Ctx*)v)->eyes * ((Ctx*)v)->sample_n; }
int hg_process(void* v, const uint8_t* left, const uint8_t* right, const float* curves, float strength, float sat, uint8_t* dst, uint8_t* sample) {
  const uint8_t* src[2] = {left, right}; return run((Ctx*)v, src, curves, strength, sat, dst, sample);
}
}
