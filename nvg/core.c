/* 0.6 cekirdeginin hizli yolu. nvg/core.py ve nvg/track.py'deki numpy islemlerinin aynisi; esitlik
   tests/test_fast.py'de sinanir. nvg/fast.py derler ve cagirir. Kare 240x240. OpenMP ile derlenirse ROWS isaretli
   satir donguleri islemci cekirdeklerine bolunur (sonuc ayni); yoksa isaret yok sayilir. */
#include <math.h>
#include <string.h>
#ifdef _OPENMP
int omp_get_max_threads(void);
void omp_set_num_threads(int);
#define SPLIT(...) _Pragma(#__VA_ARGS__)
#else
#define SPLIT(...)
#endif
#define ROWS SPLIT(omp parallel for schedule(static))
#define EACH SPLIT(omp parallel for simd schedule(static))                     /* piksel dongusu: diziler cakismaz (yoksa vektorlesmez) */
#define BIG(n) SPLIT(omp parallel for schedule(static) if (n >= 120))          /* kucuk goruntuye degmez */
#define BANDS(n) SPLIT(omp parallel for schedule(static, n / 6) if (n >= 120)) /* bir bolge satiri tek parcacikta */

#define N 240
#define NN (N * N)
#define MAXS 60
#define WIDE 264                       /* resample'in en buyuk kenari (sinav sahneleri) */
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define CLIP(x, a, b) MIN(MAX(x, a), b)
#define API __attribute__((visibility("default")))
typedef const float *restrict in_t;
typedef float *restrict out_t;

static int iclip(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

/* satir dongulerini bolusen is parcacigi sayisi. Doner: gecerli sayi (OpenMP yoksa 1) */
API int nvg_threads(int n)
{
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

/* k x k kutu ortalamasi, kenar tekrarli (k = 3, 5, 7) */
static void box(const float *a, float *o, int h, int w, int k)
{
    static float t[N][N];
    int r = k / 2;
    float q = 1.0f / (k * k);
    BIG(h)
    for (int y = 0; y < h; y++) {
        const float *s = a + y * w;
        float *d = t[y], p[N + 8];
        for (int i = 0; i < r; i++) p[i] = s[0], p[w + r + i] = s[w - 1];
        memcpy(p + r, s, w * sizeof(float));
        for (int x = 0; x < w; x++) d[x] = p[x] + p[x + 1] + p[x + 2];
        for (int i = 3; i < k; i++)
            for (int x = 0; x < w; x++) d[x] += p[x + i];
    }
    BIG(h)
    for (int y = 0; y < h; y++) {
        float *d = o + y * w;
        const float *u = t[iclip(y - r, 0, h - 1)], *v = t[iclip(y - r + 1, 0, h - 1)], *z = t[iclip(y - r + 2, 0, h - 1)];
        for (int x = 0; x < w; x++) d[x] = u[x] + v[x] + z[x];
        for (int i = 3; i < k; i++) {
            const float *e = t[iclip(y - r + i, 0, h - 1)];
            for (int x = 0; x < w; x++) d[x] += e[x];
        }
        for (int x = 0; x < w; x++) d[x] *= q;
    }
}

static void half(const float *a, float *o, int n, float q)
{
    int m = n / 2;
    BIG(m)
    for (int y = 0; y < m; y++) {
        const float *u = a + 2 * y * n, *v = u + n;
        for (int x = 0; x < m; x++) o[y * m + x] = q * (u[2 * x] + u[2 * x + 1] + v[2 * x] + v[2 * x + 1]);
    }
}

/* kucuk goruntuyu s kat dogrusal buyutur: nvg.pipeline._lerp_up (4) ve nvg.memory.lerp_up8 (8) */
static void enlarge(const float *a, int m, int s, float *o)
{
    float f[N];
    int i0[N];
    int n = m * s;
    for (int x = 0; x < n; x++) {
        float t = CLIP((x + 0.5f) / s - 0.5f, 0.0f, (float)(m - 1));
        i0[x] = MIN((int)t, m - 2);
        f[x] = t - i0[x];
    }
    ROWS
    for (int y = 0; y < n; y++) {
        const float *u = a + i0[y] * m, *v = u + m;
        float row[N];
        for (int x = 0; x < m; x++) row[x] = u[x] + f[y] * (v[x] - u[x]);
        for (int x = 0; x < n; x++) o[y * n + x] = row[i0[x]] + f[x] * (row[i0[x] + 1] - row[i0[x]]);
    }
}

static void shrink(const float *a, float *o, int s)
{
    int m = N / s;
    float q = 1.0f / (s * s);
    ROWS
    for (int y = 0; y < m; y++)
        for (int x = 0; x < m; x++) {
            float t = 0;
            for (int j = 0; j < s; j++)
                for (int i = 0; i < s; i++) t += a[(y * s + j) * N + x * s + i];
            o[y * m + x] = t * q;
        }
}

/* nvg.pipeline.big_blur(img, 31) */
static void big_blur31(const float *a, float *o)
{
    static float s[60 * 60], b[60 * 60];
    shrink(a, s, 4);
    box(s, b, 60, 60, 7);
    enlarge(b, 60, 4, o);
}

/* ---- temel donusumler */
API void nvg_vst(in_t s, out_t v, float k, float r)
{
    float a = 2.0f / k, c = r * r;
    for (int i = 0; i < NN; i++) v[i] = a * sqrtf(MAX(k * s[i] + c, 0.0f));
}

API void nvg_unvst(in_t v, out_t s, float k, float r)
{
    float h = 0.5f * k, c = r * r, q = 1.0f / k;
    for (int i = 0; i < NN; i++) {
        float t = h * MAX(v[i], 0.0f);
        s[i] = (t * t - c) * q;
    }
}

API void nvg_convert(out_t mem, out_t var, float k0, float r0, float k, float r)
{
    float h = 0.5f * k0, c0 = r0 * r0, c = r * r, q = 1.0f / k0, a = 2.0f / k;
    for (int i = 0; i < NN; i++) {
        float t = h * MAX(mem[i], 0.0f), lin = (t * t - c0) * q, pos = MAX(lin, 0.0f);
        var[i] *= (k0 * pos + c0) / (k * pos + c);
        mem[i] = a * sqrtf(MAX(k * lin + c, 0.0f));
    }
}

static void sort(float *a, int n)
{
    for (int i = 1; i < n; i++) {
        float v = a[i];
        int j = i - 1;
        for (; j >= 0 && a[j] > v; j--) a[j + 1] = a[j];
        a[j + 1] = v;
    }
}

/* n satir, m sutun: her sutunu kendi icinde siralar (Batcher tek-cift birlestirme agi). Karsilastirmalar satir satir
   yapildigi icin vektorlesir; tek tek siralamadan ~10 kat hizli */
static void sort_columns(float *a, int n, int m)
{
    for (int p = 1; p < n; p *= 2)
        for (int k = p; k; k /= 2)
            for (int j = k % p; j + k < n; j += 2 * k)
                for (int i = j; i < MIN(j + k, n - k); i++) {
                    if (i / (2 * p) != (i + k) / (2 * p)) continue;
                    float *restrict u = a + i * m, *restrict v = a + (i + k) * m;
                    for (int x = 0; x < m; x++) { float lo = MIN(u[x], v[x]), hi = MAX(u[x], v[x]); u[x] = lo, v[x] = hi; }
                }
}

/* nvg.pipeline.row_fix(y, 11, 12) */
API void nvg_row_fix(in_t s, out_t o)
{
    enum { B = 12, W = N / B, K = 11 };
    float m[N][B], off[N], a[N];
    ROWS
    for (int y = 0; y < N; y++)
        for (int b = 0; b < B; b++) {
            float t = 0;
            for (int x = 0; x < W; x++) t += s[y * N + b * W + x];
            m[y][b] = t / W;
        }
    ROWS
    for (int y = 0; y < N; y++) {
        float d[B], w[K][B], t = 0;
        for (int i = 0; i < K; i++) memcpy(w[i], m[iclip(y + i - K / 2, 0, N - 1)], sizeof w[i]);
        sort_columns(w[0], K, B);
        for (int b = 0; b < B; b++) d[b] = m[y][b] - w[K / 2][b];
        sort(d, B);
        for (int b = B / 4; b < B - B / 4; b++) t += d[b];
        off[y] = t / (B - 2 * (B / 4));
        a[y] = fabsf(off[y]);
    }
    sort(a, N);
    float lim = 6 * 0.5f * (a[N / 2 - 1] + a[N / 2]) + 1e-3f;
    for (int y = 0; y < N; y++) {
        float d = fabsf(off[y]) > lim ? 0.0f : off[y];
        for (int x = 0; x < N; x++) o[y * N + x] = s[y * N + x] - d;
    }
}

/* ---- izleyici */
#define CUBIC(f, w0, w1, w2, w3)                                   \
    float w0 = ((-.5f * f + 1.0f) * f - .5f) * f;                  \
    float w1 = (1.5f * f - 2.5f) * f * f + 1.0f;                   \
    float w2 = ((-1.5f * f + 2.0f) * f + .5f) * f;                 \
    float w3 = (.5f * f - .5f) * f * f

/* a(q + u(q)), n x n. Taban (floor) degismeyen parcalar halinde: ic donguler vektorlesir */
static void resample(const float *a, float *o, int n, const float *u)
{
    static float b[WIDE * WIDE];
    float dy = u[0], dx = u[1], yx = u[2], yy = u[3], xy = u[4], xx = u[5], c = (n - 1) * 0.5f;
    BIG(n)
    for (int y = 0; y < n; y++) {
        float t0 = y + dy + yy * (y - c) - yx * c, *d = b + y * n;
        for (int x = 0, e; x < n; x = e) {
            int i = (int)floorf(t0 + yx * x);
            for (e = x + 1; e < n && (int)floorf(t0 + yx * e) == i; e++) {}
            const float *r0 = a + iclip(i - 1, 0, n - 1) * n, *r1 = a + iclip(i, 0, n - 1) * n;
            const float *r2 = a + iclip(i + 1, 0, n - 1) * n, *r3 = a + iclip(i + 2, 0, n - 1) * n;
            for (int j = x; j < e; j++) {
                float f = t0 + yx * j - i;
                CUBIC(f, w0, w1, w2, w3);
                d[j] = w0 * r0[j] + w1 * r1[j] + w2 * r2[j] + w3 * r3[j];
            }
        }
    }
    enum { P = MAXS + 6 };
    BIG(n)
    for (int y = 0; y < n; y++) {
        const float *s = b + y * n;
        float t0 = dx + xy * (y - c) - xx * c, g = 1 + xx, *d = o + y * n, pad[WIDE + 2 * P + 4];
        for (int i = 0; i < P; i++) pad[i] = s[0], pad[P + n + i] = s[n - 1];
        memcpy(pad + P, s, n * sizeof(float));
        for (int x = 0, e; x < n; x = e) {
            int i = (int)floorf(t0 + g * x) - x;                       /* bu parcada kaynak = x + i */
            for (e = x + 1; e < n && (int)floorf(t0 + g * e) - e == i; e++) {}
            const float *q = pad + P + iclip(i, -P + 1, P - 3);
            for (int j = x; j < e; j++) {
                float f = t0 + g * j - (j + i);
                CUBIC(f, w0, w1, w2, w3);
                d[j] = w0 * q[j - 1] + w1 * q[j] + w2 * q[j + 1] + w3 * q[j + 2];
            }
        }
    }
}

API void nvg_resample(in_t a, out_t o, in_t pose) { resample(a, o, N, pose); }

/* nvg.track.place: 6 noktali keskin suzgec, tasma sinirli */
#define P6(c, t) ((((((c[6] * (t) + c[5]) * (t) + c[4]) * (t) + c[3]) * (t) + c[2]) * (t) + c[1]) * (t) + c[0])
#define SHARP6(f, a0, a1, a2, a3, a4, a5, out)                                                         \
    {                                                                                                  \
        float g_ = 1 - (f), u_ = a2, v_ = a3, lo_ = MIN(u_, v_), hi_ = MAX(u_, v_), t_ = MIN(2 + .12f * (hi_ - lo_), 6.0f); \
        float s_ = P6(S0, f) * (a0) + P6(S1, f) * (a1) + P6(S2, f) * u_ + P6(S2, g_) * v_ + P6(S1, g_) * (a4) + P6(S0, g_) * (a5); \
        out = CLIP(s_, lo_ - t_, hi_ + t_);                                                            \
    }
static const float S0[7] = {.0000249f, .2053509f, -.3130875f, -.2591175f, .7041457f, -.4044743f, .0671366f};
static const float S1[7] = {-.0000512f, -.8242272f, 1.1189360f, .4479108f, -1.1532193f, .3988524f, .0118550f};
static const float S2[7] = {1.0001032f, -.0055976f, -1.6843391f, -.4316305f, 1.6918200f, -.4914766f, -.0789915f};

API void nvg_place(in_t a, out_t o, in_t u)
{
    enum { P = 12 };                                /* oturtma kucuk kaymalidir: |kayma| < P - 3 */
    static float b[NN];
    float dy = u[0], dx = u[1], yx = u[2], yy = u[3], xy = u[4], xx = u[5], c = (N - 1) * .5f;
    ROWS
    for (int y = 0; y < N; y++) {
        float t0 = y + dy + yy * (y - c) - yx * c, *d = b + y * N;
        for (int x = 0, e; x < N; x = e) {
            int i = (int)floorf(t0 + yx * x);
            for (e = x + 1; e < N && (int)floorf(t0 + yx * e) == i; e++) {}
            const float *r[6];
            for (int k = 0; k < 6; k++) r[k] = a + iclip(i - 2 + k, 0, N - 1) * N;
            const float *r0 = r[0], *r1 = r[1], *r2 = r[2], *r3 = r[3], *r4 = r[4], *r5 = r[5];
            for (int j = x; j < e; j++) {
                float f = t0 + yx * j - i;
                SHARP6(f, r0[j], r1[j], r2[j], r3[j], r4[j], r5[j], d[j]);
            }
        }
    }
    ROWS
    for (int y = 0; y < N; y++) {
        const float *s = b + y * N;
        float t0 = dx + xy * (y - c) - xx * c, g = 1 + xx, *d = o + y * N, pad[N + 2 * P];
        for (int i = 0; i < P; i++) pad[i] = s[0], pad[P + N + i] = s[N - 1];
        memcpy(pad + P, s, N * sizeof(float));
        for (int x = 0, e; x < N; x = e) {
            int i = (int)floorf(t0 + g * x) - x;
            for (e = x + 1; e < N && (int)floorf(t0 + g * e) - e == i; e++) {}
            const float *q = pad + P + iclip(i, 2 - P, P - 4);
            for (int j = x; j < e; j++) {
                float f = t0 + g * j - (j + i);
                SHARP6(f, q[j - 2], q[j - 1], q[j], q[j + 1], q[j + 2], q[j + 3], d[j]);
            }
        }
    }
}
API void nvg_resample_wide(in_t a, out_t o, in_t pose) { resample(a, o, WIDE, pose); }

/* nvg.track.fit: 0 uyum, 1 z */
static void fit(const float *m, const float *c, int n, int dy, int dx, float noise, float *out)
{
    double e = 1e-6, s = 0;
    int cnt = 0, y0 = MAX(-dy, 0), y1 = n - MAX(dy, 0), x0 = MAX(-dx, 0), x1 = n - MAX(dx, 0);
    for (int y = y0; y < y1; y++) {
        const float *p = m + y * n, *q = c + (y + dy) * n + dx;
        float es = 0, ss = 0;
        for (int x = x0; x < x1; x++) es += p[x] * p[x], ss += p[x] * q[x];
        e += es, s += ss, cnt += x1 - x0;
    }
    out[0] = (float)(s / MAX(e - noise * cnt, 0.05 * e));
    out[1] = (float)(s / sqrt(e));
}

/* 40x40 bolgelerin oyu: nvg.track.blocks + quality. Sablonun cift pikselleri ve karenin 4 fazi bir kez ayrilir:
   ic dongu bitisik okur, vektorlesir */
enum { BL = 36, H2 = N / 2, BW = H2 / 6 };
typedef struct { float q, full, part[BL]; int yes, say; } Vote;
enum { NF = 9 };
static const float FADE[NF] = {1, .7f, .5f, .35f, .25f, 1.5f, 2.2f, 3.3f, 5};
static struct { float m[H2 * H2], c[4][H2 * H2], noise[BL]; } thin;
static void set_thin(const float *m, const float *c, const float *var)
{
    memset(thin.noise, 0, sizeof thin.noise);
    for (int y = 0; y < H2; y++)
        for (int x = 0; x < H2; x++) {
            const float *p = c + 2 * y * N + 2 * x;
            thin.m[y * H2 + x] = m[2 * y * N + 2 * x];
            thin.c[0][y * H2 + x] = p[0], thin.c[1][y * H2 + x] = p[1], thin.c[2][y * H2 + x] = p[N], thin.c[3][y * H2 + x] = p[N + 1];
            thin.noise[y / BW * 6 + x / BW] += var[2 * y * N + 2 * x] / (BW * BW);
        }
}
static void vote(int dy, int dx, Vote *v)
{
    float e[BL] = {0}, s[BL] = {0}, c[BL] = {0}, own[BL], r, w[BL];
    int k[BL] = {0}, py = dy & 1, px = dx & 1, oy = (dy - py) / 2, ox = (dx - px) / 2, top = 0;
    int y0 = (MAX(-dy, 0) + 1) / 2, y1 = (N - MAX(dy, 0) + 1) / 2, x0 = (MAX(-dx, 0) + 1) / 2, x1 = (N - MAX(dx, 0) + 1) / 2;
    for (int y = y0; y < y1; y++) {
        const float *restrict p = thin.m + y * H2, *restrict q = thin.c[py * 2 + px] + (y + oy) * H2 + ox;
        for (int b = 0; b < 6; b++) {
            int a = MAX(x0, b * BW), z = MIN(x1, b * BW + BW), i = y / BW * 6 + b;
            float es = 0, ss = 0, cs = 0;
            for (int x = a; x < z; x++) es += p[x] * p[x], ss += p[x] * q[x], cs += q[x] * q[x];
            if (a < z) e[i] += es, s[i] += ss, c[i] += cs, k[i] += z - a;
        }
    }
    v->full = 0, v->q = -1e30f, v->yes = v->say = 0;
    for (int i = 0; i < BL; i++) {
        own[i] = MAX(e[i] - thin.noise[i] * k[i], 0.0f), r = own[i] / (e[i] + 1e-6f);
        w[i] = r * MIN(1.0f, 100 / MAX(r * own[i], 100.0f));
        v->full += .5f * w[i] * own[i];
        c[i] -= k[i];                                   /* karenin gurultusuz enerjisi */
    }
    for (int f = 0; f < NF; f++) {
        float q = 0, F = FADE[f], u = 1 / MAX(F * F, 1);
        for (int i = 0; i < BL; i++) q += MAX(w[i] * (F * s[i] - .5f * MAX(F * F * own[i], c[i])) * u, -8.0f);
        if (q > v->q) v->q = q, top = f;
    }
    for (int i = 0; i < BL; i++) {
        v->part[i] = MAX(w[i] * (FADE[top] * s[i] - .5f * MAX(FADE[top] * FADE[top] * own[i], c[i])) / MAX(FADE[top] * FADE[top], 1), -8.0f);
        int say = own[i] * own[i] > 25 * (e[i] + 1e-6f);
        v->say += say, v->yes += say && s[i] > .6f * FADE[top] * own[i] && s[i] * s[i] > 9 * e[i];
    }
}
/* tek kaymayi puanla, eskisinden iyiyse al */
static void better(int y, int x, Vote *best, int *at)
{
    Vote v;
    y = iclip(y, 8 - N, N - 8), x = iclip(x, 8 - N, N - 8);
    vote(y, x, &v);
    if (v.q > best->q) *best = v, at[0] = y, at[1] = x;
}

/* nvg.track.smear: (vy, vx) boyunda 9 orneklik duz bulaniklik, yerinde */
static void smear(float *a, int n, float vy, float vx)
{
    static float p[NN], q[NN];
    for (int f = 3; f <= 9; f += 6) {
        float u[6] = {vy / f, vx / f}, w[6] = {-vy / f, -vx / f};
        resample(a, p, n, u), resample(a, q, n, w);
        for (int i = 0; i < n * n; i++) a[i] = (a[i] + p[i] + q[i]) * (1 / 3.0f);
    }
}

static void band(const float *a, float *o)
{
    big_blur31(a, o);
    for (int i = 0; i < NN; i++) o[i] = CLIP(a[i] - o[i], -12.0f, 12.0f);
}

static void solve4(double H[4][4], double *b)
{
    for (int i = 0; i < 4; i++) {
        int p = i;
        for (int j = i + 1; j < 4; j++) if (fabs(H[j][i]) > fabs(H[p][i])) p = j;
        for (int k = 0; k < 4; k++) { double t = H[i][k]; H[i][k] = H[p][k]; H[p][k] = t; }
        double t = b[i]; b[i] = b[p]; b[p] = t;
        for (int j = i + 1; j < 4; j++) {
            double f = H[j][i] / H[i][i];
            for (int k = i; k < 4; k++) H[j][k] -= f * H[i][k];
            b[j] -= f * b[i];
        }
    }
    for (int i = 3; i >= 0; i--) {
        for (int k = i + 1; k < 4; k++) b[i] -= H[i][k] * b[k];
        b[i] /= H[i][i];
    }
}

/* nvg.track.common: bolgelerin (H'nin ust ucgeni 10, b 4 sayi) ortak hareketi -> d; info: kullanilan y, x bilgisi */
static void common(double S[BL][14], const double *prior, const double *off, double k, double *d, float *info)
{
    static const int at[4][4] = {{0, 1, 2, 3}, {1, 4, 5, 6}, {2, 5, 7, 8}, {3, 6, 8, 9}};
    double O[BL][14], M[BL][3], s2 = MAX(.15 / k, .05);
    s2 *= s2;
    for (int n = 0; n < BL; n++) {
        const double *s = S[n];
        double a = s[0], b = s[1], c = s[4], p = a + 1 / s2, q = c + 1 / s2, t = p * q - b * b;
        for (int i = 0, m = 0; i < 4; i++) {
            double u = s[at[i][0]], v = s[at[i][1]], g0 = (u * q - v * b) / t, g1 = (v * p - u * b) / t;
            for (int j = i; j < 4; j++, m++) O[n][m] = s[m] - g0 * s[at[0][j]] - g1 * s[at[1][j]];
            O[n][10 + i] = s[10 + i] - g0 * s[10] - g1 * s[11];
        }
        double m0 = a + s2 * (a * a + b * b) + .01, m2 = c + s2 * (c * c + b * b) + .01, m1 = b + s2 * b * (a + c);
        t = m0 * m2 - m1 * m1;
        M[n][0] = m2 / t, M[n][1] = -m1 / t, M[n][2] = m0 / t;
    }
    for (int i = 0; i < 4; i++) d[i] = 0;
    for (int it = 0; it < 3; it++) {
        double H[4][4] = {{0}}, b[4] = {0};
        for (int n = 0; n < BL; n++) {
            double r[2], w;
            for (int i = 0; i < 2; i++) { r[i] = S[n][10 + i]; for (int j = 0; j < 4; j++) r[i] += S[n][at[i][j]] * d[j]; }
            w = 1 + (M[n][0] * r[0] * r[0] + 2 * M[n][1] * r[0] * r[1] + M[n][2] * r[1] * r[1]) / 16;
            w = 1 / (w * w);
            for (int i = 0; i < 4; i++) { b[i] += w * O[n][10 + i]; for (int j = 0; j < 4; j++) H[i][j] += w * O[n][at[i][j]]; }
        }
        info[0] = (float)H[0][0], info[1] = (float)H[1][1];
        for (int i = 0; i < 4; i++) H[i][i] += prior[i], b[i] += prior[i] * off[i];
        solve4(H, b);
        for (int i = 0; i < 4; i++) d[i] = -b[i];
    }
}

/* kabadan inceye agirlikli Gauss-Newton: nvg.track.refine. pred: beklenen konum, info: olcumun y, x bilgisi;
   soft: hafizaya (sharp ise kareye) eklenecek bulaniklik */
#define TURN_W (1 / (.004 * .004))
#define ZOOM_W (1 / (.0025 * .0025))
static void refine(const float *m, const float *c, const float *var, float *pose, const float *pred, float jerk,
                   const float *soft, int sharp, float *info)
{
    static float ms[3][NN], cs[3][NN], vs[3][NN], s[NN], gy[NN], gx[NN], e[NN], z[NN];
    int blurred = soft[0] != 0 || soft[1] != 0, steps[3] = {3, blurred ? 4 : 3, 4};
    memcpy(ms[0], m, sizeof ms[0]);
    memcpy(cs[0], c, sizeof cs[0]);
    memcpy(vs[0], var, sizeof vs[0]);
    for (int l = 1, n = N; l < 3; l++, n /= 2) {
        half(ms[l - 1], ms[l], n, .25f), half(cs[l - 1], cs[l], n, .25f), half(vs[l - 1], vs[l], n, .0625f);
        if (l == 1 && blurred) smear(sharp ? cs[1] : ms[1], 120, soft[0] / 2, soft[1] / 2);
    }
    double at[6];
    for (int i = 0; i < 6; i++) at[i] = pose[i];
    for (int lev = 2; lev >= blurred; lev--) {
        int n = N >> lev;
        float k = (float)(1 << lev), own = lev == 2 ? .0625f : lev == 1 ? .25f : 1.0f, mid = (n - 1) * .5f, lim = mid - 1;
        const float *t = ms[lev], *g = t;
        float X[N];
        for (int x = 0; x < n; x++) X[x] = x - mid;
        if (lev == 0) { box(t, s, n, n, 3); g = s; }
        memset(gy, 0, n * n * sizeof(float));
        memset(gx, 0, n * n * sizeof(float));
        BIG(n)
        for (int y = 0; y < n; y++) {
            if (y > 0 && y < n - 1)
                for (int x = 0; x < n; x++) gy[y * n + x] = .5f * (g[(y + 1) * n + x] - g[(y - 1) * n + x]);
            for (int x = 1; x < n - 1; x++) gx[y * n + x] = .5f * (g[y * n + x + 1] - g[y * n + x - 1]);
        }
        for (int it = 0; it < steps[lev]; it++) {
            float u[6] = {(float)(at[0] / k), (float)(at[1] / k), (float)at[2], (float)at[3], (float)at[4], (float)at[5]};
            resample(cs[lev], e, n, u);
            SPLIT(omp parallel for simd schedule(static) if (n >= 120))
            for (int i = 0; i < n * n; i++) e[i] -= t[i];
            box(e, z, n, n, 3);
            double S[BL][14] = {{0}}, V[BL] = {0}, d[4];
            BANDS(n)
            for (int y = 0; y < n; y++) {
                float wr[N];
                /* ayri basit donguler: Pi'nin derleyicisi de vektorlestirebilsin */
                const float *restrict py = gy + y * n, *restrict px = gx + y * n, *restrict pe = e + y * n;
                const float *restrict pz = z + y * n, *restrict pv = vs[lev] + y * n;
                float Y = y - mid, oy = Y + u[0] + u[3] * Y, ox = u[1] + u[4] * Y, gX = 1 + u[5];
                for (int x = 0; x < n; x++) {
                    float q = pv[x] + own, i = 1 + pz[x] * pz[x] / q;                               /* 9 z^2 / 9 */
                    float over = MAX(fabsf(oy + u[2] * X[x]), fabsf(ox + gX * X[x])) - lim;
                    wr[x] = over <= 0 ? 1.0f / (q * i * i) : 0.0f;
                }
                for (int g6 = 0, w6 = n / 6; g6 < 6; g6++) {
                    float sv = 0, s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0, s8 = 0, s9 = 0, sa = 0, sb = 0, sc = 0, sd = 0;
                    for (int x = g6 * w6; x < g6 * w6 + w6; x++) {
                        float A = py[x], B = px[x], C = A * X[x] - B * Y, D = A * Y + B * X[x], w = wr[x];
                        float wA = w * A, wB = w * B, wC = w * C, wD = w * D, f = pe[x];
                        s0 += wA * A, s1 += wA * B, s2 += wA * C, s3 += wA * D, s4 += wB * B, s5 += wB * C, s6 += wB * D;
                        s7 += wC * C, s8 += wC * D, s9 += wD * D, sa += wA * f, sb += wB * f, sc += wC * f, sd += wD * f, sv += w * pv[x];
                    }
                    float a[14] = {s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, sa, sb, sc, sd};
                    double *o = S[y / w6 * 6 + g6];
                    for (int i = 0; i < 14; i++) o[i] += a[i];
                    V[y / w6 * 6 + g6] += sv;
                }
            }
            for (int i = 0; i < BL; i++) {              /* sablonun gurultusu egim gibi gorunur, 'kayma yok' der */
                double r = MAX(1 - (lev ? 1.0 : 2 / 27.0) * V[i] / MAX(S[i][0] + S[i][4], 1e-9), 0);
                for (int j = 0; j < 14; j++) S[i][j] *= j < 10 ? r * r : r;
            }
            double w[4] = {k / jerk * k / jerk, k / jerk * k / jerk, TURN_W, ZOOM_W};
            double off[4] = {(at[0] - pred[0]) / k, (at[1] - pred[1]) / k, (at[2] - at[4]) / 2 - (pred[2] - pred[4]) / 2,
                             (at[3] + at[5]) / 2 - (pred[3] + pred[5]) / 2};
            common(S, w, off, k, d, info);
            double p = CLIP(d[0], -2, 2), q = CLIP(d[1], -2, 2), th = CLIP(d[2], -.03, .03), zm = CLIP(d[3], -.03, .03);
            at[0] += k * p, at[1] += k * q, at[2] += th, at[3] += zm, at[4] -= th, at[5] += zm;
            if (MAX(fabs(p), fabs(q)) < .02 && MAX(fabs(d[2]), fabs(d[3])) * n < .04) break;
        }
    }
    for (int i = 0; i < 6; i++) pose[i] = (float)at[i];
}

/* nvg.track.Tracker.choose: kaba kayma -> at */
static void choose(const float *m, const float *c, int gy, int gx, int *at)
{
    static const int cross[5][2] = {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    static float m2[120 * 120], c2[120 * 120], m4[3600], c4[3600];
    enum { R = MAXS / 4, D = 2 * R + 1 };
    Vote near = {.q = -1e30f}, ring = near, other = near;
    float z[D][D], f[2];
    int cand[5][2] = {{0, 0}}, far[2] = {0, 0}, mine = 0, theirs = 0;
    for (int j = 0; j < 5; j++) better(gy + cross[j][0], gx + cross[j][1], &near, at);
    if (near.q > .7f * near.full && near.say > 5) return;
    for (int y = -4; y < 5; y += 2)
        for (int x = -4; x < 5; x += 2) better(gy + y, gx + x, &ring, cand[1]);
    half(m, m2, N, .25f), half(c, c2, N, .25f), half(m2, m4, 120, .25f), half(c2, c4, 120, .25f);
    ROWS
    for (int y = 0; y < D; y++)
        for (int x = 0; x < D; x++) { float g[2]; fit(m4, c4, 60, y - R, x - R, 0, g); z[y][x] = g[1]; }
    for (int i = 2; i < 5; i++) {
        int py = 0, px = 0;
        for (int y = 0; y < D; y++)
            for (int x = 0; x < D; x++) if (z[y][x] > z[py][px]) py = y, px = x;
        for (int y = MAX(py - 1, 0); y <= MIN(py + 1, D - 1); y++)
            for (int x = MAX(px - 1, 0); x <= MIN(px + 1, D - 1); x++) z[y][x] = -1e30f;
        float top = -1e30f;
        for (int a = -2; a < 3; a++)
            for (int b = -2; b < 3; b++) {
                int y = 2 * (py - R) + a, x = 2 * (px - R) + b;
                fit(m2, c2, 120, y, x, 0, f);
                if (f[1] > top) top = f[1], cand[i][0] = 2 * y, cand[i][1] = 2 * x;
            }
    }
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) better(cand[i][0] + cross[j][0], cand[i][1] + cross[j][1], &other, far);
    if (near.q >= other.q) return;
    for (int i = 0; i < BL; i++) mine += near.part[i] - other.part[i] > 3, theirs += near.part[i] - other.part[i] < -3;
    if (mine < MAX(5, .25f * (mine + theirs))) at[0] = far[0], at[1] = far[1];
}

/* bir izleme adimi. st: vy, vx, kayip, uyum, z, jerk, pozlama payi, hafizanin bulanikligi (y, x); base: hafiza izgarasina
   gore son konum. Doner: 1 konum bulundu ya da surduruldu (pose), 0 hafiza silinsin */
API int nvg_track(in_t mem, in_t cur, in_t var, in_t base, out_t st, out_t pose)
{
    static float m[NN], c[NN];
    float f[2];
    int at[2] = {0, 0}, by, bx;
    band(mem, m), band(cur, c);
    double mean = 0;
    for (int y = 0; y < N; y++) { float t = 0; for (int x = 0; x < N; x++) t += var[y * N + x]; mean += t; }
    set_thin(m, c, var);
    choose(m, c, iclip((int)rintf(base[0] + st[0]), -MAXS, MAXS), iclip((int)rintf(base[1] + st[1]), -MAXS, MAXS), at);
    by = at[0], bx = at[1];
    float fy = (by - base[0]) * st[6], fx = (bx - base[1]) * st[6], gap = fy * fy + fx * fx - st[7] * st[7] - st[8] * st[8], add[2] = {0, 0};
    if (fabsf(gap) > 9) {                                                     /* bulanikliklari esitle */
        float ay = gap < 0 ? st[7] : fy, ax = gap < 0 ? st[8] : fx, q = sqrtf(fabsf(gap) / (ay * ay + ax * ax));
        add[0] = ay * q, add[1] = ax * q;
    }
    memcpy(pose, base, 6 * sizeof(float));
    pose[0] = by, pose[1] = bx;
    float pred[6], info[2], far;
    memcpy(pred, base, sizeof pred);
    pred[0] += st[0], pred[1] += st[1];
    far = MAX(fabsf(by - pred[0]), fabsf(bx - pred[1]));                       /* ani hareket: gecmise guvenme */
    float jerk = far > 3 * st[5] + 1 ? 16.0f : st[5];
    refine(m, c, var, pose, pred, jerk, add, gap < 0, info);
    by = iclip((int)rintf(pose[0]), -MAXS, MAXS), bx = iclip((int)rintf(pose[1]), -MAXS, MAXS);
    fit(m, c, N, by, bx, (float)(mean / NN), f);
    Vote v;
    vote(by, bx, &v);
    st[3] = f[0], st[4] = f[1];
    int sane = MAX(fabsf(pose[0]), fabsf(pose[1])) <= MAXS;
    for (int i = 2; i < 6; i++) sane &= fabsf(pose[i]) < .15f;
    if (sane && ((f[0] >= .45f && f[1] >= 6.0f) || (v.say > 5 && v.yes >= MAX(5, .25f * v.say)))) {
        float miss = 0, j2 = st[5] * st[5];
        for (int i = 0; i < 2; i++) {
            float q = 1 / MAX(info[i], 1e-3f), t = (pose[i] - pred[i]) * (1 + q / (jerk * jerk));
            miss += MAX(t * t - q, 0.0f) / 2;
        }
        st[5] = CLIP(sqrtf(j2 + (miss > j2 ? .6f : .15f) * (miss - j2)), .25f, 4.0f);
        st[0] = pose[0] - base[0], st[1] = pose[1] - base[1], st[2] = 0;
        return 1;
    }
    st[2] += 1;
    memcpy(pose, base, 6 * sizeof(float));
    if (MAX(fabsf(st[0]), fabsf(st[1])) <= 1.5f) { st[0] = st[1] = 0; return 1; }
    if (st[2] <= 2) { pose[0] += st[0], pose[1] += st[1]; return 1; }
    st[0] = st[1] = 0;
    return 0;
}

/* ---- cekirdek */
static void slope(const float *m, float *o)
{
    static float b[NN], g[NN];
    box(m, b, N, N, 3);
    ROWS
    for (int y = 0; y < N; y++) {
        const float *u = b + MAX(y - 1, 0) * N, *d = b + MIN(y + 1, N - 1) * N, *c = b + y * N;
        float *q = g + y * N;
        for (int x = 1; x < N - 1; x++) q[x] = .5f * MAX(fabsf(c[x + 1] - c[x - 1]), fabsf(d[x] - u[x]));
        q[0] = .5f * MAX(fabsf(c[1] - c[0]), fabsf(d[0] - u[0]));
        q[N - 1] = .5f * MAX(fabsf(c[N - 1] - c[N - 2]), fabsf(d[N - 1] - u[N - 1]));
    }
    ROWS
    for (int y = 0; y < N; y++) {
        const float *u = g + MAX(y - 1, 0) * N, *d = g + MIN(y + 1, N - 1) * N, *c = g + y * N;
        float *q = o + y * N;
        for (int x = 0; x < N; x++) q[x] = MAX(c[x], MAX(u[x], d[x]));
        for (int x = 1; x < N - 1; x++) q[x] = MAX(q[x], MAX(c[x - 1], c[x + 1]));
        q[0] = MAX(q[0], c[1]), q[N - 1] = MAX(q[N - 1], c[N - 2]);
    }
}

/* 3x3 en buyuk, n x n, kenar tekrarli, yerinde */
static void widen(float *a, int n)
{
    static float t[NN / 4];
    for (int y = 0; y < n; y++) {
        const float *s = a + y * n;
        float *d = t + y * n;
        for (int x = 1; x < n - 1; x++) d[x] = MAX(s[x], MAX(s[x - 1], s[x + 1]));
        d[0] = MAX(s[0], s[1]), d[n - 1] = MAX(s[n - 1], s[n - 2]);
    }
    for (int y = 0; y < n; y++) {
        const float *u = t + MAX(y - 1, 0) * n, *c = t + y * n, *d = t + MIN(y + 1, n - 1) * n;
        for (int x = 0; x < n; x++) a[y * n + x] = MAX(c[x], MAX(u[x], d[x]));
    }
}

/* t0: 6x6 kanitin esigi; wide: kaniti 2 piksel yay (nvg.core.gate) */
API void nvg_gate(in_t cur, in_t mem, in_t var, float black, float speed, float level, float tol, float t0, int wide, out_t g)
{
    static float sl[NN], z[NN], b[NN], h[NN / 4], hb[NN / 4], t[NN];
    float thr = t0 + 1.9f * MIN(1.0f, speed * .5f);
    slope(mem, sl);
    EACH
    for (int i = 0; i < NN; i++) {
        float a = level * (mem[i] - black), c = tol * sl[i];
        z[i] = (cur[i] - mem[i]) / sqrtf(1 + var[i] + a * a + c * c);
    }
    box(z, b, N, N, 3);
    half(z, h, N, .25f);
    box(h, hb, 120, 120, 3);
    for (int i = 0; i < NN / 4; i++) hb[i] = fabsf(hb[i]);
    if (wide) widen(hb, 120);
    ROWS
    for (int y = 0; y < N; y++) {
        const float *q = hb + (y / 2) * 120;
        for (int x = 0; x < N; x++) {
            float near = 3 * fabsf(b[y * N + x]), one = fabsf(z[y * N + x]), blk = 6 * q[x / 2] - thr;
            float e = MAX(MAX(near - 4.4f, one - 5.7f), MIN(blk, near)) * .85f;
            t[y * N + x] = CLIP(e, 0.0f, 1.0f);
        }
    }
    box(t, b, N, N, 3);
    EACH
    for (int i = 0; i < NN; i++) g[i] = t[i] * MIN(b[i] * 2.25f + MAX(fabsf(z[i]) - 4, 0.0f), 1.0f);
}

/* nvg.pipeline.shift_fill, yerinde. fill: yeni acilan yerin degerleri; NULL ise sabit v */
API void nvg_shift(float *a, int dy, int dx, const float *fill, float v)
{
    int x0 = MAX(dx, 0), x1 = N + MIN(dx, 0);
    for (int i = 0; i < N; i++) {
        int y = dy > 0 ? N - 1 - i : i, k = y - dy;                     /* kaynak satir ezilmeden okunsun */
        float *d = a + y * N;
        if (k >= 0 && k < N && x1 > x0) memmove(d + x0, a + k * N + x0 - dx, (x1 - x0) * sizeof(float));
        for (int x = 0; x < N; x++)
            if (k < 0 || k >= N || x < x0 || x >= x1) d[x] = fill ? fill[y * N + x] : v;
    }
}

/* yeni acilan yer: 1 */
API void nvg_fresh(unsigned char *f, int dy, int dx)
{
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++) f[y * N + x] = y - dy < 0 || y - dy >= N || x - dx < 0 || x - dx >= N;
}

/* nvg.core.light_ratio: once kare, sonra bant, sonra blok. m: isaret, d: ortanca fark, sd: gurultusu; g: hafizanin,
   f: karenin carpani */
enum { LB = 15 };
static float odd(float z) { float q = 1 + z * z / 9; return 1 / (q * q); }
static void light_ratio(const float *m, const float *d, const float *sd, const float *par, float *g, float *f)
{
    float a[LB * LB], b[LB * LB], s[LB * LB], h[LB] = {0}, all = 0, wide = 0, sum = 0;
    for (int i = 0; i < LB * LB; i++) a[i] = MAX(m[i], 0.0f) / sd[i], b[i] = d[i] / sd[i];
    for (int it = 0; it < 4; it++) {
        double p = 0, q = 1;
        for (int i = 0; i < LB * LB; i++) { float w = a[i] * odd(b[i] - a[i] * all); p += w * b[i], q += w * a[i]; }
        all = (float)(p / q), wide = (float)q - 1;
    }
    all *= MAX(0.0f, 1 - 4 / MAX(all * all * wide, 1e-6f));
    for (int i = 0; i < LB * LB; i++) b[i] -= a[i] * all;
    for (int y = 0; y < LB; y++) {
        const float *A = a + y * LB, *D = b + y * LB;
        float info = 0;
        for (int it = 0; it < 3; it++) {
            float p = 0, q = 0;
            for (int x = 0; x < LB; x++) { float w = A[x] * odd(D[x] - A[x] * h[y]); p += w * D[x], q += w * A[x]; }
            h[y] = p / (q + 1), info = q;
        }
        sum += h[y] * h[y] * info;
    }
    float keep = MAX(0.0f, 1 - (LB - 2) / MAX(sum, 1e-6f));
    for (int i = 0; i < LB * LB; i++) {
        float z = b[i] - a[i] * h[i / LB] * keep;
        s[i] = fabsf(z) > par[1] && m[i] > par[2] ? z * sd[i] / MAX(m[i], par[2]) : 0.0f;
    }
    for (int y = 0; y < LB; y++)
        for (int x = 0; x < LB; x++) {
            float w[9];
            for (int j = 0; j < 9; j++) w[j] = s[iclip(y + j / 3 - 1, 0, LB - 1) * LB + iclip(x + j % 3 - 1, 0, LB - 1)];
            sort(w, 9);
            float wide = CLIP(all + h[y] * keep, -par[3], par[3]), own = CLIP(w[4], -par[0], par[0]);
            g[y * LB + x] = 1 + par[4] * wide + own;
            f[y * LB + x] = g[y * LB + x] / (1 + wide + own);
        }
}

/* nvg.core.match_light, mem ve cur yerinde. par: blokta en cok oran, anlamlilik, en az isaret; kare + bantta en cok oran,
   hafizanin yeni isiga yaklasma payi */
API void nvg_match_light(out_t mem, out_t cur, in_t var, float k, float r, in_t par)
{
    static float lin[NN], new[NN], G[NN];
    float g[LB * LB], f[LB * LB], m[LB * LB], e[LB * LB], s[LB * LB], h = .5f * k, c = r * r, q = 1 / k, a = 2 / k;
    EACH
    for (int i = 0; i < NN; i++) {
        float t = h * MAX(mem[i], 0.0f), u = h * MAX(cur[i], 0.0f);
        lin[i] = (t * t - c) * q, new[i] = (u * u - c) * q;
    }
    ROWS
    for (int y = 0; y < LB; y++) {
        float d[64][LB];                                /* 64 ornek x 15 blok: ortancalar birlikte */
        for (int x = 0; x < LB; x++) {
            float u = 0, v = 0;
            for (int j = 0, n = 0; j < 16; j += 2)
                for (int i = 0; i < 16; i += 2, n++) {
                    int p = (y * 16 + j) * N + x * 16 + i;
                    d[n][x] = new[p] - lin[p], u += lin[p], v += var[p];
                }
            u /= 64, v /= 64;
            m[y * LB + x] = u, s[y * LB + x] = 1.25f / 8 * sqrtf((k * MAX(u, 0.0f) + c) * (1 + v));
        }
        sort_columns(d[0], 64, LB);
        for (int x = 0; x < LB; x++) e[y * LB + x] = .5f * (d[31][x] + d[32][x]);
    }
    light_ratio(m, e, s, par, g, f);
    for (int n = 0; n < 2; n++) {
        const float *v = n ? new : lin;
        float *o = n ? cur : mem;
        enlarge(n ? f : g, LB, 16, G);
        EACH
        for (int i = 0; i < NN; i++) {
            float l = v[i] > 0 ? v[i] * G[i] : v[i];
            o[i] = a * sqrtf(MAX(k * l + c, 0.0f));
        }
    }
}

/* nvg.core.light_jump: ani isikta mem ve var yerinde yeni isiga carpilir. par: nvg.core.JUMP. Doner: degisti mi */
API int nvg_light_jump(out_t mem, in_t cur, out_t var, float k, float r, in_t par)
{
    enum { S = 16, B2 = LB * LB };
    static float lin[NN], new[NN], G[NN];
    float h = .5f * k, c = r * r, q = 1 / k, a = 2 / k, g[B2], lg[B2], on[B2], lm[B2], sm[B2], med[B2];
    unsigned char see[B2], hot[B2];
    int n = 0, m = 0;
    EACH
    for (int i = 0; i < NN; i++) {
        float t = h * MAX(mem[i], 0.0f), u = h * MAX(cur[i], 0.0f);
        lin[i] = (t * t - c) * q, new[i] = (u * u - c) * q;
    }
    shrink(lin, lm, S), shrink(new, sm, S);
    for (int b = 0; b < B2; b++) {                      /* ucuz eleme: degisimi gorebilecek bloklarin yarisi degisti mi */
        float l = MAX(lm[b], 0.0f), t = MAX(l, sm[b]), d = fabsf(sm[b] - lm[b]);
        see[b] = par[1] * t > par[0] * sqrtf((k * t + c) / 256);
        hot[b] = d > par[1] * MAX(l, .5f) && d > par[0] * sqrtf(c / 256);
        n += see[b], m += see[b] & hot[b];
    }
    if (n < 6 || m < par[2] * n) return 0;
    m = 0;
    for (int b = 0; b < B2; b++) {
        float pp = 0, ps = 0, nv = 0, pm = 0, vm = 0, e = 0, ex = 0, ey = 0, t = 0, tx = 0, ty = 0;
        int at = b / LB * S * N + b % LB * S;
        on[b] = lg[b] = 0;
        if (!hot[b]) continue;
        for (int y = 0; y < S; y++)
            for (int i = at + y * N, z = i + S; i < z; i++) {
                float p = MAX(lin[i], 0.0f), o = k * p + c;
                pp += p * p, ps += p * new[i], nv += o, vm += var[i] * o, pm += p;
            }
        if (fabsf(sm[b] - lm[b]) <= par[0] * sqrtf(nv + vm) / 256) continue;
        g[b] = CLIP(ps / MAX(pp, 1e-3f), 1 / 32.0f, 32.0f);
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++) {
                float s = new[at + y * N + x], d = s - g[b] * lin[at + y * N + x], X = x - 7.5f, Y = y - 7.5f;
                e += d * d, ex += d * X, ey += d * Y, t += s * s, tx += s * X, ty += s * Y;
            }
        e = (e - (ex * ex + ey * ey) / 5440) / 256, t = (t - (tx * tx + ty * ty) / 5440) / 256 - sm[b] * sm[b];
        nv = k * g[b] * pm / 256 + c + g[b] * g[b] * vm / 256;
        if (e >= MAX(par[4] * nv, par[5] * t)) continue;
        on[b] = 1, lg[b] = log2f(g[b]);
        if (see[b]) med[m++] = fabsf(lg[b]);
    }
    if (m < par[2] * n) return 0;
    sort(med, m);
    if (.5f * (med[(m - 1) / 2] + med[m / 2]) < par[3]) return 0;
    for (int it = 0; it < 4; it++) {                    /* uymayan ve karanlik bloklar komsularindan */
        float was[B2], old[B2];
        memcpy(was, on, sizeof was), memcpy(old, lg, sizeof old);
        for (int y = 0; y < LB; y++)
            for (int x = 0; x < LB; x++) {
                float t = 0, w = 0;
                if (was[y * LB + x]) continue;
                for (int j = MAX(y - 1, 0); j <= MIN(y + 1, LB - 1); j++)
                    for (int i = MAX(x - 1, 0); i <= MIN(x + 1, LB - 1); i++) t += was[j * LB + i] * old[j * LB + i], w += was[j * LB + i];
                if (w >= 2) on[y * LB + x] = 1, lg[y * LB + x] = t / w;
            }
    }
    for (int b = 0; b < B2; b++) g[b] = exp2f(lg[b]);
    enlarge(g, LB, S, G);
    EACH
    for (int i = 0; i < NN; i++) {
        float p = MAX(lin[i], 0.0f), v = var[i] * G[i] * G[i] * (k * p + c) / (k * G[i] * p + c) + .004f;
        var[i] = MIN(v, 1.0f);
        mem[i] = a * sqrtf(MAX(k * lin[i] * G[i] + c, 0.0f));
    }
    return 1;
}

/* agin girdisi: nvg.net.planes + unshuffle -> (32, 120, 120) */
API void nvg_planes(in_t cur, in_t mem, in_t var, in_t g0, in_t hold, in_t hid, float persist, out_t o)
{
    enum { H = 120, HH = H * H };
    static float s[900], lm[NN], d[NN], b[NN];
    shrink(mem, s, 8);
    enlarge(s, 30, 8, lm);
    EACH
    for (int i = 0; i < NN; i++) d[i] = cur[i] - mem[i];
    box(d, b, N, N, 3);
    float q = 1.0f / persist;
    ROWS
    for (int y = 0; y < N; y++) {
        const float *c = cur + y * N, *m = mem + y * N, *v = var + y * N, *l = lm + y * N, *z = b + y * N, *g = g0 + y * N, *e = hold + y * N;
        float p[8][N];
        for (int x = 0; x < N; x++) p[0][x] = CLIP((c[x] - l[x]) * .25f, -8.0f, 8.0f), p[1][x] = CLIP((m[x] - l[x]) * .25f, -8.0f, 8.0f);
        for (int x = 0; x < N; x++) p[2][x] = CLIP(z[x] / sqrtf(v[x] + 1), -8.0f, 8.0f), p[3][x] = sqrtf(v[x]);
        for (int x = 0; x < N; x++) p[4][x] = g[x], p[5][x] = e[x] * q;
        memcpy(p[6], hid + y * N, sizeof p[6]);
        memcpy(p[7], hid + NN + y * N, sizeof p[7]);
        for (int i = 0; i < 8; i++) {
            float *a = o + (4 * i + 2 * (y & 1)) * HH + (y / 2) * H, *r = a + HH;
            for (int x = 0; x < H; x++) a[x] = p[i][2 * x], r[x] = p[i][2 * x + 1];
        }
    }
}

/* agin ciktisi (20, 120, 120; tanh uygulanmis) -> dg, ds (olu bolgeli), dr, 2 gizli */
API void nvg_unplanes(in_t a, float dead, float leak, out_t dg, out_t ds, out_t dr, out_t hid)
{
    enum { H = 120, HH = H * H };
    float *o[5] = {dg, ds, dr, hid, hid + NN};
    float q = 1.0f / (1 - dead);
    for (int i = 0; i < 5; i++) {
        ROWS
        for (int y = 0; y < N; y++) {
            const float *u = a + (4 * i + 2 * (y & 1)) * HH + (y / 2) * H, *v = u + HH;
            float *d = o[i] + y * N;
            for (int x = 0; x < H; x++) d[2 * x] = u[x], d[2 * x + 1] = v[x];
            if (i < 2)
                for (int x = 0; x < N; x++) {
                    float t = MAX(fabsf(d[x]) - dead, 0.0f) * q;
                    d[x] = (d[x] < 0 ? -t : t) + leak * d[x];
                }
        }
    }
}

/* birlestirme + uzamsal temizlik. par: MIN_WEIGHT, PERSIST, PERSIST_G, ADOPT, R_MAX. fresh: yeni acilan yer (0/1).
   mem, var, hold yerinde guncellenir; out VST biriminde, sigma beklenen gurultu */
API void nvg_fuse(in_t cur, out_t mem, out_t var, out_t hold, in_t g0, in_t dg, in_t ds, in_t dr,
                  const unsigned char *restrict fresh, in_t table, int size, in_t par, out_t out, out_t sigma)
{
    static float g[NN], b[NN], x3[NN], x5[NN], x7[NN], mid[NN], tx[NN];
    static int idx[NN];
    float wmin = par[0], per = par[1], pg = par[2], ad = par[3], rmax = par[4];
    EACH
    for (int i = 0; i < NN; i++) g[i] = CLIP(g0[i] + dg[i], 0.0f, 1.0f);
    box(g, b, N, N, 3);
    EACH
    for (int i = 0; i < NN; i++) {
        float h = CLIP(hold[i] + (((b[i] > pg) | (g[i] > .5f)) ? 1.0f : -1.0f), 0.0f, per + 1);
        float a = CLIP(CLIP(h - (per - 1), 0.0f, 1.0f) + ds[i], 0.0f, 1.0f);
        float v = var[i], base = MAX(v / (1 + v), wmin), w = MAX(base, g[i]);
        float s = MAX(a > 0 ? base : base * (1 - g[i]), a * MAX(g[i], ad)), d = cur[i] - mem[i];
        float nv = (1 - w) * (1 - w) * v + w * w, sv = (1 - s) * (1 - s) * v + s * s;
        out[i] = mem[i] + w * d;
        mem[i] += s * d;
        int f = fresh[i];
        sigma[i] = sqrtf(f ? 1.0f : nv);
        var[i] = f ? 1.0f : sv;
        hold[i] = f ? 0.0f : h;
    }
    box(out, x3, N, N, 3), box(x3, x5, N, N, 5), box(x5, x7, N, N, 7);
    EACH
    for (int i = 0; i < NN; i++) mid[i] = fabsf(x3[i] - x5[i]) / sigma[i];
    box(mid, tx, N, N, 3);
    EACH
    for (int i = 0; i < NN; i++) {
        float q = 1.0f / sigma[i], h = fabsf(out[i] - x3[i]) * q, l = fabsf(x5[i] - x7[i]) * q;
        int a = (int)MIN(h * 3, 15.0f), m = (int)MIN(mid[i] * 9, 11.0f), c = (int)MIN(l * 12, 7.0f), t = (int)CLIP(tx[i] * 6 - 1, 0.0f, 3.0f);
        idx[i] = ((a * 12 + m) * 8 + c) * 4 + t;
    }
    const float *A = table, *B = table + size, *C = table + 2 * size;
    EACH
    for (int i = 0; i < NN; i++) {
        float d1 = out[i] - x3[i], d2 = x3[i] - x5[i], d3 = x5[i] - x7[i], q = 1.0f / sigma[i];
        float k = (A[idx[i]] * d1 + B[idx[i]] * d2 + C[idx[i]] * d3) * q;
        k *= 1 - .26f * CLIP(mid[i] + fabsf(d3) * q - .7f, 0.0f, 1.0f);
        k = CLIP(k, -rmax, rmax);
        out[i] += sigma[i] * CLIP(dr[i] - k, -rmax, rmax);
    }
}

/* nvg.core.despeckle, yerinde */
API void nvg_despeckle(out_t x, in_t sigma, float limit, float keep)
{
    static float up[NN], dn[NN], o[NN];                 /* yatay 3'lu en buyuk / en kucuk */
    ROWS
    for (int y = 0; y < N; y++) {
        const float *a = x + y * N;
        float *u = up + y * N, *d = dn + y * N;
        for (int i = 1; i < N - 1; i++) u[i] = MAX(a[i], MAX(a[i - 1], a[i + 1])), d[i] = MIN(a[i], MIN(a[i - 1], a[i + 1]));
        u[0] = MAX(a[0], a[1]), d[0] = MIN(a[0], a[1]), u[N - 1] = MAX(a[N - 1], a[N - 2]), d[N - 1] = MIN(a[N - 1], a[N - 2]);
    }
    ROWS
    for (int y = 0; y < N; y++) {
        int p = MAX(y - 1, 0) * N, q = MIN(y + 1, N - 1) * N, r = y * N;
        const float *a = x + r, *s = sigma + r;
        float *b = o + r;
        for (int i = 0; i < N; i++) {
            float l = a[MAX(i - 1, 0)], m = a[MIN(i + 1, N - 1)];
            float hi = MAX(MAX(l, m), MAX(up[p + i], up[q + i])), lo = MIN(MIN(l, m), MIN(dn[p + i], dn[q + i]));
            float e = a[i] - hi, f = lo - a[i], lim = limit * s[i];
            b[i] = ((e > 0) & (e < lim)) ? hi + keep * e : ((f > 0) & (f < lim)) ? lo - keep * f : a[i];
        }
    }
    memcpy(x, o, sizeof o);
}

/* ---- ton: nvg/tone.py */
static inline float flog(float x)                       /* dogal logaritma, x > 0 (Cephes) */
{
    union { float f; int i; } u = {x};
    int e = (u.i >> 23) - 127;
    u.i = (u.i & 0x7fffff) | 0x3f800000;
    int big = u.f > 1.41421356f;
    float m = (big ? .5f * u.f : u.f) - 1, k = (float)(e + big), z = m * m;
    float y = 7.0376836292e-2f * m - 1.1514610310e-1f;
    y = y * m + 1.1676998740e-1f, y = y * m - 1.2420140846e-1f, y = y * m + 1.4249322787e-1f;
    y = y * m - 1.6668057665e-1f, y = y * m + 2.0000714765e-1f, y = y * m - 2.4999993993e-1f;
    y = (y * m + 3.3333331174e-1f) * m * z - 2.12194440e-4f * k - .5f * z;
    return m + y + .693359375f * k;
}

/* s -> L = ln(1 + s/knee), kenar koruyan taban B, ceyrek cozunurlukte ortalama q ve degisinti v */
API void nvg_tone_base(in_t s, float knee, int radius, float eps, out_t L, out_t B, out_t q, out_t v)
{
    enum { M = 60 };
    static float t[M * M], m[M * M], a[M * M], b[M * M], ab[M * M], bb[M * M], A[NN];
    static float p[M][M + 32];
    float i0 = 1.0f / knee;
    EACH
    for (int i = 0; i < NN; i++) L[i] = flog(1 + MAX(s[i], -.6f * knee) * i0);
    shrink(L, q, 4);
    const float *in[4] = {q, t, a, b};
    float *out[4] = {m, v, ab, bb}, w = 1.0f / (radius * radius);
    for (int i = 0; i < M * M; i++) t[i] = q[i] * q[i];
    for (int j = 0; j < 4; j++) {                       /* radius x radius kutu, kenar tekrarli */
        if (j == 2)
            for (int i = 0; i < M * M; i++) v[i] = MAX(v[i] - m[i] * m[i], 0.0f), a[i] = v[i] / (v[i] + eps), b[i] = m[i] * (1 - a[i]);
        int h = radius / 2;
        for (int y = 0; y < M; y++)
            for (int x = 0; x < M; x++) {
                float c = 0;
                for (int k = -h; k <= h; k++) c += in[j][y * M + iclip(x + k, 0, M - 1)];
                p[y][x] = c;
            }
        for (int y = 0; y < M; y++) {
            float *d = out[j] + y * M;
            memset(d, 0, M * sizeof(float));
            for (int k = -h; k <= h; k++) {
                const float *u = p[iclip(y + k, 0, M - 1)];
                for (int x = 0; x < M; x++) d[x] += u[x];
            }
            for (int x = 0; x < M; x++) d[x] *= w;
        }
    }
    enlarge(ab, M, 4, A);
    enlarge(bb, M, 4, B);
    EACH
    for (int i = 0; i < NN; i++) B[i] += A[i] * L[i];
}

/* egri + ayrinti + dither -> LUT indeksi (0..4095). par: lo, hi, knee, gain, noise_shown, sigma_nom, spatial, detail, core */
API void nvg_tone_apply(in_t s, in_t L, in_t B, in_t sigma, float k, float r, in_t node, int bins, in_t par, in_t dither, unsigned short *restrict o)
{
    float lo = par[0], scale = bins / (par[1] - par[0]), knee = par[2], gain = par[3], shown = par[4], nom = par[5], sp = par[6];
    float up = par[7] - 1, core = par[8], c = r * r;
    ROWS
    for (int y = 0; y < N; y++) {
        float base[N], one[N];
        const float *b = B + y * N;
        for (int x = 0; x < N; x++) {
            float t = CLIP((b[x] - lo) * scale, 0.0f, bins - 1e-3f);
            int i = (int)t;
            base[x] = node[i] + (t - i) * (node[i + 1] - node[i]);
        }
        for (int x = 0; x < N; x++) {
            float v = MAX(s[y * N + x], 0.0f);
            one[x] = sp * sqrtf(k * v + c) / (knee + v);                     /* sigma = 1 icin gurultu (L birimi) */
        }
        for (int x = 0; x < N; x++) {
            int i = y * N + x;
            float d = L[i] - b[x], t = core * sigma[i] * one[x], g = MIN(gain, shown / (nom * one[x])), d2 = d * d;
            d *= g * (1 + up * d2 / (d2 + t * t));
            float room = MAX(d < 0 ? base[x] : 1 - base[x], 1e-3f), q = d / room;
            float v = (base[x] + d / sqrtf(1 + q * q)) * 255 + dither[i];
            o[i] = (unsigned short)CLIP(v * 16, 0.0f, 4095.0f);
        }
    }
}
