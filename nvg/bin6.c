/* Ham Bayer karesinde 6x6 toplama: nvg/raw.py derler ve cagirir. shift: degeri 12 bite indiren saga kaydirma
   (Pi 5'te 4); toplamadan once yapilir, 6 * 4095 uint16'ya sigar. */
#include <stdint.h>

static inline __attribute__((always_inline)) void sum(const uint16_t *src, long stride, uint32_t *dst, int n, int shift)
{
    uint16_t row[6 * 256];
    for (int y = 0; y < n; y++) {
        for (int x = 0; x < 6 * n; x++)
            row[x] = src[x] >> shift;
        src += stride;
        for (int k = 1; k < 6; k++, src += stride)
            for (int x = 0; x < 6 * n; x++)
                row[x] += src[x] >> shift;
        for (int x = 0; x < n; x++, dst++) {
            const uint16_t *p = row + 6 * x;
            *dst = (uint32_t)p[0] + p[1] + p[2] + p[3] + p[4] + p[5];
        }
    }
}

__attribute__((visibility("default"))) void bin6(const uint16_t *src, long stride, uint32_t *dst, int n, int shift)
{
    if (shift)
        sum(src, stride, dst, n, shift);
    else
        sum(src, stride, dst, n, 0);                                   /* Pi 4: kaydirma yok, eski hizinda */
}
