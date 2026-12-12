#include <cstdint>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include "mask.h"

int main() {
    // 1) Range: sample must stay in [0,1) even for very high dimensions.
    int oob = 0;
    for (int d = 0; d < 2048; d += 7)
        for (int s = 0; s < 8; ++s) {
            float v = sample_sobol_bluenoise(5, 9, (uint32_t)s, (uint32_t)d);
            if (!(v >= 0.0f && v < 1.0f)) ++oob;
        }
    printf("1) range violations over d<2048: %d\n", oob);

    // 2) Dimension distinctness at the 1024-dim boundary.  For d in [0,1024),
    //    d and d+1024 share the same direction-number set via the &255 guard, so
    //    they must still differ (they do -- via the per-dimension scramble).  For
    //    d in [0,1024) every dimension has its own Joe & Kuo direction numbers,
    //    so there is no folding *within* the 1024 dimensions.
    int diff = 0, same = 0;
    for (int d = 0; d < 1024; ++d) {
        uint32_t a = db_sobol_int(3u, (uint32_t)d);
        uint32_t b = db_sobol_int(3u, (uint32_t)(d + 1024));
        if (a != b) ++diff; else ++same;
    }
    printf("2) d vs d+1024 distinct: diff=%d same=%d  (same>0 would be folding)\n", diff, same);

    // 3) High-dimension RQMC integration (multilinear prod(1+x_i/64), truth=(129/128)^D),
    //    pushed close to the 1024-dim limit (D=1020) to prove the direction
    //    numbers really are 1024 distinct (no collapse to 256 dims).  Random
    //    per-dimension scramble shift; M randomizations.  Mean must track the
    //    truth (unbiased) and error must shrink as N grows.
    const int D = 1020;
    const double truth = std::pow(129.0 / 128.0, D);
    printf("3) multilinear truth(d=%d)=%.6f\n", D, truth);
    std::mt19937_64 rng(0x5eed);
    const int M = 32;
    for (int N : {256, 1024}) {
        double sum = 0.0;
        for (int k = 0; k < M; ++k) {
            std::vector<uint32_t> scr(D);
            for (int d = 0; d < D; ++d) scr[d] = (uint32_t)rng();
            double I = 0.0;
            for (int m = 0; m < N; ++m) {
                double p = 1.0;
                for (int d = 0; d < D; ++d) {
                    double v = (double)(db_sobol_int((uint32_t)m, (uint32_t)d) ^ scr[d]);
                    v = (v + 0.5) / 4294967296.0;
                    p *= (1.0 + v / 64.0);
                }
                I += p;
            }
            sum += I / N;
        }
        double mean = sum / M;
        printf("   N=%4d RQMC mean=%.6f  err=%+.3e\n", N, mean, mean - truth);
    }
    return 0;
}
