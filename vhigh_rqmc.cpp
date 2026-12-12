// vhigh_rqmc.cpp
//
// High-dimension RQMC convergence test for the 1024-dim mask.h.  Extends
// test_rqmc.cpp to near the 1024-dim limit to prove the direction numbers are
// genuinely 1024 distinct (no collapse to the old 256 dims).
//
// Integrands with closed-form truth: multilinear, gaussian, product peak,
// additive, and an all-dimension half-space discontinuity (which should
// degrade toward Monte Carlo at high d, since it breaks the low-discrepancy
// structure).  RQMC randomization = different pixels (scramble keys); MC
// baseline = uniform points.  Smooth integrands must show RQMC slope ~ -2 and
// MC slope ~ -1.
//
// Build:  cl /nologo /O2 /std:c++17 /EHsc /I include vhigh_rqmc.cpp
// Run:    vhigh_rqmc.exe

#include "mask.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

typedef double (*Func)(const std::vector<double>&);

static inline double f_multilinear(const std::vector<double>& x) {
    double p = 1.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) p *= 1.0 + x[i] / (double)d;
    return p;
}
static double I_multilinear(int d) { return std::pow(1.0 + 0.5 / d, d); }

static inline double f_gaussian(const std::vector<double>& x) {
    double s = 0.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) s += x[i] / (double)d;
    return std::exp(s);
}
static double I_gaussian(int d) { return std::pow((double)d * (std::exp(1.0 / d) - 1.0), d); }

static inline double f_product_peak(const std::vector<double>& x) {
    double p = 1.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) p *= 1.0 / (1.0 + x[i] / (double)d);
    return p;
}
static double I_product_peak(int d) { return std::pow((double)d * std::log(1.0 + 1.0 / d), d); }

static inline double f_additive(const std::vector<double>& x) {
    double s = 0.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) s += x[i] * x[i];
    return s;
}
static double I_additive(int d) { return (double)d / 3.0; }

// Half-space discontinuity through all d dims; truth = 1/2 exactly (Irwin-Hall
// symmetry).  At high d this breaks the low-discrepancy advantage -> RQMC
// should degrade toward MC (slope ~ -1).
static inline double f_discontinuous_all(const std::vector<double>& x) {
    double s = 0.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) s += x[i];
    return s < 0.5 * d ? 1.0 : 0.0;
}
static double I_discontinuous_all(int d) { (void)d; return 0.5; }

static double rqmc_estimate(int i, int j, int N, int d, Func f) {
    std::vector<double> x(d);
    double sum = 0.0;
    for (int s = 0; s < N; ++s) {
        for (int dd = 0; dd < d; ++dd)
            x[dd] = sample_sobol_bluenoise((uint32_t)i, (uint32_t)j, (uint32_t)s, (uint32_t)dd);
        sum += f(x);
    }
    return sum / N;
}

static double rqmc_mse(int N, int d, Func f, double truth, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    double sse = 0.0;
    for (int m = 0; m < M; ++m) {
        int i = (int)(rng() % 128u), j = (int)(rng() % 128u);
        double e = rqmc_estimate(i, j, N, d, f) - truth;
        sse += e * e;
    }
    return sse / M;
}

static double mc_mse(int N, int d, Func f, double truth, int M, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<double> x(d);
    double sse = 0.0;
    for (int m = 0; m < M; ++m) {
        double sum = 0.0;
        for (int s = 0; s < N; ++s) {
            for (int dd = 0; dd < d; ++dd) x[dd] = rng() / 4294967296.0;
            sum += f(x);
        }
        double e = sum / N - truth;
        sse += e * e;
    }
    return sse / M;
}

static double fit_slope(const std::vector<int>& Ns, const std::vector<double>& mse, double* corr) {
    int K = (int)Ns.size();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int k = 0; k < K; ++k) {
        double lx = std::log2((double)Ns[k]);
        double ly = std::log2(mse[k]);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
    }
    double b = (K * sxy - sx * sy) / (K * sxx - sx * sx);
    double meanx = sx / K, meany = sy / K;
    double ssx = 0, ssy = 0, sxy2 = 0;
    for (int k = 0; k < K; ++k) {
        double lx = std::log2((double)Ns[k]), ly = std::log2(mse[k]);
        ssx += (lx - meanx) * (lx - meanx);
        ssy += (ly - meany) * (ly - meany);
        sxy2 += (lx - meanx) * (ly - meany);
    }
    *corr = sxy2 / std::sqrt(ssx * ssy);
    return b;
}

int main() {
    const int Ns[] = {128, 256, 512, 1024};
    const int Ncount = 4;
    const int M = 16;
    const int dims[] = {512, 1024};
    const int Dcount = 2;

    struct Case { const char* name; Func f; double (*ti)(int); };
    const Case cases[] = {
        {"multilinear",          f_multilinear,      I_multilinear},
        {"gaussian",             f_gaussian,         I_gaussian},
        {"product_peak",         f_product_peak,     I_product_peak},
        {"additive sum x^2",     f_additive,         I_additive},
        {"discontinuous all-dim",f_discontinuous_all,I_discontinuous_all},
    };
    const int Ccount = 5;

    std::printf("HIGH-DIM (512/1024) RQMC convergence of mask.h (M=%d)\n", M);
    std::printf("%-22s %5s | %8s %8s | %8s %8s | %8s\n",
                "integrand", "d", "RQMCslope", "MCslope", "rqmcMSE@1024", "mcMSE@1024", "VR(1024)");
    std::printf("%s\n", std::string(78, '-').c_str());

    for (int c = 0; c < Ccount; ++c) {
        for (int di = 0; di < Dcount; ++di) {
            int d = dims[di];
            double truth = cases[c].ti(d);
            std::vector<double> rqmc_vals, mc_vals;
            for (int k = 0; k < Ncount; ++k) {
                int N = Ns[k];
                rqmc_vals.push_back(rqmc_mse(N, d, cases[c].f, truth, M, 0xC0FFEEu));
                mc_vals.push_back(   mc_mse(   N, d, cases[c].f, truth, M, 0xBEEFu));
            }
            double cr, cm;
            double s_rqmc = fit_slope(std::vector<int>(Ns, Ns + Ncount), rqmc_vals, &cr);
            double s_mc   = fit_slope(std::vector<int>(Ns, Ns + Ncount), mc_vals,   &cm);
            double vr = mc_vals.back() / rqmc_vals.back();
            std::printf("%-22s %5d | %8.2f %8.2f | %.3e %.3e | %7.1fx\n",
                        cases[c].name, d, s_rqmc, s_mc,
                        rqmc_vals.back(), mc_vals.back(), vr);
        }
    }
    std::printf("\nExpected: smooth RQMC slope ~ -2, MC ~ -1, VR >> 1.  "
                "discontinuous-all should degrade toward MC.\n");
    return 0;
}
