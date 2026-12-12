// Academic-standard RQMC convergence test for mask.h.
//
// Method (following Owen's scrambled-net literature):
//   * Integrand family with closed-form analytic integrals (exact truth, no
//     numerical reference quadrature needed):  multilinear, gaussian,
//     product peak, additive (low effective dimension), discontinuous.
//   * RQMC: for a fixed pixel (i,j), sampleID = 0..N-1 yields N points of an
//     Owen-scrambled Sobol sequence whose scramble seed is scramblingKeys[i][j].
//     Different pixels are therefore independent randomizations of the same
//     RQMC net -> the cross-pixel mean squared error is the RQMC variance.
//   * MC baseline: plain uniform random points, same N, averaged over trials.
//   * Convergence: fit slope of log2(MSE) vs log2(N).  RQMC on smooth
//     integrands should give ~ -2 (variance ~ N^-2), MC should give ~ -1.
#include "mask.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

// ------------------------- integrands + analytic integrals ---------------
// x in [0,1)^d
static inline double f_multilinear(const std::vector<double>& x) {
    double p = 1.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) p *= 1.0 + x[i] / (double)d;
    return p;
}
// I = (1 + 1/(2d))^d
static double I_multilinear(int d) { return std::pow(1.0 + 0.5 / d, d); }

static inline double f_gaussian(const std::vector<double>& x) {
    double s = 0.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) s += x[i] / (double)d;
    return std::exp(s);
}
// I = prod_i d*(exp(1/d)-1)
static double I_gaussian(int d) { return std::pow((double)d * (std::exp(1.0 / d) - 1.0), d); }

static inline double f_product_peak(const std::vector<double>& x) {
    double p = 1.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) p *= 1.0 / (1.0 + x[i] / (double)d);
    return p;
}
// I = prod_i d*ln(1+1/d)
static double I_product_peak(int d) { return std::pow((double)d * std::log(1.0 + 1.0 / d), d); }

static inline double f_additive(const std::vector<double>& x) {
    double s = 0.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) s += x[i] * x[i];
    return s;
}
// I = d/3  (sum of marginals, effective dimension = 1)
static double I_additive(int d) { return (double)d / 3.0; }

static inline double f_discontinuous(const std::vector<double>& x) {
    return x[0] < 0.5 ? 0.0 : 1.0;   // discontinuity only in dimension 0
}
static double I_discontinuous(int d) { (void)d; return 0.5; }

// Half-space discontinuity crossing all d dimensions: f = 1{ sum x_i < d/2 }.
// The Irwin-Hall sum S = sum x_i is symmetric about d/2, so P(S < d/2) = 1/2
// exactly for every d (the discontinuity cuts through the whole domain and
// breaks the low-discrepancy advantage -> RQMC should degrade toward MC ~ -1).
static inline double f_discontinuous_all(const std::vector<double>& x) {
    double s = 0.0; int d = (int)x.size();
    for (int i = 0; i < d; ++i) s += x[i];
    return s < 0.5 * d ? 1.0 : 0.0;
}
static double I_discontinuous_all(int d) { (void)d; return 0.5; }

// --------------------------- estimators ---------------------------------
typedef double (*Func)(const std::vector<double>&);
typedef double (*TrueInt)(int);

// RQMC estimate for pixel (i,j): mean of f over N Owen-scrambled Sobol points.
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

// MSE of RQMC over M independent randomizations (M distinct pixels).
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

// MSE of plain Monte Carlo over M independent point sets.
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

// Least-squares slope of log2(mse) vs log2(N).  Returns slope (alpha as a
// negative: MSE ~ N^{slope}), plus the Pearson correlation of the fit.
static double fit_slope(const std::vector<int>& Ns, const std::vector<double>& mse,
                        double* corr) {
    int K = (int)Ns.size();
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int k = 0; k < K; ++k) {
        double lx = std::log2((double)Ns[k]);
        double ly = std::log2(mse[k]);
        sx += lx; sy += ly; sxx += lx * lx; sxy += lx * ly;
    }
    double b = (K * sxy - sx * sy) / (K * sxx - sx * sx);   // slope
    // correlation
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
    const int Ns[] = {16, 32, 64, 128, 256, 512, 1024};
    const int Ncount = 7;
    const int M = 48;                    // randomizations / trials
    const int dims[] = {16, 64, 128};    // focus on high dimensions
    const int Dcount = 3;

    struct Case { const char* name; Func f; TrueInt ti; };
    const Case cases[] = {
        {"multilinear (smooth, low-order)", f_multilinear,  I_multilinear},
        {"gaussian (smooth)",              f_gaussian,     I_gaussian},
        {"product peak (smooth, peaked)",  f_product_peak, I_product_peak},
        {"additive sum x_i^2 (eff-dim=1)", f_additive,     I_additive},
        {"discontinuous (dim 0 only)",     f_discontinuous,    I_discontinuous},
        {"discontinuous all-dims (half-sp)",f_discontinuous_all,I_discontinuous_all},
    };
    const int Ccount = 6;

    std::printf("RQMC convergence test of mask.h  (M=%d randomizations, MC baseline)\n", M);
    std::printf("%-40s %5s | %8s %8s | %8s %8s | %8s\n",
                "integrand", "d", "RQMCslope", "MCslope", "rqmcMSE@1024", "mcMSE@1024", "VR(1024)");
    std::printf("%s\n", std::string(112, '-').c_str());

    for (int c = 0; c < Ccount; ++c) {
        for (int di = 0; di < Dcount; ++di) {
            int d = dims[di];
            double truth = cases[c].ti(d);

            std::vector<double> rqmc_mse_vals, mc_mse_vals;
            for (int k = 0; k < Ncount; ++k) {
                int N = Ns[k];
                rqmc_mse_vals.push_back(rqmc_mse(N, d, cases[c].f, truth, M, 0xC0FFEEu));
                mc_mse_vals.push_back(   mc_mse(   N, d, cases[c].f, truth, M, 0xBEEFu));
            }
            double cr, cm;
            double s_rqmc = fit_slope(std::vector<int>(Ns, Ns + Ncount), rqmc_mse_vals, &cr);
            double s_mc   = fit_slope(std::vector<int>(Ns, Ns + Ncount), mc_mse_vals,   &cm);

            double vr = mc_mse_vals.back() / rqmc_mse_vals.back();   // variance reduction at N=1024

            std::printf("%-40s %5d | %8.2f %8.2f | %.3e %.3e | %7.1fx\n",
                        cases[c].name, d, s_rqmc, s_mc,
                        rqmc_mse_vals.back(), mc_mse_vals.back(), vr);
        }
    }
    std::printf("\nExpected: smooth RQMC slope ~ -2, MC slope ~ -1, VR >> 1.\n");
    return 0;
}
