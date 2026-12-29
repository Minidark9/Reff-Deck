// Loudness (ITU-R BS.1770 style), sample peak and stereo correlation. Plain C++17.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace refdeck {

struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0, z1 = 0, z2 = 0;
    double tick(double x) {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
    void clear() { z1 = z2 = 0; }
    static Biquad highShelf(double sr) {      // K-weighting stage 1
        const double f = 1681.974450955533, G = 3.999843853973347, Q = 0.7071752369554196;
        const double K = std::tan(3.14159265358979323846 * f / sr);
        const double Vh = std::pow(10.0, G / 20), Vb = std::pow(Vh, 0.4996667741545416);
        const double a0 = 1 + K / Q + K * K;
        return { (Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0,
                 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0 };
    }
    static Biquad highPass(double sr) {       // K-weighting stage 2
        const double f = 38.13547087602444, Q = 0.5003270373238773;
        const double K = std::tan(3.14159265358979323846 * f / sr);
        const double a0 = 1 + K / Q + K * K;
        return { 1, -2, 1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0 };
    }
};

class Meter {
    Biquad shelf[2], hp[2];
    std::array<double, 30> blocks{};          // 100 ms energies
    std::array<double, 800> histE{};          // gating histogram, 0.1 LU steps from -70
    std::array<long, 800> histN{};
    double acc = 0, xy = 0, xx = 0, yy = 0;
    int count = 0, blockLen = 4800, pos = 0, filled = 0;
    static double lufs(double e) { return e > 1e-12 ? -0.691 + 10 * std::log10(e) : -120.0; }
    double mean(int n) const {
        double s = 0;
        for (int i = 1; i <= n; ++i) s += blocks[(size_t) ((pos - i + 30) % 30)];
        return s / n;
    }
public:
    float momentary = -120, shortTerm = -120, integrated = -120, peakDb = -120, correlation = 0;

    void prepare(double sr) {
        for (int c = 0; c < 2; ++c) { shelf[c] = Biquad::highShelf(sr); hp[c] = Biquad::highPass(sr); }
        blockLen = (int) std::lround(sr / 10);
        reset();
    }
    void reset() {
        for (int c = 0; c < 2; ++c) { shelf[c].clear(); hp[c].clear(); }
        blocks.fill(0); histE.fill(0); histN.fill(0);
        acc = xy = xx = yy = 0; count = pos = filled = 0;
        momentary = shortTerm = integrated = peakDb = -120; correlation = 0;
    }
    void push(float l, float r) {
        const float a = std::max(std::fabs(l), std::fabs(r));
        if (a > 1e-6f) peakDb = std::max(peakDb, 20 * std::log10(a));
        const double kl = hp[0].tick(shelf[0].tick(l)), kr = hp[1].tick(shelf[1].tick(r));
        acc += kl * kl + kr * kr;
        xy += (double) l * r; xx += (double) l * l; yy += (double) r * r;
        if (++count < blockLen) return;

        blocks[(size_t) pos] = acc / count; pos = (pos + 1) % 30; filled = std::min(filled + 1, 30);
        correlation = xx > 1e-9 && yy > 1e-9 ? (float) (xy / std::sqrt(xx * yy)) : 0.0f;
        acc = xy = xx = yy = 0; count = 0;
        if (filled < 4) return;

        const double m = mean(4);
        momentary = (float) lufs(m);
        shortTerm = (float) lufs(mean(std::min(filled, 30)));
        if (momentary > -70) {
            const int bin = std::clamp((int) ((lufs(m) + 70) * 10), 0, 799);
            histE[(size_t) bin] += m; ++histN[(size_t) bin];
        }
        double e = 0; long n = 0;
        for (int i = 0; i < 800; ++i) { e += histE[(size_t) i]; n += histN[(size_t) i]; }
        if (n == 0) return;
        const int gate = std::clamp((int) ((lufs(e / (double) n) - 10 + 70) * 10), 0, 799);
        e = 0; n = 0;
        for (int i = gate; i < 800; ++i) { e += histE[(size_t) i]; n += histN[(size_t) i]; }
        if (n > 0) integrated = (float) lufs(e / (double) n);
    }
};
} // namespace refdeck
