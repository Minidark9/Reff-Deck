#include "../Source/Meter.h"
#include <cstdio>
int main() {
    int bad = 0;
    auto check = [&](const char* name, double got, double want, double tol) {
        const bool ok = std::fabs(got - want) <= tol;
        printf("%-28s %8.2f (expected %.2f) %s\n", name, got, want, ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    };
    for (double sr : { 44100.0, 48000.0, 96000.0 }) {
        refdeck::Meter m; m.prepare(sr);
        const float a = (float) std::pow(10.0, -23.0 / 20);   // EBU case: -23 dBFS stereo 1 kHz = -23 LUFS
        for (int i = 0; i < (int) (sr * 10); ++i) { float s = a * (float) std::sin(2 * 3.14159265358979 * 1000 * i / sr); m.push(s, s); }
        check("momentary", m.momentary, -23, 0.1); check("short term", m.shortTerm, -23, 0.1);
        check("integrated", m.integrated, -23, 0.1); check("peak dB", m.peakDb, -23, 0.1);
        check("correlation", m.correlation, 1, 0.001);
        for (int i = 0; i < (int) (sr * 10); ++i) m.push(0, 0);
        check("integrated after silence", m.integrated, -23, 0.2);
    }
    printf("failures: %d\n", bad);
    return bad != 0;
}
