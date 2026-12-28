// A C entry point for https://github.com/jpvantassel/ko-smooth, so that
// benchmark.py can call it through ctypes. ko-smooth itself is a program that
// reads a CSV file and always writes the same 512 output frequencies.
//
// benchmark.py compiles this file together with ko-smooth's src/smooth.cpp.

#include <cstddef>
#include <vector>

#include "smooth.h"

extern "C" void ko_smooth(const double *frequencies, const double *amplitudes,
                          std::size_t size, const double *outputs,
                          std::size_t output_size, float bandwidth, int threads,
                          double *result)
{
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    std::vector<double> frqs(frequencies, frequencies + size);
    std::vector<double> mags(amplitudes, amplitudes + size);
    std::vector<double> sfrqs(outputs, outputs + output_size);
    const std::vector<double> smags = smooth_konno_ohmachi(frqs, mags, sfrqs, bandwidth);
    for (std::size_t i = 0; i < output_size; i++)
        result[i] = smags[i];
}
