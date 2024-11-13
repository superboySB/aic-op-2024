#pragma once

#include <vector>
#include <complex>

template<class T>
inline std::vector<T> getRandomData(size_t count);

template <>
std::vector<float> getRandomData(size_t count) {
    std::vector<float> ret(count);
    for (int i = 0; i < count; i++) {
        ret[i] = (float)rand() / RAND_MAX * 2.f - 1.f;
    }
    return ret;
}

template <>
std::vector<std::complex<float>> getRandomData(size_t count) {
    std::vector<std::complex<float>> ret(count);
    for (int i = 0; i < count; i++) {
        ret[i] = {(float)rand() / RAND_MAX * 2.f - 1.f, (float)rand() / RAND_MAX * 2.f - 1.f};
    }
    return ret;
}