#pragma once

#include <chrono>

#ifndef CONN_VAR
#define CONN_VAR(x, y) x##y
#endif

#ifndef TIME_START
#define TIME_START(x) auto CONN_VAR(x, _start) = std::chrono::system_clock::now();
#endif

#ifndef TIME_END
#define TIME_END(x)                                            \
    auto CONN_VAR(x, _end) = std::chrono::system_clock::now(); \
    auto CONN_VAR(x, _time) = CONN_VAR(x, _end) - CONN_VAR(x, _start);
#endif
