#pragma once
#include <cstdlib>
#include <string>

// Value of the environment knob `name`: NONOGRAM_<name> whenever the
// environment has it (even empty), else the bare <name> that older scripts
// still set. Keeps no state, so the namespace-scope g_* constants in
// search.cpp can call it during static initialisation.
inline const char* env_knob(const char* name) {
    const std::string prefixed = std::string("NONOGRAM_") + name;
    if (const char* v = std::getenv(prefixed.c_str())) return v;
    return std::getenv(name);
}
