/* avcore.c - Lightweight C accelerator for VISION (Tiger sector cipher).
 * Compile with:
 *   x86_64-w64-mingw32-clang -O2 -ffp-contract=off -shared -o avcore.dll avcore.c
 */
#include <stdint.h>
#include <stddef.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT void tiger_xor_sector(uint8_t *buf, size_t len, const uint8_t *key256, size_t offset) {
    for (size_t i = 0; i < len; i++) {
        buf[i] ^= key256[(offset + i) & 0xFF];
    }
}
