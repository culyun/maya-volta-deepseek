# maya-volta-deepseek

Source changes carried on the official Maya v1.1.60 base for DeepSeek inference on NVIDIA Volta (SM70).
Refreshed 2026-12-14 to commit `156434c8`. The full source patch is [`production-v1.1.60.patch`](production-v1.1.60.patch);
[`DIFFERENCES.md`](DIFFERENCES.md) describes it by file.

The engine in use was built from `503b50d4`. The source here adds three small host-side changes to it (see
[`BUILD-VALIDATION.md`](BUILD-VALIDATION.md)); the GPU code of the two builds is the same, function for function.

## Build

CMake 3.31.6, CUDA 12.8.93, GCC 12.2, Release mode, `CMAKE_CUDA_ARCHITECTURES=70`, native experts, CUDA and tests on:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target maya-ds4
```

Resolve upstream dependencies and review the configured options for your host. The package contains no model weights,
private service configuration, or production executable. Stock source licensing is retained.

## Package files

- [`DIFFERENCES.md`](DIFFERENCES.md): what changed, by file.
- [`FEATURE-FLAGS.md`](FEATURE-FLAGS.md): settings, defaults, and the values in use.
- [`FLAG-OCCURRENCES.md`](FLAG-OCCURRENCES.md): where each setting's name appears in added lines.
- [`HUNK-INDEX.md`](HUNK-INDEX.md): index of the patch's hunks.
- [`BUILD-VALIDATION.md`](BUILD-VALIDATION.md): builds, tests and comparisons.
- [`production-settings.json`](production-settings.json): the live engine's settings; not a complete environment dump.
- [`source-file-identities.json`](source-file-identities.json) and [`verification.json`](verification.json): hashes.
