# Repository Guidelines

## Project Structure

- `include/Vk_Compute/`: Public C++ headers for the `Vk_Compute` static library.
- `src/`: Library implementation (Vulkan context, tensors, ops, runtime).
- `demo/`: Standalone demo/benchmark executables (e.g. `MatMul`, `Bandwidth`, `Peak`).
- `shaders/glsl/`: GLSL compute shader sources organized by feature/benchmark.
- `shaders/spv/`: Generated SPIR-V output (gitignored). Regenerate locally as needed.
- `Build/`, `Build_Android/`, `Temp/`: Local build/artifacts (gitignored; do not commit).

## Build, Test, and Development Commands

Desktop build (out-of-source, recommended):

- `cmake -S . -B Build -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`
- `cmake --build Build -j`
- Run a demo: `./Build/demo/MatMul` (binaries land in `Build/demo/`)

Android build (requires `ANDROID_NDK`, arm64):

- `cmake -S . -B Build_Android -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29`
- `cmake --build Build_Android -j`

Shader compile (requires `glslangValidator` on PATH):

- `python3 compileShader.py` (writes `shaders/spv/*.spv`)

## Coding Style & Naming Conventions

- C++20 (`CMAKE_CXX_STANDARD 20`); follow existing formatting (4-space indent, K&R braces).
- Types: `PascalCase`; member fields: trailing underscore (e.g. `precision_`).
- Keep shader naming consistent with runtime resolution: demos pass a base name and the runtime appends `*_fp16.spv` / `*_fp32.spv` (see `src/ComputeOp.cpp`).

## Testing Guidelines

- No unit-test framework; demos act as integration/perf tests.
- When changing kernels, validate correctness on small/odd sizes and report perf deltas (ms, GB/s) for a representative workload.

## Commit & Pull Request Guidelines

- Commits are short, imperative, and scoped (e.g. “Fix …”, “Optimize …”, “Add …”); avoid “Temp” commits in PRs.
- PRs should include: what changed, how to reproduce (`demo` command + args), device/GPU + driver/Vulkan version, and before/after numbers for performance-sensitive changes.

