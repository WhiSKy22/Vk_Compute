import argparse
import os
import shutil
import subprocess
import tempfile

SHADER_DIR = "./shaders/glsl"
OUT_DIR = "./shaders/spv"
SHADER_EXTS = (".vert", ".frag", ".comp")

def run_cmd(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def compile_shader(shader_path, out_path, glslang_validator, force):
    if not force and os.path.exists(out_path):
        src_mtime = os.path.getmtime(shader_path)
        dst_mtime = os.path.getmtime(out_path)
        if src_mtime <= dst_mtime:
            return False

    cmd = [glslang_validator, "-V", shader_path, "--target-env", "vulkan1.2", "-o", out_path]
    code, stdout, stderr = run_cmd(cmd)
    if code == 0:
        print(f"Compiled {shader_path} -> {out_path}")
        return True

    print(f"Failed to compile {shader_path}")
    print("stdout:", stdout)
    print("stderr:", stderr)
    return False


def optimize_spv(spv_path, spirv_opt, optstamp_path):
    if not os.path.exists(spv_path):
        return False

    # If we already optimized this exact .spv output, skip.
    if os.path.exists(optstamp_path):
        try:
            if os.path.getmtime(optstamp_path) >= os.path.getmtime(spv_path):
                return False
        except OSError:
            pass

    out_dir = os.path.dirname(spv_path) or "."
    with tempfile.NamedTemporaryFile(prefix=os.path.basename(spv_path) + ".", suffix=".opt", dir=out_dir, delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [spirv_opt, "-O", spv_path, "-o", tmp_path]
        code, stdout, stderr = run_cmd(cmd)
        if code != 0:
            print(f"Failed to optimize {spv_path}")
            print("stdout:", stdout)
            print("stderr:", stderr)
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            return False

        os.replace(tmp_path, spv_path)
        with open(optstamp_path, "w") as f:
            f.write("spirv-opt -O\n")
        print(f"Optimized {spv_path}")
        return True
    finally:
        # Best-effort cleanup if something went wrong before os.replace().
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Compile GLSL shaders to SPIR-V (.spv).")
    parser.add_argument("--shader-dir", default=SHADER_DIR, help="Input GLSL directory (default: %(default)s)")
    parser.add_argument("--out-dir", default=OUT_DIR, help="Output SPIR-V directory (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="Force recompile even if output is up-to-date")
    parser.add_argument("--glslang-validator", default="glslangValidator", help="Path to glslangValidator binary")
    parser.add_argument("--opt", action="store_true", help="Run spirv-opt -O after compilation")
    parser.add_argument("--spirv-opt", default="spirv-opt", help="Path to spirv-opt binary")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    glslang_path = shutil.which(args.glslang_validator) or args.glslang_validator
    spirv_opt_path = shutil.which(args.spirv_opt) or args.spirv_opt

    if args.opt and shutil.which(args.spirv_opt) is None:
        print("Warning: --opt specified but spirv-opt not found on PATH; skipping optimization.")
        args.opt = False

    for root, _, files in os.walk(args.shader_dir):
        for file in files:
            if not file.endswith(SHADER_EXTS):
                continue

            shader_path = os.path.join(root, file)
            base_name, _ = os.path.splitext(file)
            out_name = base_name + ".spv"
            out_path = os.path.join(args.out_dir, out_name)

            compiled = compile_shader(shader_path, out_path, glslang_path, args.force)
            if args.opt and (compiled or os.path.exists(out_path)):
                optstamp_path = out_path + ".optstamp"
                optimize_spv(out_path, spirv_opt_path, optstamp_path)


if __name__ == "__main__":
    main()
