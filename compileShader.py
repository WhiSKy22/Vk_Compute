import os
import subprocess

SHADER_DIR = "./shaders/glsl"
OUT_DIR = "./shaders/spv"
SHADER_EXTS = (".vert", ".frag", ".comp")

os.makedirs(OUT_DIR, exist_ok=True)

for root, _, files in os.walk(SHADER_DIR):
    for file in files:
        if file.endswith(SHADER_EXTS):
            shader_path = os.path.join(root, file)
            base_name, _ = os.path.splitext(file)
            out_name = base_name + ".spv"
            out_path = os.path.join(OUT_DIR, out_name)

            if os.path.exists(out_path):
                src_mtime = os.path.getmtime(shader_path)
                dst_mtime = os.path.getmtime(out_path)
                if src_mtime <= dst_mtime:
                    continue

            result = subprocess.run(
                ["glslangValidator", "-V", shader_path, "--target-env", "vulkan1.2", "-o", out_path],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                print(f"Compiled {shader_path} -> {out_path}")
            else:
                print(f"Failed to compile {shader_path}")
                print("stdout:", result.stdout)
                print("stderr:", result.stderr)