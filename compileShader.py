import os
import subprocess

SHADER_DIR = "/Users/whisky/Development/Vulkan_from_scratch/VK_Demo/shaders/glsl"
OUT_DIR = "/Users/whisky/Development/Vulkan_from_scratch/VK_Demo/shaders/spv"
SHADER_EXTS = (".vert", ".frag", ".comp")  # 可根据需要添加扩展名

os.makedirs(OUT_DIR, exist_ok=True)

for root, _, files in os.walk(SHADER_DIR):
    for file in files:
        if file.endswith(SHADER_EXTS):
            shader_path = os.path.join(root, file)
            base_name, _ = os.path.splitext(file)
            out_name = base_name + ".spv"
            out_path = os.path.join(OUT_DIR, out_name)
            result = subprocess.run(
                ["glslangValidator", "-V", shader_path, "-o", out_path],
                capture_output=True, text=True
            )
            if result.returncode == 0:
                print(f"Compiled {shader_path} -> {out_path}")
            else:
                print(f"Failed to compile {shader_path}")
                print("stdout:", result.stdout)
                print("stderr:", result.stderr)