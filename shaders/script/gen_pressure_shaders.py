import os

SHADER_DIR = "../glsl/registerSpill"
os.makedirs(SHADER_DIR, exist_ok=True)

# 我们将生成的变量数量列表
VAR_COUNTS = [16, 32, 48, 64, 80, 96, 128, 160, 192, 256]

TEMPLATE = """#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer Input {{ float data[]; }} inputBuf;
layout(set = 0, binding = 1) buffer Output {{ float data[]; }} outputBuf;

void main() {{
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= inputBuf.data.length()) return;
    
    float val = inputBuf.data[idx];
    
    // 1. 初始化 {count} 个寄存器变量
    {init_vars}

    // 2. 执行计算循环，强制保持变量活跃
    // 循环次数足够多以掩盖内存访问延迟，突出计算/寄存器瓶颈
    for (int i = 0; i < 100; ++i) {{
        {update_vars}
    }}

    // 3. 聚合结果写入输出，防止被优化掉
    float result = 0.0;
    {sum_vars}
    
    outputBuf.data[idx] = result;
}}
"""

def generate_shader(count):
    # 初始化代码: float r0 = val + 0.0; float r1 = val + 0.01; ...
    init_lines = []
    for i in range(count):
        init_lines.append(f"float r{i} = val + {i} * 0.0001;")
    
    # 更新代码: r0 = r0 + r1; r1 = r1 + r2; ... (简单的依赖链)
    # 为了增加压力，我们让每个变量都依赖于其他变量
    update_lines = []
    for i in range(count):
        next_idx = (i + 1) % count
        # 使用 fma 增加计算密度: r_i = r_i * 1.001 + r_{next}
        update_lines.append(f"r{i} = r{i} * 1.0001 + r{next_idx} * 0.0001;")

    # 求和代码
    sum_lines = []
    for i in range(count):
        sum_lines.append(f"result += r{i};")

    shader_content = TEMPLATE.format(
        count=count,
        init_vars="\n    ".join(init_lines),
        update_vars="\n        ".join(update_lines),
        sum_vars="\n    ".join(sum_lines)
    )

    # 命名为 pressure_{N}_fp32.comp 以匹配 Runtime 的加载规则
    filename = os.path.join(SHADER_DIR, f"pressure_{count}_fp32.comp")
    with open(filename, "w") as f:
        f.write(shader_content)
    print(f"Generated {filename}")

if __name__ == "__main__":
    for c in VAR_COUNTS:
        generate_shader(c)