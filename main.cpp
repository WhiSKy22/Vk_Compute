#include "VulkanComputeSetup.h"
#include <iostream>
#include <stdexcept>

std::vector<float> multiply_matrices_cpu(const std::vector<float>& a, const std::vector<float>& b, int M, int K, int N) {
    std::vector<float> c(M * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int l = 0; l < K; ++l) {
                sum += a[i * K + l] * b[l * N + j];
            }
            c[i * N + j] = sum;
        }
    }
    return c;
}

int main() {
    // 定义矩阵维度
    const int M = 8;
    const int K = 8;
    const int N = 8;

    // 初始化随机数种子
    srand(static_cast<unsigned int>(time(nullptr)));

    // 创建并填充输入矩阵
    std::cout << "Preparing input data on CPU..." << std::endl;
    std::vector<float> matrixA(M * K);
    std::vector<float> matrixB(K * N);
    for(float& val : matrixA) val = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    for(float& val : matrixB) val = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);

    // 在 CPU 上计算期望结果
    std::cout << "Calculating expected result on CPU..." << std::endl;
    auto expectedC = multiply_matrices_cpu(matrixA, matrixB, M, K, N);
    std::cout << "CPU calculation finished." << std::endl;

    VulkanComputeSetup app(M, K, N);
    try {
        app.init();
        app.prepareForCompute(matrixA, matrixB);
        // app.run();
        // app.verifyResults(expectedC);
        // app.demoNoBarrier(expectedC);
        // app.demoWithBarrier(expectedC); 
        // 对照：加上 barrier 后正确
        // app.demoWithBarrier(expectedC);
        app.demoTransferNoBarrier(); 
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        app.cleanup();
        return EXIT_FAILURE;
    }

    app.cleanup();
    return EXIT_SUCCESS;
}
