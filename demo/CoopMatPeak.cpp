#include "Vk_Compute/Runtime.hpp"
#include "Vk_Compute/VkContext.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace vkcompute;

namespace {

constexpr uint32_t kValidationIterations = 1;
constexpr uint32_t kBenchmarkIterations = 256;
constexpr int kTimedRuns = 5;
const std::vector<uint32_t> kGroupCountSweep = {512, 1024, 2048, 4096, 8192};

struct TypeTuple {
    VkComponentTypeKHR aType;
    VkComponentTypeKHR bType;
    VkComponentTypeKHR cType;
    VkComponentTypeKHR resultType;

    bool operator<(const TypeTuple& other) const {
        return std::tie(aType, bType, cType, resultType) <
               std::tie(other.aType, other.bType, other.cType, other.resultType);
    }
};

struct CandidateResult {
    uint32_t groupCount{0};
    double gpuMs{0.0};
    double opsPerSecond{0.0};
};

struct ShaderDescriptor {
    std::string shaderName;
    Precision precision{Precision::FP32};
    TensorScalarType inputTensorType{TensorScalarType::Float32};
    TensorScalarType outputTensorType{TensorScalarType::Float32};
    bool floatingPoint{false};
    bool resultUnsigned{false};
};

struct BenchmarkResult {
    VkCooperativeMatrixPropertiesKHR property{};
    ShaderDescriptor shader;
    CandidateResult best{};
    bool passed{false};
    std::string errorMessage;
};

struct HostBuffer {
    TensorScalarType tensorType{TensorScalarType::Float32};
    std::vector<float> floats;
    std::vector<int8_t> int8Values;
    std::vector<int32_t> int32Values;
    std::vector<uint32_t> uint32Values;

    size_t elementCount() const {
        switch (tensorType) {
        case TensorScalarType::Float32:
            return floats.size();
        case TensorScalarType::Int8:
            return int8Values.size();
        case TensorScalarType::Int32:
            if (!uint32Values.empty()) {
                return uint32Values.size();
            }
            return int32Values.size();
        default:
            return 0;
        }
    }

    const void* data() const {
        switch (tensorType) {
        case TensorScalarType::Float32:
            return floats.data();
        case TensorScalarType::Int8:
            return int8Values.data();
        case TensorScalarType::Int32:
            if (!uint32Values.empty()) {
                return uint32Values.data();
            }
            return int32Values.data();
        default:
            return nullptr;
        }
    }

    void* mutableData() {
        switch (tensorType) {
        case TensorScalarType::Float32:
            return floats.data();
        case TensorScalarType::Int8:
            return int8Values.data();
        case TensorScalarType::Int32:
            if (!uint32Values.empty()) {
                return uint32Values.data();
            }
            return int32Values.data();
        default:
            return nullptr;
        }
    }

    size_t bytes() const {
        switch (tensorType) {
        case TensorScalarType::Float32:
            return floats.size() * sizeof(float);
        case TensorScalarType::Int8:
            return int8Values.size() * sizeof(int8_t);
        case TensorScalarType::Int32:
            if (!uint32Values.empty()) {
                return uint32Values.size() * sizeof(uint32_t);
            }
            return int32Values.size() * sizeof(int32_t);
        default:
            return 0;
        }
    }
};

std::string componentTypeToString(VkComponentTypeKHR type) {
    switch (type) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
        return "float16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
        return "float32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        return "float64";
    case VK_COMPONENT_TYPE_SINT8_KHR:
        return "sint8";
    case VK_COMPONENT_TYPE_SINT16_KHR:
        return "sint16";
    case VK_COMPONENT_TYPE_SINT32_KHR:
        return "sint32";
    case VK_COMPONENT_TYPE_SINT64_KHR:
        return "sint64";
    case VK_COMPONENT_TYPE_UINT8_KHR:
        return "uint8";
    case VK_COMPONENT_TYPE_UINT16_KHR:
        return "uint16";
    case VK_COMPONENT_TYPE_UINT32_KHR:
        return "uint32";
    case VK_COMPONENT_TYPE_UINT64_KHR:
        return "uint64";
    default:
        break;
    }

    std::ostringstream oss;
    oss << "Unknown(" << static_cast<int32_t>(type) << ")";
    return oss.str();
}

std::string apiVersionToString(uint32_t apiVersion) {
    std::ostringstream oss;
    oss << VK_API_VERSION_MAJOR(apiVersion) << "."
        << VK_API_VERSION_MINOR(apiVersion) << "."
        << VK_API_VERSION_PATCH(apiVersion);
    uint32_t variant = VK_API_VERSION_VARIANT(apiVersion);
    if (variant != 0) {
        oss << " (variant " << variant << ")";
    }
    return oss.str();
}

bool cooperativeMatrixPropertyLess(const VkCooperativeMatrixPropertiesKHR& lhs,
                                   const VkCooperativeMatrixPropertiesKHR& rhs) {
    return std::tie(lhs.AType,
                    lhs.BType,
                    lhs.CType,
                    lhs.ResultType,
                    lhs.saturatingAccumulation,
                    lhs.MSize,
                    lhs.NSize,
                    lhs.KSize) <
           std::tie(rhs.AType,
                    rhs.BType,
                    rhs.CType,
                    rhs.ResultType,
                    rhs.saturatingAccumulation,
                    rhs.MSize,
                    rhs.NSize,
                    rhs.KSize);
}

std::string propertyLabel(const VkCooperativeMatrixPropertiesKHR& property) {
    std::ostringstream oss;
    oss << "A=" << componentTypeToString(property.AType)
        << ", B=" << componentTypeToString(property.BType)
        << ", C=" << componentTypeToString(property.CType)
        << ", Result=" << componentTypeToString(property.ResultType)
        << ", MxNxK=" << property.MSize << "x" << property.NSize << "x" << property.KSize
        << ", Saturating=" << (property.saturatingAccumulation == VK_TRUE ? "Yes" : "No");
    return oss.str();
}

uint64_t outputElements(const VkCooperativeMatrixPropertiesKHR& property, uint32_t groupCount) {
    return static_cast<uint64_t>(property.MSize) *
           static_cast<uint64_t>(property.NSize) *
           static_cast<uint64_t>(groupCount);
}

double operationCount(const VkCooperativeMatrixPropertiesKHR& property,
                      uint32_t iterations,
                      uint32_t groupCount) {
    return 2.0 *
           static_cast<double>(property.MSize) *
           static_cast<double>(property.NSize) *
           static_cast<double>(property.KSize) *
           static_cast<double>(iterations) *
           static_cast<double>(groupCount);
}

std::string unitForProperty(const VkCooperativeMatrixPropertiesKHR& property) {
    switch (property.AType) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        return "TFLOPS";
    default:
        return "TOPS";
    }
}

double scaledOps(double opsPerSecond) {
    return opsPerSecond / 1.0e12;
}

HostBuffer makeInputBuffer(VkComponentTypeKHR componentType, size_t count) {
    HostBuffer buffer;
    switch (componentType) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        buffer.tensorType = TensorScalarType::Float32;
        buffer.floats.assign(count, 1.0f);
        return buffer;
    case VK_COMPONENT_TYPE_SINT8_KHR:
    case VK_COMPONENT_TYPE_UINT8_KHR:
        buffer.tensorType = TensorScalarType::Int8;
        buffer.int8Values.assign(count, static_cast<int8_t>(1));
        return buffer;
    default:
        throw std::runtime_error("Unsupported input component type: " + componentTypeToString(componentType));
    }
}

HostBuffer makeOutputHostBuffer(const VkCooperativeMatrixPropertiesKHR& property, size_t count) {
    HostBuffer buffer;
    switch (property.ResultType) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        buffer.tensorType = TensorScalarType::Float32;
        buffer.floats.assign(count, 0.0f);
        return buffer;
    case VK_COMPONENT_TYPE_SINT32_KHR:
        buffer.tensorType = TensorScalarType::Int32;
        buffer.int32Values.assign(count, 0);
        return buffer;
    case VK_COMPONENT_TYPE_UINT32_KHR:
        buffer.tensorType = TensorScalarType::Int32;
        buffer.uint32Values.assign(count, 0u);
        return buffer;
    default:
        throw std::runtime_error("Unsupported result component type: " + componentTypeToString(property.ResultType));
    }
}

ShaderDescriptor describeShader(const VkCooperativeMatrixPropertiesKHR& property) {
    ShaderDescriptor descriptor;
    const std::string dims = "_m" + std::to_string(property.MSize) +
                             "n" + std::to_string(property.NSize) +
                             "k" + std::to_string(property.KSize);

    if (property.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        property.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        property.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        property.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        property.saturatingAccumulation == VK_FALSE) {
        descriptor.shaderName = "coop_peak_f16f16f16f16" + dims;
        descriptor.precision = Precision::FP16;
        descriptor.inputTensorType = TensorScalarType::Float32;
        descriptor.outputTensorType = TensorScalarType::Float32;
        descriptor.floatingPoint = true;
        descriptor.resultUnsigned = false;
        return descriptor;
    }

    if (property.AType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        property.BType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        property.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        property.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
        property.saturatingAccumulation == VK_FALSE) {
        descriptor.shaderName = "coop_peak_f32f32f32f32" + dims;
        descriptor.precision = Precision::FP32;
        descriptor.inputTensorType = TensorScalarType::Float32;
        descriptor.outputTensorType = TensorScalarType::Float32;
        descriptor.floatingPoint = true;
        descriptor.resultUnsigned = false;
        return descriptor;
    }

    if (property.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
        property.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
        property.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
        property.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
        property.saturatingAccumulation == VK_FALSE) {
        descriptor.shaderName = "coop_peak_s8s8s32s32" + dims;
        descriptor.precision = Precision::FP32;
        descriptor.inputTensorType = TensorScalarType::Int8;
        descriptor.outputTensorType = TensorScalarType::Int32;
        descriptor.floatingPoint = false;
        descriptor.resultUnsigned = false;
        return descriptor;
    }

    if (property.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
        property.BType == VK_COMPONENT_TYPE_UINT8_KHR &&
        property.CType == VK_COMPONENT_TYPE_UINT32_KHR &&
        property.ResultType == VK_COMPONENT_TYPE_UINT32_KHR &&
        property.saturatingAccumulation == VK_TRUE) {
        descriptor.shaderName = "coop_peak_s8u8u32u32_sat" + dims;
        descriptor.precision = Precision::FP32;
        descriptor.inputTensorType = TensorScalarType::Int8;
        descriptor.outputTensorType = TensorScalarType::Int32;
        descriptor.floatingPoint = false;
        descriptor.resultUnsigned = true;
        return descriptor;
    }

    if (property.AType == VK_COMPONENT_TYPE_UINT8_KHR &&
        property.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
        property.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
        property.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
        property.saturatingAccumulation == VK_TRUE) {
        descriptor.shaderName = "coop_peak_u8s8s32s32_sat" + dims;
        descriptor.precision = Precision::FP32;
        descriptor.inputTensorType = TensorScalarType::Int8;
        descriptor.outputTensorType = TensorScalarType::Int32;
        descriptor.floatingPoint = false;
        descriptor.resultUnsigned = false;
        return descriptor;
    }

    if (property.AType == VK_COMPONENT_TYPE_UINT8_KHR &&
        property.BType == VK_COMPONENT_TYPE_UINT8_KHR &&
        property.CType == VK_COMPONENT_TYPE_UINT32_KHR &&
        property.ResultType == VK_COMPONENT_TYPE_UINT32_KHR &&
        property.saturatingAccumulation == VK_FALSE) {
        descriptor.shaderName = "coop_peak_u8u8u32u32" + dims;
        descriptor.precision = Precision::FP32;
        descriptor.inputTensorType = TensorScalarType::Int8;
        descriptor.outputTensorType = TensorScalarType::Int32;
        descriptor.floatingPoint = false;
        descriptor.resultUnsigned = true;
        return descriptor;
    }

    throw std::runtime_error("No benchmark shader for property: " + propertyLabel(property));
}

std::vector<uint8_t> makePushConstants(uint32_t iterations) {
    std::vector<uint8_t> pushConstants(sizeof(uint32_t));
    std::memcpy(pushConstants.data(), &iterations, sizeof(uint32_t));
    return pushConstants;
}

void validateProperty(const VkContext& ctx,
                      const VkCooperativeMatrixPropertiesKHR& property,
                      const ShaderDescriptor& shader,
                      const HostBuffer& inputA,
                      const HostBuffer& inputB) {
    Runtime runtime(ctx);
    runtime.setPrecision(shader.precision);

    const uint32_t aCount = property.MSize * property.KSize;
    const uint32_t bCount = property.KSize * property.NSize;
    const uint32_t cCount = property.MSize * property.NSize;

    TensorSpec specA{"A", shader.inputTensorType, {aCount}, TensorUsage::Input};
    TensorSpec specB{"B", shader.inputTensorType, {bCount}, TensorUsage::Input};
    TensorSpec specC{"C", shader.outputTensorType, {cCount}, TensorUsage::Output};

    Tensor* tensorA = runtime.createTensor(specA);
    Tensor* tensorB = runtime.createTensor(specB);
    Tensor* tensorC = runtime.createTensor(specC);

    ComputeOpSpec opSpec{
        "coop_peak_validate",
        "shaders/spv",
        shader.shaderName,
        {tensorA, tensorB},
        {tensorC},
        {1, 1, 1},
        makePushConstants(kValidationIterations),
        {ctx.getSubgroupSize(), 1, 1}
    };

    ComputeOp* op = runtime.createOp(opSpec);

    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    runtime.loadInput(*tensorA, inputA.data(), inputA.bytes());
    runtime.loadInput(*tensorB, inputB.data(), inputB.bytes());
    runtime.inference();

    const double expected = static_cast<double>(property.KSize) * static_cast<double>(kValidationIterations);
    HostBuffer output = makeOutputHostBuffer(property, cCount);
    runtime.loadOutput(*tensorC, output.mutableData(), output.bytes());

    if (shader.floatingPoint) {
        const float tolerance = shader.precision == Precision::FP16 ? 1.0e-2f : 1.0e-5f;
        for (float value : output.floats) {
            if (std::fabs(value - static_cast<float>(expected)) > tolerance) {
                std::ostringstream oss;
                oss << "Validation failed: expected " << expected << ", got " << value;
                throw std::runtime_error(oss.str());
            }
        }
        return;
    }

    if (shader.resultUnsigned) {
        for (uint32_t value : output.uint32Values) {
            if (value != static_cast<uint32_t>(expected)) {
                std::ostringstream oss;
                oss << "Validation failed: expected " << static_cast<uint32_t>(expected) << ", got " << value;
                throw std::runtime_error(oss.str());
            }
        }
        return;
    }

    for (int32_t value : output.int32Values) {
        if (value != static_cast<int32_t>(expected)) {
            std::ostringstream oss;
            oss << "Validation failed: expected " << static_cast<int32_t>(expected) << ", got " << value;
            throw std::runtime_error(oss.str());
        }
    }
}

CandidateResult benchmarkCandidate(const VkContext& ctx,
                                   const VkCooperativeMatrixPropertiesKHR& property,
                                   const ShaderDescriptor& shader,
                                   const HostBuffer& inputA,
                                   const HostBuffer& inputB,
                                   uint32_t groupCount) {
    Runtime runtime(ctx);
    runtime.enableTimeProfile(true);
    runtime.setPrecision(shader.precision);

    const uint32_t aCount = property.MSize * property.KSize;
    const uint32_t bCount = property.KSize * property.NSize;
    const uint32_t cCount = static_cast<uint32_t>(outputElements(property, groupCount));

    TensorSpec specA{"A", shader.inputTensorType, {aCount}, TensorUsage::Input};
    TensorSpec specB{"B", shader.inputTensorType, {bCount}, TensorUsage::Input};
    TensorSpec specC{"C", shader.outputTensorType, {cCount}, TensorUsage::Inter};

    Tensor* tensorA = runtime.createTensor(specA);
    Tensor* tensorB = runtime.createTensor(specB);
    Tensor* tensorC = runtime.createTensor(specC);

    ComputeOpSpec opSpec{
        "coop_peak",
        "shaders/spv",
        shader.shaderName,
        {tensorA, tensorB},
        {tensorC},
        {groupCount, 1, 1},
        makePushConstants(kBenchmarkIterations),
        {ctx.getSubgroupSize(), 1, 1}
    };

    ComputeOp* op = runtime.createOp(opSpec);

    runtime.beginRecord();
    runtime.enqueue(op);
    runtime.endRecord();

    runtime.loadInput(*tensorA, inputA.data(), inputA.bytes());
    runtime.loadInput(*tensorB, inputB.data(), inputB.bytes());

    runtime.inference();

    double bestMs = std::numeric_limits<double>::infinity();
    for (int run = 0; run < kTimedRuns; ++run) {
        runtime.inference();
        auto stats = runtime.getPerfStats();
        if (stats.empty()) {
            throw std::runtime_error("No GPU timestamp stats available.");
        }
        bestMs = std::min(bestMs, stats.front().durationMs);
    }

    if (!std::isfinite(bestMs) || bestMs <= 0.0) {
        throw std::runtime_error("Invalid GPU timing result.");
    }

    CandidateResult result;
    result.groupCount = groupCount;
    result.gpuMs = bestMs;
    result.opsPerSecond = operationCount(property, kBenchmarkIterations, groupCount) / (bestMs / 1000.0);
    return result;
}

} // namespace

int main() {
    try {
        VkContext ctx(false);

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(ctx.physicalDevice(), &properties);

        std::cout << "=== Cooperative Matrix Peak Benchmark ===" << std::endl;
        std::cout << "Device: " << properties.deviceName << std::endl;
        std::cout << "API Version: " << apiVersionToString(properties.apiVersion) << std::endl;
        std::cout << "Driver Version: " << properties.driverVersion << std::endl;
        std::cout << "Subgroup size: " << ctx.getSubgroupSize() << std::endl;
        std::cout << "CoopMat support: " << (ctx.supportsCoopMat() ? "Yes" : "No") << std::endl;
        std::cout << std::endl;

        if (!ctx.supportsCoopMat()) {
            std::cout << "Cooperative Matrix not supported on this device." << std::endl;
            return 0;
        }

        std::vector<VkCooperativeMatrixPropertiesKHR> propertiesList = ctx.cooperativeMatrixProperties();
        propertiesList.erase(
            std::remove_if(
                propertiesList.begin(),
                propertiesList.end(),
                [](const VkCooperativeMatrixPropertiesKHR& property) {
                    return property.scope != VK_SCOPE_SUBGROUP_KHR;
                }),
            propertiesList.end());
        std::sort(propertiesList.begin(), propertiesList.end(), cooperativeMatrixPropertyLess);

        std::vector<BenchmarkResult> results;
        results.reserve(propertiesList.size());

        std::cout << "Benchmarking " << propertiesList.size() << " cooperative matrix properties." << std::endl;
        std::cout << std::endl;

        for (size_t index = 0; index < propertiesList.size(); ++index) {
            const auto& property = propertiesList[index];
            BenchmarkResult result;
            result.property = property;

            try {
                result.shader = describeShader(property);
                HostBuffer inputA = makeInputBuffer(property.AType, static_cast<size_t>(property.MSize) * property.KSize);
                HostBuffer inputB = makeInputBuffer(property.BType, static_cast<size_t>(property.KSize) * property.NSize);

                validateProperty(ctx, property, result.shader, inputA, inputB);

                CandidateResult bestCandidate;
                bool hasCandidate = false;
                std::string lastCandidateError;
                for (uint32_t groupCount : kGroupCountSweep) {
                    try {
                        CandidateResult candidate = benchmarkCandidate(
                            ctx,
                            property,
                            result.shader,
                            inputA,
                            inputB,
                            groupCount);
                        if (!hasCandidate || candidate.opsPerSecond > bestCandidate.opsPerSecond) {
                            bestCandidate = candidate;
                            hasCandidate = true;
                        }
                    } catch (const std::exception& e) {
                        lastCandidateError = e.what();
                    }
                }

                if (!hasCandidate) {
                    throw std::runtime_error(
                        lastCandidateError.empty() ? "All groupCount candidates failed." : lastCandidateError);
                }

                result.best = bestCandidate;
                result.passed = true;
                std::cout << "[" << index << "] "
                          << propertyLabel(property)
                          << ", BestGroups=" << result.best.groupCount
                          << ", Time=" << std::fixed << std::setprecision(4) << result.best.gpuMs << " ms"
                          << ", Throughput=" << std::setprecision(2)
                          << scaledOps(result.best.opsPerSecond) << " " << unitForProperty(property)
                          << std::endl;
            } catch (const std::exception& e) {
                result.errorMessage = e.what();
                std::cout << "[" << index << "] "
                          << propertyLabel(property)
                          << " - FAILED: " << result.errorMessage
                          << std::endl;
            }

            results.push_back(result);
        }

        std::cout << std::endl;
        std::cout << "=== Best By Type Tuple ===" << std::endl;

        std::map<TypeTuple, BenchmarkResult> bestByType;
        for (const auto& result : results) {
            if (!result.passed) {
                continue;
            }
            TypeTuple typeTuple{
                result.property.AType,
                result.property.BType,
                result.property.CType,
                result.property.ResultType,
            };
            auto it = bestByType.find(typeTuple);
            if (it == bestByType.end() || result.best.opsPerSecond > it->second.best.opsPerSecond) {
                bestByType[typeTuple] = result;
            }
        }

        for (const auto& [typeTuple, result] : bestByType) {
            (void)typeTuple;
            std::cout << "  "
                      << propertyLabel(result.property)
                      << ", BestGroups=" << result.best.groupCount
                      << ", Time=" << std::fixed << std::setprecision(4) << result.best.gpuMs << " ms"
                      << ", Throughput=" << std::setprecision(2)
                      << scaledOps(result.best.opsPerSecond) << " " << unitForProperty(result.property)
                      << std::endl;
        }

        size_t failureCount = 0;
        for (const auto& result : results) {
            if (!result.passed) {
                ++failureCount;
            }
        }

        std::cout << std::endl;
        std::cout << "Completed with " << failureCount << " failures." << std::endl;
        return failureCount == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}
