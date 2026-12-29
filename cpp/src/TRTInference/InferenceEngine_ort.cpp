// Modified by XVI Robotics from NVIDIA GR00T-WholeBodyControl (Apache-2.0).
#include "InferenceEngine.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

size_t element_size(DataType data_type) {
    switch (data_type) {
        case DataType::FLOAT: return sizeof(float);
        case DataType::HALF: return sizeof(uint16_t);
        case DataType::INT8: return sizeof(int8_t);
        case DataType::INT32: return sizeof(int32_t);
        case DataType::BOOL: return sizeof(bool);
        case DataType::UINT8: return sizeof(uint8_t);
        case DataType::INT64: return sizeof(int64_t);
        case DataType::UNKNOWN: break;
    }
    throw std::runtime_error("Unsupported ONNX Runtime tensor datatype");
}

size_t element_count(const std::vector<int64_t>& dims) {
    if (dims.empty()) {
        return 1;
    }

    size_t count = 1;
    for (int64_t dim : dims) {
        if (dim < 0) {
            throw std::runtime_error("Dynamic tensor dimension is unresolved");
        }
        count *= static_cast<size_t>(dim);
    }
    return count;
}

DataType to_data_type(ONNXTensorElementDataType data_type) {
    switch (data_type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return DataType::FLOAT;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return DataType::HALF;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return DataType::INT8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return DataType::INT32;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return DataType::BOOL;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return DataType::UINT8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return DataType::INT64;
        default: return DataType::UNKNOWN;
    }
}

template <typename T>
Ort::Value create_tensor_value(Ort::MemoryInfo& memory_info,
                               std::vector<uint8_t>& buffer,
                               const std::vector<int64_t>& dims) {
    return Ort::Value::CreateTensor<T>(
        memory_info,
        reinterpret_cast<T*>(buffer.data()),
        buffer.size() / sizeof(T),
        dims.data(),
        dims.size()
    );
}

Ort::Value create_input_tensor(Ort::MemoryInfo& memory_info,
                               std::vector<uint8_t>& buffer,
                               const std::vector<int64_t>& dims,
                               DataType data_type) {
    switch (data_type) {
        case DataType::FLOAT: return create_tensor_value<float>(memory_info, buffer, dims);
        case DataType::HALF: return create_tensor_value<uint16_t>(memory_info, buffer, dims);
        case DataType::INT8: return create_tensor_value<int8_t>(memory_info, buffer, dims);
        case DataType::INT32: return create_tensor_value<int32_t>(memory_info, buffer, dims);
        case DataType::BOOL: return create_tensor_value<bool>(memory_info, buffer, dims);
        case DataType::UINT8: return create_tensor_value<uint8_t>(memory_info, buffer, dims);
        case DataType::INT64: return create_tensor_value<int64_t>(memory_info, buffer, dims);
        case DataType::UNKNOWN: break;
    }

    throw std::runtime_error("Unsupported input tensor datatype");
}

const void* raw_tensor_data(const Ort::Value& value, DataType data_type) {
    switch (data_type) {
        case DataType::FLOAT: return value.GetTensorData<float>();
        case DataType::HALF: return value.GetTensorData<uint16_t>();
        case DataType::INT8: return value.GetTensorData<int8_t>();
        case DataType::INT32: return value.GetTensorData<int32_t>();
        case DataType::BOOL: return value.GetTensorData<bool>();
        case DataType::UINT8: return value.GetTensorData<uint8_t>();
        case DataType::INT64: return value.GetTensorData<int64_t>();
        case DataType::UNKNOWN: break;
    }

    throw std::runtime_error("Unsupported output tensor datatype");
}

}  // namespace

bool ConvertONNXToTRT(
    const Options&,
    const std::string& onnxModelPath,
    std::string& generatedTRTFile,
    const std::string,
    bool) {
    generatedTRTFile = onnxModelPath;
    return true;
}

class TRTInferenceEngine::Impl {
public:
    struct TensorBinding {
        std::string name;
        std::vector<int64_t> original_dims;
        std::vector<int64_t> resolved_dims;
        DataType data_type = DataType::UNKNOWN;
        std::vector<uint8_t> host_buffer;
    };

    Impl() : env(ORT_LOGGING_LEVEL_WARNING, "h2wbc_local_ort") {
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    }

    TensorBinding* find_input(const std::string& name) {
        auto it = input_index.find(name);
        if (it == input_index.end()) {
            return nullptr;
        }
        return &inputs[it->second];
    }

    const TensorBinding* find_input(const std::string& name) const {
        auto it = input_index.find(name);
        if (it == input_index.end()) {
            return nullptr;
        }
        return &inputs[it->second];
    }

    TensorBinding* find_output(const std::string& name) {
        auto it = output_index.find(name);
        if (it == output_index.end()) {
            return nullptr;
        }
        return &outputs[it->second];
    }

    const TensorBinding* find_output(const std::string& name) const {
        auto it = output_index.find(name);
        if (it == output_index.end()) {
            return nullptr;
        }
        return &outputs[it->second];
    }

    Ort::Env env;
    Ort::SessionOptions session_options;
    std::unique_ptr<Ort::Session> session;
    Ort::AllocatorWithDefaultOptions allocator;
    Options::AxisNames axis_names;

    std::vector<TensorBinding> inputs;
    std::vector<TensorBinding> outputs;
    std::unordered_map<std::string, size_t> input_index;
    std::unordered_map<std::string, size_t> output_index;
    std::vector<const char*> input_names;
    std::vector<const char*> output_names;
    std::vector<Ort::Value> last_outputs;
};

TRTInferenceEngine::TRTInferenceEngine() : m_impl(std::make_shared<Impl>()) {}

TRTInferenceEngine::~TRTInferenceEngine() = default;

bool TRTInferenceEngine::Initialize(const std::string& trtPath, int, const Options::AxisNames& axisNames) {
    try {
        m_impl->session = std::make_unique<Ort::Session>(m_impl->env, trtPath.c_str(), m_impl->session_options);
        m_impl->axis_names = axisNames;
        m_impl->inputs.clear();
        m_impl->outputs.clear();
        m_impl->input_index.clear();
        m_impl->output_index.clear();
        m_impl->input_names.clear();
        m_impl->output_names.clear();
        m_impl->last_outputs.clear();

        const size_t input_count = m_impl->session->GetInputCount();
        for (size_t i = 0; i < input_count; ++i) {
            auto name = m_impl->session->GetInputNameAllocated(i, m_impl->allocator);
            auto ort_type_info = m_impl->session->GetInputTypeInfo(i);
            auto type_info = ort_type_info.GetTensorTypeAndShapeInfo();

            Impl::TensorBinding binding;
            binding.name = name.get();
            binding.original_dims = type_info.GetShape();
            binding.resolved_dims = binding.original_dims;
            binding.data_type = to_data_type(type_info.GetElementType());
            if (binding.data_type == DataType::UNKNOWN) {
                std::cerr << "ORT backend input tensor '" << binding.name
                          << "' has unsupported element type enum "
                          << static_cast<int>(type_info.GetElementType()) << std::endl;
            }

            m_impl->input_index[binding.name] = m_impl->inputs.size();
            m_impl->inputs.push_back(std::move(binding));
        }

        const size_t output_count = m_impl->session->GetOutputCount();
        for (size_t i = 0; i < output_count; ++i) {
            auto name = m_impl->session->GetOutputNameAllocated(i, m_impl->allocator);
            auto ort_type_info = m_impl->session->GetOutputTypeInfo(i);
            auto type_info = ort_type_info.GetTensorTypeAndShapeInfo();

            Impl::TensorBinding binding;
            binding.name = name.get();
            binding.original_dims = type_info.GetShape();
            binding.resolved_dims = binding.original_dims;
            binding.data_type = to_data_type(type_info.GetElementType());
            if (binding.data_type == DataType::UNKNOWN) {
                std::cerr << "ORT backend output tensor '" << binding.name
                          << "' has unsupported element type enum "
                          << static_cast<int>(type_info.GetElementType()) << std::endl;
            }

            m_impl->output_index[binding.name] = m_impl->outputs.size();
            m_impl->outputs.push_back(std::move(binding));
        }

        for (auto& binding : m_impl->inputs) {
            m_impl->input_names.push_back(binding.name.c_str());
        }
        for (auto& binding : m_impl->outputs) {
            m_impl->output_names.push_back(binding.name.c_str());
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "ONNX Runtime backend initialization failed: " << e.what() << std::endl;
        return false;
    }
}

bool TRTInferenceEngine::InitInputs(const AxisSizes& axisSizes) {
    try {
        for (auto& binding : m_impl->inputs) {
            binding.resolved_dims = binding.original_dims;
            auto axis_name_it = m_impl->axis_names.find(binding.name);

            for (size_t i = 0; i < binding.resolved_dims.size(); ++i) {
                if (binding.resolved_dims[i] >= 0) {
                    continue;
                }

                int64_t replacement = 1;
                if (axis_name_it != m_impl->axis_names.end()) {
                    auto axis_it = axis_name_it->second.find(static_cast<int>(i));
                    if (axis_it != axis_name_it->second.end()) {
                        auto size_it = axisSizes.find(axis_it->second);
                        if (size_it != axisSizes.end()) {
                            replacement = size_it->second;
                        }
                    }
                }
                binding.resolved_dims[i] = replacement;
            }

            const size_t bytes = element_count(binding.resolved_dims) * element_size(binding.data_type);
            binding.host_buffer.assign(bytes, 0);
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "ONNX Runtime backend InitInputs failed: " << e.what() << std::endl;
        return false;
    }
}

void TRTInferenceEngine::Destroy() {
    if (!m_impl) {
        return;
    }

    m_impl->last_outputs.clear();
    m_impl->input_names.clear();
    m_impl->output_names.clear();
    m_impl->input_index.clear();
    m_impl->output_index.clear();
    m_impl->inputs.clear();
    m_impl->outputs.clear();
    m_impl->session.reset();
}

void TRTInferenceEngine::SetInputData(const std::string& name, const void* data, size_t byteCount) {
    auto* binding = m_impl->find_input(name);
    if (!binding) {
        throw std::runtime_error("Unknown input tensor: " + name);
    }

    if (binding->host_buffer.empty()) {
        throw std::runtime_error("Input tensor buffer is not initialized: " + name);
    }

    const size_t copy_size = std::min(byteCount, binding->host_buffer.size());
    std::memcpy(binding->host_buffer.data(), data, copy_size);
    if (copy_size < binding->host_buffer.size()) {
        std::memset(binding->host_buffer.data() + copy_size, 0, binding->host_buffer.size() - copy_size);
    }
}

void TRTInferenceEngine::GetOutputData(const std::string& name, void* data, size_t byteCount) {
    auto* binding = m_impl->find_output(name);
    if (!binding) {
        throw std::runtime_error("Unknown output tensor: " + name);
    }

    auto output_it = m_impl->output_index.find(name);
    if (output_it == m_impl->output_index.end() || output_it->second >= m_impl->last_outputs.size()) {
        throw std::runtime_error("Output tensor has no inference result yet: " + name);
    }

    const Ort::Value& output = m_impl->last_outputs[output_it->second];
    const size_t tensor_bytes = element_count(binding->resolved_dims) * element_size(binding->data_type);
    const size_t copy_size = std::min(byteCount, tensor_bytes);
    std::memcpy(data, raw_tensor_data(output, binding->data_type), copy_size);
}

void TRTInferenceEngine::SetInputDataAsync(const std::string& name, const void* data, size_t byteCount, cudaStream_t) {
    SetInputData(name, data, byteCount);
}

void TRTInferenceEngine::GetOutputDataAsync(const std::string& name, void* data, size_t byteCount, cudaStream_t) {
    GetOutputData(name, data, byteCount);
}

std::vector<std::string> TRTInferenceEngine::GetInputTensorNames() const {
    std::vector<std::string> names;
    names.reserve(m_impl->inputs.size());
    for (const auto& binding : m_impl->inputs) {
        names.push_back(binding.name);
    }
    return names;
}

std::vector<std::string> TRTInferenceEngine::GetOutputTensorNames() const {
    std::vector<std::string> names;
    names.reserve(m_impl->outputs.size());
    for (const auto& binding : m_impl->outputs) {
        names.push_back(binding.name);
    }
    return names;
}

bool TRTInferenceEngine::GetTensorShape(std::string name, std::vector<int64_t>& shape) const {
    if (const auto* input = m_impl->find_input(name)) {
        shape = input->resolved_dims;
        return true;
    }

    if (const auto* output = m_impl->find_output(name)) {
        shape = output->resolved_dims;
        return true;
    }

    return false;
}

DataType TRTInferenceEngine::GetTensorDataType(std::string name) const {
    if (const auto* input = m_impl->find_input(name)) {
        return input->data_type;
    }

    if (const auto* output = m_impl->find_output(name)) {
        return output->data_type;
    }

    return DataType::UNKNOWN;
}

bool TRTInferenceEngine::Enqueue(cudaStream_t) {
    if (!m_impl->session) {
        return false;
    }

    try {
        Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> input_tensors;
        input_tensors.reserve(m_impl->inputs.size());

        for (auto& binding : m_impl->inputs) {
            input_tensors.push_back(create_input_tensor(memory_info, binding.host_buffer, binding.resolved_dims, binding.data_type));
        }

        m_impl->last_outputs = m_impl->session->Run(
            Ort::RunOptions{nullptr},
            m_impl->input_names.data(),
            input_tensors.data(),
            input_tensors.size(),
            m_impl->output_names.data(),
            m_impl->output_names.size()
        );

        for (size_t i = 0; i < m_impl->outputs.size(); ++i) {
            auto shape_info = m_impl->last_outputs[i].GetTensorTypeAndShapeInfo();
            m_impl->outputs[i].resolved_dims = shape_info.GetShape();
            m_impl->outputs[i].data_type = to_data_type(shape_info.GetElementType());
        }

        return true;
    } catch (const std::exception& e) {
        std::cerr << "ONNX Runtime backend inference failed: " << e.what() << std::endl;
        return false;
    }
}
