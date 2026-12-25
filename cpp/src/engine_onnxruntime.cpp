// ONNX Runtime execution backend for the LOFOP C++ SDK.
//
// Execution is delegated, not reimplemented. ONNX Runtime is a mature,
// heavily optimised graph executor maintained by people who do nothing else;
// writing convolution kernels to compete with it would cost years and lose.
// This file is therefore thin by design -- it adapts LOFOP's Engine interface
// to an Ort::Session and nothing more.
//
// The whole backend is behind LOFOP_WITH_ONNXRUNTIME. Without it the SDK still
// builds, links, and passes its tests with any C++17 compiler; only the
// "load a .onnx by path" constructor is unavailable, and it says so clearly.

#include <string>
#include <vector>

#include "lofop/lofop.hpp"

#ifdef LOFOP_WITH_ONNXRUNTIME

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace lofop {
namespace {

class OnnxRuntimeEngine : public Engine {
public:
    OnnxRuntimeEngine(const std::string& model_path, int image_size)
        : env_(ORT_LOGGING_LEVEL_WARNING, "lofop"), session_(nullptr) {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        try {
#ifdef _WIN32
            const std::wstring wide(model_path.begin(), model_path.end());
            session_ = Ort::Session(env_, wide.c_str(), session_options);
#else
            session_ = Ort::Session(env_, model_path.c_str(), session_options);
#endif
        } catch (const Ort::Exception& exc) {
            throw Error("Cannot load ONNX model '" + model_path + "': " + exc.what());
        }
        if (session_.GetOutputCount() < 2) {
            throw Error("Model does not expose LOFOP's (boxes, scores) outputs: " +
                        model_path + ". An OCR export runs with LOFOP(\"" + model_path +
                        "\") in Python.");
        }

        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_.GetInputNameAllocated(0, allocator).get();
        for (std::size_t i = 0; i < 2; ++i) {
            output_names_.push_back(session_.GetOutputNameAllocated(i, allocator).get());
        }
        output_format_ = read_metadata("output_format");
        output_format_.erase(std::remove(output_format_.begin(), output_format_.end(), '"'),
                             output_format_.end());
        if (output_format_.empty()) {
            output_format_ = "dense";
        }
        // Refuse graphs this SDK would decode wrongly (A30): RT-DETR and
        // RF-DETR exports declare output_format "query" like LF-DETR, but
        // stretch their input and return normalized cxcywh boxes.
        const std::string reason = unsupported_contract(parse_model_contract(
            read_metadata("preprocess"), read_metadata("box_format"),
            read_metadata("box_units"), read_metadata("score_kind")));
        if (!reason.empty()) {
            throw Error("Cannot run '" + model_path + "' with the LOFOP C++ SDK: " + reason +
                        ". Use lofop.runtime.Detector or LOFOP(\"" + model_path +
                        "\") in Python, which read this model's full contract.");
        }
        class_names_ = parse_json_string_list(read_metadata("class_names"));
        nms_iou_ = parse_json_fraction(read_metadata("nms_iou"));
        const int cap = parse_json_positive_int(read_metadata("max_detections"));
        max_detections_ = cap > 0 ? cap : -1;
        input_size_ = image_size > 0 ? image_size : infer_input_size();
    }

    DenseOutput run(const float* nchw, std::size_t length) override {
        const std::array<int64_t, 4> shape{1, 3, input_size_, input_size_};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input = Ort::Value::CreateTensor<float>(
            memory, const_cast<float*>(nchw), length, shape.data(), shape.size());

        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_names_[0].c_str(), output_names_[1].c_str()};
        try {
            const std::vector<Ort::Value> outputs = session_.Run(
                Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 2);
            const Table boxes = read_table(outputs[0], "boxes");
            const Table scores = read_table(outputs[1], "scores");
            if (boxes.columns != 4 || scores.rows != boxes.rows) {
                throw Error("Model outputs do not fit together: boxes " +
                            describe(boxes) + ", scores " + describe(scores) +
                            "; expected (N, 4) and (N, classes)");
            }
            DenseOutput dense;
            dense.num_candidates = boxes.rows;
            dense.num_classes = scores.columns;
            dense.boxes.assign(boxes.data, boxes.data + boxes.count);
            dense.scores.assign(scores.data, scores.data + scores.count);
            return dense;
        } catch (const Ort::Exception& exc) {
            throw Error(std::string("Inference failed: ") + exc.what());
        }
    }

    int input_size() const override { return input_size_; }

    std::string backend() const override { return "onnxruntime"; }

    std::string output_format() const override { return output_format_; }

    std::vector<std::string> class_names() const override { return class_names_; }

    float nms_iou() const override { return nms_iou_; }

    int max_detections() const override { return max_detections_; }

private:
    // One output tensor seen as rows * columns, pointing into the Ort::Value.
    struct Table {
        const float* data = nullptr;
        std::size_t count = 0;
        int rows = 0;
        int columns = 0;
    };

    static std::string describe(const Table& table) {
        return "(" + std::to_string(table.rows) + ", " + std::to_string(table.columns) + ")";
    }

    // The shapes and types come from the model file, so nothing about them is
    // taken on trust: reading a (1, N, C) tensor of any other type or layout
    // would run past the end of its buffer.
    static Table read_table(const Ort::Value& value, const std::string& name) {
        if (!value.IsTensor()) {
            throw Error("Model output '" + name + "' is not a tensor");
        }
        const auto info = value.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw Error("Model output '" + name + "' is not float32");
        }
        const std::vector<int64_t> shape = info.GetShape();
        const bool batched = shape.size() == 3 && shape[0] == 1;
        if (!batched && shape.size() != 2) {
            throw Error("Model output '" + name + "' has an unsupported shape; expected "
                        "(1, N, C) or (N, C)");
        }
        const int64_t rows = shape[shape.size() - 2];
        const int64_t columns = shape[shape.size() - 1];
        constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
        if (rows < 0 || columns < 0 || rows > kMax || columns > kMax) {
            throw Error("Model output '" + name + "' has an unsupported size");
        }
        Table table;
        table.data = value.GetTensorData<float>();
        table.count = info.GetElementCount();
        table.rows = static_cast<int>(rows);
        table.columns = static_cast<int>(columns);
        return table;
    }

    // Same precedence as lofop.runtime.Detector: a fixed-shape graph's own
    // side length, else the lofop.image_size metadata the exporter stores for
    // dynamic-shape graphs, else LOFOP's documented default of 640.
    int infer_input_size() const {
        const auto shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() == 4 && shape[2] > 0) {
            // Saturated, so an absurd size stays one and Detector refuses it.
            return static_cast<int>(
                std::min<int64_t>(shape[2], std::numeric_limits<int>::max()));
        }
        const int stored = parse_json_positive_int(read_metadata("image_size"));
        return stored > 0 ? stored : 640;
    }

    // The raw (JSON-encoded) value of the lofop.<key> metadata entry the
    // Python exporter writes; empty when the file has none.
    std::string read_metadata(const char* key) const {
        Ort::AllocatorWithDefaultOptions allocator;
        try {
            const Ort::ModelMetadata metadata = session_.GetModelMetadata();
            const auto value = metadata.LookupCustomMetadataMapAllocated(
                (std::string("lofop.") + key).c_str(), allocator);
            return value ? std::string(value.get()) : std::string();
        } catch (const Ort::Exception&) {
            return std::string();
        }
    }

    Ort::Env env_;
    Ort::Session session_;
    std::string input_name_;
    std::vector<std::string> output_names_;
    int input_size_ = 640;
    std::string output_format_ = "dense";
    std::vector<std::string> class_names_;
    float nms_iou_ = -1.0f;
    int max_detections_ = -1;
};

}  // namespace

std::unique_ptr<Engine> make_onnxruntime_engine(const std::string& model_path, int image_size) {
    return std::unique_ptr<Engine>(new OnnxRuntimeEngine(model_path, image_size));
}

bool has_onnxruntime() { return true; }

}  // namespace lofop

#else  // LOFOP_WITH_ONNXRUNTIME

namespace lofop {

std::unique_ptr<Engine> make_onnxruntime_engine(const std::string& model_path, int) {
    throw Error(
        "This LOFOP build has no ONNX Runtime backend, so '" + model_path +
        "' cannot be loaded by path. Rebuild with -DLOFOP_WITH_ONNXRUNTIME=ON, "
        "or construct Detector with your own Engine implementation.");
}

bool has_onnxruntime() { return false; }

}  // namespace lofop

#endif  // LOFOP_WITH_ONNXRUNTIME
