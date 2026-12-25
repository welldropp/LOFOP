// The LOFOP C++ inference pipeline: preprocess, run, decode, suppress (dense
// models only), map back.
//
// Every numerical step here calls a kernel that already existed and is already
// tested: lofop_letterbox and lofop_unletterbox_boxes from csrc/preprocess.cpp,
// lofop_decode_dense, lofop_nms, and lofop_soft_nms from csrc/box_ops.cpp.
// Python's lofop.runtime.Detector calls the same four functions through
// ctypes, which is why the two runtimes agree on a shared model rather than
// merely intending to.

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "lofop/lofop.hpp"

// The native kernels, declared rather than re-included: box_ops.cpp and
// preprocess.cpp are compiled into this library and expose a plain C ABI.
extern "C" {
int32_t lofop_letterbox(const uint8_t* src, int32_t sw, int32_t sh, int32_t channels,
                        int32_t size, float pad_value, float* dst, float* meta);
int32_t lofop_unletterbox_boxes(const float* boxes, int32_t n, const float* meta,
                                int32_t width, int32_t height, float* out);
int32_t lofop_decode_dense(const float* scores, int32_t n, int32_t num_classes, float threshold,
                           int32_t* index_out, int32_t* label_out, float* score_out);
int32_t lofop_nms(const float* boxes, const float* scores, int32_t n, float iou_threshold,
                  int32_t max_keep, int32_t* keep_out);
int32_t lofop_soft_nms(const float* boxes, const float* scores, int32_t n, float iou_threshold,
                       float sigma, float score_threshold, int32_t method, int32_t max_keep,
                       int32_t* keep_out, float* score_out);
}

namespace lofop {
namespace {

// Used when neither the caller nor the model states a value; the defaults of
// lofop.runtime.Detector.
constexpr float kDefaultNmsIou = 0.6f;
constexpr int kDefaultMaxDetections = 300;

// The input side comes from the model file. Past this one, a damaged file asks
// for gigabytes, and size * size stops fitting the kernels' 32-bit indices.
constexpr int kMaxInputSize = 16384;

// Class-aware suppression is expressed by moving each class into its own band
// of coordinates, so a class-blind kernel never compares across classes. The
// band layout must match lofop.ops.class_offset_boxes exactly, or the two
// runtimes would suppress differently:
//
//   lo, hi = min and max over every coordinate of every candidate box
//   stride = hi - lo + 1
//   rank   = position of the box's class among the sorted distinct classes
//   out    = float(coordinate - lo + rank * stride), computed in double
//
// Bands sized to the data keep shifted values near classes_present * extent.
// A fixed large offset would not: float32 spacing near 1e7 * class_id grows to
// tens of pixels and silently breaks suppression for high class ids.
std::vector<float> shift_by_class(const std::vector<float>& boxes,
                                  const std::vector<int32_t>& labels) {
    std::vector<float> shifted(boxes.size());
    if (boxes.empty()) {
        return shifted;
    }
    const auto [lo_it, hi_it] = std::minmax_element(boxes.begin(), boxes.end());
    const double lo = static_cast<double>(*lo_it);
    const double stride = static_cast<double>(*hi_it) - lo + 1.0;

    std::vector<int32_t> distinct(labels);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());

    for (std::size_t i = 0; i < labels.size(); ++i) {
        const auto rank = std::lower_bound(distinct.begin(), distinct.end(), labels[i]) -
                          distinct.begin();
        const double band = static_cast<double>(rank) * stride;
        for (int c = 0; c < 4; ++c) {
            // Same operation order as the Python paths: (v - lo) + band.
            shifted[i * 4 + c] =
                static_cast<float>((static_cast<double>(boxes[i * 4 + c]) - lo) + band);
        }
    }
    return shifted;
}

}  // namespace

Detector::Detector(const std::string& model_path, Options options)
    : engine_(make_onnxruntime_engine(model_path, options.image_size)),
      options_(std::move(options)),
      model_class_names_(engine_->class_names()) {}

Detector::Detector(std::unique_ptr<Engine> engine, Options options)
    : engine_(std::move(engine)), options_(std::move(options)) {
    if (!engine_) {
        throw Error("Detector received a null engine");
    }
    model_class_names_ = engine_->class_names();
}

bool Detector::nms_free() const {
    if (options_.decoding != Decoding::Auto) {
        return options_.decoding == Decoding::NmsFree;
    }
    return engine_->output_format() == "query";
}

float Detector::nms_iou() const {
    if (options_.nms_iou >= 0.0f) {
        return options_.nms_iou;
    }
    const float stored = engine_->nms_iou();
    return stored >= 0.0f ? stored : kDefaultNmsIou;
}

int Detector::max_detections() const {
    if (options_.max_detections >= 0) {
        return options_.max_detections;
    }
    const int stored = engine_->max_detections();
    return stored >= 0 ? stored : kDefaultMaxDetections;
}

const std::vector<std::string>& Detector::class_names() const {
    return options_.class_names.empty() ? model_class_names_ : options_.class_names;
}

std::string Detector::class_name(int label) const {
    const std::vector<std::string>& names = class_names();
    if (label >= 0 && static_cast<std::size_t>(label) < names.size()) {
        return names[static_cast<std::size_t>(label)];
    }
    return "class_" + std::to_string(label);
}

std::vector<Detection> Detector::predict(const std::string& image_path) const {
    return predict(Image::load(image_path));
}

std::vector<Detection> Detector::predict(const Image& image) const {
    if (image.empty()) {
        throw Error("Detector::predict received an empty image");
    }
    const int size = engine_->input_size();
    if (size <= 0) {
        throw Error("Engine reported a non-positive input size");
    }
    if (size > kMaxInputSize) {
        throw Error("Engine reported an input size of " + std::to_string(size) +
                    "; the largest supported is " + std::to_string(kMaxInputSize));
    }

    // 1. Preprocess: aspect-preserving resize into a CHW float tensor.
    std::vector<float> tensor(static_cast<std::size_t>(size) * size * 3);
    float meta[3] = {0.0f, 0.0f, 0.0f};
    if (lofop_letterbox(image.pixels().data(), image.width(), image.height(), image.channels(),
                        size, options_.pad_value, tensor.data(), meta) != 0) {
        throw Error("Preprocessing failed for the supplied image");
    }

    // 2. Execute the graph.
    const DenseOutput dense = engine_->run(tensor.data(), tensor.size());
    if (dense.num_candidates <= 0 || dense.num_classes <= 0) {
        return {};
    }

    // The kernels below trust these counts, whichever Engine reported them.
    const std::size_t rows = static_cast<std::size_t>(dense.num_candidates);
    if (dense.boxes.size() / 4 < rows ||
        dense.scores.size() / static_cast<std::size_t>(dense.num_classes) < rows) {
        throw Error("Engine returned fewer values than its " + std::to_string(rows) +
                    " candidates and " + std::to_string(dense.num_classes) +
                    " classes need (" + std::to_string(dense.boxes.size()) + " for boxes, " +
                    std::to_string(dense.scores.size()) + " for scores)");
    }

    // 3. Dense decode: best class per candidate, thresholded.
    const int32_t n = dense.num_candidates;
    std::vector<int32_t> indices(static_cast<std::size_t>(n));
    std::vector<int32_t> labels(static_cast<std::size_t>(n));
    std::vector<float> scores(static_cast<std::size_t>(n));
    const int32_t candidates =
        lofop_decode_dense(dense.scores.data(), n, dense.num_classes, options_.score_threshold,
                           indices.data(), labels.data(), scores.data());
    if (candidates <= 0) {
        return {};
    }
    indices.resize(static_cast<std::size_t>(candidates));
    labels.resize(static_cast<std::size_t>(candidates));
    scores.resize(static_cast<std::size_t>(candidates));

    std::vector<float> candidate_boxes(static_cast<std::size_t>(candidates) * 4);
    for (int32_t i = 0; i < candidates; ++i) {
        const std::size_t source = static_cast<std::size_t>(indices[i]) * 4;
        std::copy(dense.boxes.begin() + source, dense.boxes.begin() + source + 4,
                  candidate_boxes.begin() + static_cast<std::size_t>(i) * 4);
    }

    // 4. Class-aware duplicate removal -- or, for NMS-free models, none: each
    //    query slot is one object, so rank slots by score (stable, so equal
    //    scores keep slot order, as lofop.runtime does) and cap the count.
    std::vector<int32_t> keep(static_cast<std::size_t>(candidates));
    std::vector<float> kept_scores(static_cast<std::size_t>(candidates));
    const float iou = nms_iou();
    const int32_t limit = max_detections();
    int32_t kept = 0;
    if (nms_free()) {
        for (int32_t i = 0; i < candidates; ++i) {
            keep[static_cast<std::size_t>(i)] = i;
        }
        std::stable_sort(keep.begin(), keep.end(), [&scores](int32_t a, int32_t b) {
            return scores[static_cast<std::size_t>(a)] > scores[static_cast<std::size_t>(b)];
        });
        kept = limit > 0 ? std::min(candidates, limit) : candidates;
        for (int32_t i = 0; i < kept; ++i) {
            kept_scores[static_cast<std::size_t>(i)] = scores[static_cast<std::size_t>(keep[i])];
        }
    } else if (options_.soft_nms) {
        const std::vector<float> shifted = shift_by_class(candidate_boxes, labels);
        kept = lofop_soft_nms(shifted.data(), scores.data(), candidates, iou,
                              options_.soft_sigma, options_.score_threshold, /*method=*/0,
                              limit, keep.data(), kept_scores.data());
    } else {
        const std::vector<float> shifted = shift_by_class(candidate_boxes, labels);
        kept = lofop_nms(shifted.data(), scores.data(), candidates, iou, limit, keep.data());
        for (int32_t i = 0; i < kept; ++i) {
            kept_scores[static_cast<std::size_t>(i)] = scores[static_cast<std::size_t>(keep[i])];
        }
    }
    if (kept <= 0) {
        return {};
    }

    // 5. Map surviving boxes back to the original image's coordinates.
    std::vector<float> final_boxes(static_cast<std::size_t>(kept) * 4);
    for (int32_t i = 0; i < kept; ++i) {
        const std::size_t source = static_cast<std::size_t>(keep[i]) * 4;
        std::copy(candidate_boxes.begin() + source, candidate_boxes.begin() + source + 4,
                  final_boxes.begin() + static_cast<std::size_t>(i) * 4);
    }
    std::vector<float> mapped(final_boxes.size());
    if (lofop_unletterbox_boxes(final_boxes.data(), kept, meta, image.width(), image.height(),
                                mapped.data()) != 0) {
        throw Error("Mapping boxes back to image coordinates failed");
    }

    std::vector<Detection> results;
    results.reserve(static_cast<std::size_t>(kept));
    for (int32_t i = 0; i < kept; ++i) {
        Detection detection;
        detection.x1 = mapped[static_cast<std::size_t>(i) * 4];
        detection.y1 = mapped[static_cast<std::size_t>(i) * 4 + 1];
        detection.x2 = mapped[static_cast<std::size_t>(i) * 4 + 2];
        detection.y2 = mapped[static_cast<std::size_t>(i) * 4 + 3];
        // A prediction lying wholly in the padding clamps to zero area; drop
        // it, matching lofop.ops.nonempty_boxes in both Python paths.
        if (!(detection.x2 > detection.x1 && detection.y2 > detection.y1)) {
            continue;
        }
        detection.confidence = kept_scores[static_cast<std::size_t>(i)];
        detection.label = static_cast<int>(labels[static_cast<std::size_t>(keep[i])]);
        detection.name = class_name(detection.label);
        results.push_back(std::move(detection));
    }
    return results;
}

}  // namespace lofop
