// Tests for the LOFOP C++ SDK.
//
// No test framework: LOFOP's C++ builds with any C++17 compiler and no
// dependencies, and its test suite keeps that property so `cmake --build .`
// followed by `ctest` works on a bare machine. The harness below is twenty
// lines and reports the same things a framework would.
//
// Graph execution is supplied by StubEngine, which returns fixed dense
// outputs. That is not a shortcut around testing the real thing: it isolates
// everything LOFOP actually implements -- preprocessing, decoding,
// suppression, coordinate mapping -- from ONNX Runtime, which has its own test
// suite. The numbers asserted here match tests/runtime/test_runtime.py, so
// the two language runtimes are pinned to the same expected output.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "lofop/lofop.hpp"
#include "lofop/lofop_c.h"

// The shared preprocessing kernel, compiled into the library with a C ABI.
extern "C" int32_t lofop_letterbox(const uint8_t* src, int32_t sw, int32_t sh, int32_t channels,
                                   int32_t size, float pad_value, float* dst, float* meta);

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool condition, const std::string& what) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::cerr << "  FAIL: " << what << '\n';
    }
}

void check_close(float actual, float expected, const std::string& what, float tolerance = 1e-3f) {
    ++g_checks;
    if (std::fabs(actual - expected) > tolerance) {
        ++g_failures;
        std::cerr << "  FAIL: " << what << " (expected " << expected << ", got " << actual
                  << ")\n";
    }
}

// Returns the same dense outputs the Python parity test feeds its stub model:
// two overlapping class-0 boxes (the second must be suppressed), one class-1
// box, and one candidate below the score threshold.
class StubEngine : public lofop::Engine {
public:
    explicit StubEngine(int size) : size_(size) {}

    lofop::DenseOutput run(const float* nchw, std::size_t length) override {
        last_input_.assign(nchw, nchw + length);
        lofop::DenseOutput dense;
        dense.num_candidates = 4;
        dense.num_classes = 3;
        dense.boxes = {
            10.0f, 10.0f, 30.0f, 30.0f,
            11.0f, 11.0f, 31.0f, 31.0f,
            40.0f, 40.0f, 60.0f, 60.0f,
            0.0f, 0.0f, 5.0f, 5.0f,
        };
        dense.scores = {
            0.9f, 0.0f, 0.0f,
            0.8f, 0.0f, 0.0f,
            0.0f, 0.7f, 0.0f,
            0.0f, 0.0f, 0.1f,
        };
        return dense;
    }

    int input_size() const override { return size_; }
    std::string backend() const override { return "stub"; }
    const std::vector<float>& last_input() const { return last_input_; }

private:
    int size_;
    std::vector<float> last_input_;
};

// Eighty-class dense output with two same-class duplicates (IoU ~0.82) of a
// configurable class and one box of the next class. A fixed 1e7 * class_id
// shift in float32 stopped suppressing such duplicates from class 14 upward;
// the class-band shift must suppress them for every id. Mirrors
// tests/deploy/test_postprocess.py.
class HighClassEngine : public lofop::Engine {
public:
    HighClassEngine(int size, int label) : size_(size), label_(label) {}

    lofop::DenseOutput run(const float*, std::size_t) override {
        constexpr int kClasses = 80;
        lofop::DenseOutput dense;
        dense.num_candidates = 3;
        dense.num_classes = kClasses;
        dense.boxes = {
            10.0f, 10.0f, 30.0f, 30.0f,
            10.4f, 10.4f, 30.4f, 30.4f,
            40.0f, 40.0f, 60.0f, 60.0f,
        };
        dense.scores.assign(static_cast<std::size_t>(3 * kClasses), 0.0f);
        dense.scores[static_cast<std::size_t>(label_)] = 0.9f;
        dense.scores[static_cast<std::size_t>(kClasses + label_)] = 0.8f;
        dense.scores[static_cast<std::size_t>(2 * kClasses + (label_ + 1) % kClasses)] = 0.7f;
        return dense;
    }

    int input_size() const override { return size_; }
    std::string backend() const override { return "stub-80"; }

private:
    int size_;
    int label_;
};

// The same outputs as StubEngine, but declaring itself an NMS-free (query)
// model, as an exported LF-DETR graph does through its metadata. Mirrors
// tests/deploy/test_lf_detr_export.py.
class QueryEngine : public StubEngine {
public:
    explicit QueryEngine(int size) : StubEngine(size) {}
    std::string output_format() const override { return "query"; }
};

// The stub, exported with NMS settings of its own.
class StoredSettingsEngine : public StubEngine {
public:
    StoredSettingsEngine(int size, float iou, int cap) : StubEngine(size), iou_(iou), cap_(cap) {}
    float nms_iou() const override { return iou_; }
    int max_detections() const override { return cap_; }

private:
    float iou_;
    int cap_;
};

// Four slots, two of them tied at 0.6: a stable sort must keep slot order.
class TiedQueryEngine : public lofop::Engine {
public:
    lofop::DenseOutput run(const float*, std::size_t) override {
        lofop::DenseOutput dense;
        dense.num_candidates = 4;
        dense.num_classes = 2;
        dense.boxes = {
            0.0f, 8.0f, 10.0f, 18.0f,
            20.0f, 8.0f, 30.0f, 18.0f,
            40.0f, 8.0f, 50.0f, 18.0f,
            0.0f, 30.0f, 10.0f, 40.0f,
        };
        dense.scores = {
            0.6f, 0.1f,
            0.2f, 0.9f,
            0.1f, 0.6f,
            0.3f, 0.3f,
        };
        return dense;
    }
    int input_size() const override { return 64; }
    std::string backend() const override { return "stub-query"; }
    std::string output_format() const override { return "query"; }
};

// StubEngine's outputs from a model that carries its own class names, as an
// exported LOFOP graph does through its lofop.class_names metadata.
class NamedEngine : public StubEngine {
public:
    explicit NamedEngine(int size) : StubEngine(size) {}
    std::vector<std::string> class_names() const override {
        return {"person", "bicycle", "car"};
    }
};

lofop::Options stub_options() {
    lofop::Options options;
    options.class_names = {"cat", "dog", "bird"};
    return options;
}

// A 128x96 image: aspect 4:3, so letterboxing to 64 gives scale 0.5 and 8
// pixels of padding top and bottom -- the geometry the assertions below use.
lofop::Image make_test_image() {
    std::vector<uint8_t> pixels(static_cast<std::size_t>(128) * 96 * 3);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<uint8_t>(i % 251);
    }
    return lofop::Image(128, 96, 3, std::move(pixels));
}

void test_image_construction() {
    std::cout << "test_image_construction\n";
    const lofop::Image image = make_test_image();
    check(image.width() == 128 && image.height() == 96, "image reports its dimensions");
    check(image.channels() == 3, "image reports its channel count");
    check(!image.empty(), "constructed image is not empty");

    bool threw = false;
    try {
        lofop::Image bad(4, 4, 3, std::vector<uint8_t>(10));
    } catch (const lofop::Error&) {
        threw = true;
    }
    check(threw, "mismatched pixel buffer is rejected");

    threw = false;
    try {
        lofop::Image bad(0, 4, 3, std::vector<uint8_t>());
    } catch (const lofop::Error&) {
        threw = true;
    }
    check(threw, "non-positive dimensions are rejected");
}

void test_predict_pipeline() {
    std::cout << "test_predict_pipeline\n";
    auto engine = std::unique_ptr<StubEngine>(new StubEngine(64));
    const StubEngine* observer = engine.get();
    lofop::Detector detector(std::move(engine), stub_options());

    const auto results = detector.predict(make_test_image());
    check(results.size() == 2, "NMS suppresses the duplicate and the threshold drops the weak one");
    if (results.size() != 2) {
        return;
    }

    check(results[0].name == "cat", "highest-scoring detection keeps its class name");
    check_close(results[0].confidence, 0.9f, "top detection confidence");
    // Letterbox geometry: scale 0.5, pad_top 8. x_src = x/0.5, y_src = (y-8)/0.5.
    check_close(results[0].x1, 20.0f, "box maps back to original x1");
    check_close(results[0].y1, 4.0f, "box maps back to original y1");
    check_close(results[0].x2, 60.0f, "box maps back to original x2");
    check_close(results[0].y2, 44.0f, "box maps back to original y2");

    check(results[1].name == "dog", "second detection keeps its class name");
    check_close(results[1].confidence, 0.7f, "second detection confidence");
    check_close(results[1].x1, 80.0f, "second box x1");
    check_close(results[1].y2, 96.0f, "second box is clamped to the image height");

    // The preprocessor must have produced a full CHW tensor in [0, 1].
    check(observer->last_input().size() == static_cast<std::size_t>(64) * 64 * 3,
          "engine received a complete CHW tensor");
    bool in_range = true;
    for (float value : observer->last_input()) {
        if (value < 0.0f || value > 1.0f) {
            in_range = false;
            break;
        }
    }
    check(in_range, "preprocessed tensor is normalised to [0, 1]");
}

void test_threshold_and_names() {
    std::cout << "test_threshold_and_names\n";
    lofop::Options options = stub_options();
    options.score_threshold = 0.75f;
    lofop::Detector detector(
        std::unique_ptr<lofop::Engine>(new StubEngine(64)), options);
    const auto results = detector.predict(make_test_image());
    check(results.size() == 1, "raising the threshold drops the 0.7 detection");

    lofop::Options unnamed;
    lofop::Detector plain(
        std::unique_ptr<lofop::Engine>(new StubEngine(64)), unnamed);
    const auto fallback = plain.predict(make_test_image());
    check(!fallback.empty() && fallback[0].name == "class_0",
          "missing class names fall back to class_<index>");
}

void test_model_nms_settings() {
    std::cout << "test_model_nms_settings\n";
    const auto make = [](float iou, int cap, const lofop::Options& options) {
        return lofop::Detector(
            std::unique_ptr<lofop::Engine>(new StoredSettingsEngine(64, iou, cap)), options);
    };
    // The first two boxes of the stub overlap with an IoU of 0.82.
    const lofop::Options defaults = stub_options();
    const lofop::Detector plain = make(-1.0f, -1, defaults);
    check_close(plain.nms_iou(), 0.6f, "without stored settings the IoU threshold is 0.6");
    check(plain.max_detections() == 300, "without stored settings the cap is 300");
    check(plain.predict(make_test_image()).size() == 2, "IoU 0.6 removes the duplicate");

    const lofop::Detector loose = make(0.9f, -1, defaults);
    check_close(loose.nms_iou(), 0.9f, "the model's IoU threshold is used");
    check(loose.predict(make_test_image()).size() == 3, "the model's IoU 0.9 keeps the duplicate");
    const lofop::Detector capped = make(-1.0f, 1, defaults);
    check(capped.max_detections() == 1, "the model's detection cap is used");
    check(capped.predict(make_test_image()).size() == 1, "the model's cap limits the output");

    lofop::Options chosen = stub_options();
    chosen.nms_iou = 0.6f;
    chosen.max_detections = 0;
    const lofop::Detector explicit_values = make(0.9f, 1, chosen);
    check_close(explicit_values.nms_iou(), 0.6f, "Options::nms_iou wins over the model");
    check(explicit_values.predict(make_test_image()).size() == 2,
          "Options::max_detections = 0 lifts the model's cap");
}

void test_soft_nms_keeps_both() {
    std::cout << "test_soft_nms_keeps_both\n";
    lofop::Options options = stub_options();
    options.soft_nms = true;
    lofop::Detector detector(
        std::unique_ptr<lofop::Engine>(new StubEngine(64)), options);
    const auto results = detector.predict(make_test_image());
    // Soft-NMS decays the duplicate's score rather than deleting it, so it
    // survives where greedy NMS removed it.
    check(results.size() >= 2, "soft-NMS retains decayed duplicates");
}

void test_nms_free_decoding() {
    std::cout << "test_nms_free_decoding\n";
    lofop::Detector detector(std::unique_ptr<lofop::Engine>(new QueryEngine(64)),
                             stub_options());
    check(detector.nms_free(), "a query model's metadata selects NMS-free decoding");
    const auto results = detector.predict(make_test_image());
    // The overlapping class-0 pair NMS removes in test_predict_pipeline both
    // survive: each query slot is its own object.
    check(results.size() == 3, "NMS-free decoding keeps every slot above the threshold");
    if (results.size() == 3) {
        check_close(results[0].confidence, 0.9f, "slots are sorted by score (1st)");
        check_close(results[1].confidence, 0.8f, "slots are sorted by score (2nd)");
        check_close(results[2].confidence, 0.7f, "slots are sorted by score (3rd)");
        check_close(results[1].x1, 22.0f, "the second slot's box maps back like any other");
        check(results[1].name == "cat", "the second slot keeps its own class");
    }

    lofop::Options capped = stub_options();
    capped.max_detections = 2;
    lofop::Detector limited(std::unique_ptr<lofop::Engine>(new QueryEngine(64)), capped);
    check(limited.predict(make_test_image()).size() == 2, "max_detections caps NMS-free output");

    lofop::Options forced = stub_options();
    forced.decoding = lofop::Decoding::Nms;
    lofop::Detector with_nms(std::unique_ptr<lofop::Engine>(new QueryEngine(64)), forced);
    check(!with_nms.nms_free(), "Decoding::Nms overrides the metadata");
    check(with_nms.predict(make_test_image()).size() == 2, "forced NMS removes the duplicate");

    lofop::Options free = stub_options();
    free.decoding = lofop::Decoding::NmsFree;
    lofop::Detector dense_free(std::unique_ptr<lofop::Engine>(new StubEngine(64)), free);
    check(dense_free.nms_free(), "Decoding::NmsFree applies to any engine");

    lofop::Detector dense(std::unique_ptr<lofop::Engine>(new StubEngine(64)), stub_options());
    check(!dense.nms_free(), "engines without metadata stay dense");

    // Ties: 0.9 (slot 1), then the two 0.6 slots in slot order (0 before 2),
    // then 0.3 (slot 3, class 0 -- the first of its tied classes).
    lofop::Options tie_options;
    tie_options.score_threshold = 0.25f;
    lofop::Detector tied(std::unique_ptr<lofop::Engine>(new TiedQueryEngine()), tie_options);
    const auto ranked = tied.predict(make_test_image());
    check(ranked.size() == 4, "every slot above the threshold is returned");
    if (ranked.size() == 4) {
        check(ranked[0].label == 1 && ranked[1].label == 0 && ranked[2].label == 1 &&
                  ranked[3].label == 0,
              "equal scores keep slot order; a tied slot takes its first class");
        check(ranked[1].x1 < ranked[2].x1, "slot 0 precedes slot 2 on a tied score");
    }
}

void test_threshold_is_inclusive() {
    std::cout << "test_threshold_is_inclusive\n";
    // A score equal to the threshold is kept (>=) on every path, as in
    // PyTorch and lofop.runtime. StubEngine's class-1 box scores exactly 0.7f.
    lofop::Options options = stub_options();
    options.score_threshold = 0.7f;
    lofop::Detector dense(std::unique_ptr<lofop::Engine>(new StubEngine(64)), options);
    const auto kept = dense.predict(make_test_image());
    check(kept.size() == 2, "dense decoding keeps a score equal to the threshold");

    lofop::Detector query(std::unique_ptr<lofop::Engine>(new QueryEngine(64)), options);
    check(query.predict(make_test_image()).size() == 3,
          "NMS-free decoding keeps a score equal to the threshold");

    options.soft_nms = true;
    lofop::Detector soft(std::unique_ptr<lofop::Engine>(new StubEngine(64)), options);
    bool has_boundary = false;
    for (const auto& detection : soft.predict(make_test_image())) {
        has_boundary = has_boundary || detection.label == 1;
    }
    check(has_boundary, "soft-NMS keeps a score equal to the threshold");

    options.soft_nms = false;
    options.score_threshold = std::nextafter(0.7f, 1.0f);
    lofop::Detector above(std::unique_ptr<lofop::Engine>(new StubEngine(64)), options);
    check(above.predict(make_test_image()).size() == 1,
          "a threshold one ulp above the score drops it");
}

void test_metadata_parsing() {
    std::cout << "test_metadata_parsing\n";
    using lofop::parse_json_string_list;
    const auto plain = parse_json_string_list("[\"person\", \"bicycle\", \"car\"]");
    check(plain.size() == 3 && plain[0] == "person" && plain[2] == "car",
          "a JSON string list parses");
    check(parse_json_string_list("[]").empty(), "an empty list parses");
    check(parse_json_string_list(" [ \"a\" ] ").size() == 1, "surrounding whitespace is fine");

    const auto escaped = parse_json_string_list(
        "[\"say \\\"hi\\\"\", \"back\\\\slash\", \"tab\\there\"]");
    check(escaped.size() == 3 && escaped[0] == "say \"hi\"" && escaped[1] == "back\\slash" &&
              escaped[2] == "tab\there",
          "escapes decode");

    // json.dumps (ensure_ascii) writes non-ASCII as \uXXXX, astral code points
    // as surrogate pairs; both must come back as UTF-8.
    const auto unicode = parse_json_string_list("[\"caf\\u00e9\", \"\\ud83d\\ude97\"]");
    check(unicode.size() == 2 && unicode[0] == "caf\xc3\xa9" &&
              unicode[1] == "\xf0\x9f\x9a\x97",
          "\\u escapes and surrogate pairs decode to UTF-8");
    const auto raw = parse_json_string_list("[\"caf\xc3\xa9\"]");
    check(raw.size() == 1 && raw[0] == "caf\xc3\xa9", "raw UTF-8 passes through");

    check(parse_json_string_list("").empty(), "missing metadata gives no names");
    check(parse_json_string_list("[\"a\", 3]").empty(), "a non-string element is rejected");
    check(parse_json_string_list("[\"a\"").empty(), "an unterminated list is rejected");
    check(parse_json_string_list("[\"a]").empty(), "an unterminated string is rejected");
    check(parse_json_string_list("{\"0\": \"a\"}").empty(), "a dict is rejected");
    check(parse_json_string_list("[\"a\"] x").empty(), "trailing text is rejected");

    using lofop::parse_json_positive_int;
    check(parse_json_positive_int("640") == 640, "an integer parses");
    check(parse_json_positive_int(" 320 ") == 320, "whitespace around an integer is fine");
    check(parse_json_positive_int("") == 0, "missing metadata gives 0");
    check(parse_json_positive_int("0") == 0, "zero is not a side length");
    check(parse_json_positive_int("-640") == 0, "a negative value is rejected");
    check(parse_json_positive_int("640.5") == 0, "a float is rejected");
    check(parse_json_positive_int("[640, 640]") == 0, "a list is rejected");
    check(parse_json_positive_int("99999999999") == 0, "an absurd size is rejected");

    using lofop::parse_json_fraction;
    check_close(parse_json_fraction("0.6"), 0.6f, "a fraction parses");
    check_close(parse_json_fraction(" 1 "), 1.0f, "an integer in range is a fraction too");
    check_close(parse_json_fraction("5e-1"), 0.5f, "exponents parse");
    for (const char* bad : {"", "-0.1", "1.5", "\"0.6\"", "0.6x", "[0.6]", "null", "nan"}) {
        check(parse_json_fraction(bad) < 0.0f, "anything else is not a fraction");
    }
}

void test_model_class_names() {
    std::cout << "test_model_class_names\n";
    // Zero-config: no Options::class_names, so the model's own names apply.
    lofop::Detector named(std::unique_ptr<lofop::Engine>(new NamedEngine(64)), lofop::Options{});
    const auto results = named.predict(make_test_image());
    check(results.size() == 2 && results[0].name == "person" && results[1].name == "bicycle",
          "names come from the model when Options carries none");
    check(named.class_names().size() == 3, "class_names() exposes the model's names");
    check(named.class_name(7) == "class_7", "labels past the model's names fall back");

    // Options::class_names still wins when set.
    lofop::Detector overridden(std::unique_ptr<lofop::Engine>(new NamedEngine(64)),
                               stub_options());
    const auto renamed = overridden.predict(make_test_image());
    check(!renamed.empty() && renamed[0].name == "cat", "Options::class_names override the model's");
    check(overridden.class_names().front() == "cat", "class_names() reports the override");
}

void test_model_contract_guard() {
    std::cout << "test_model_contract_guard\n";
    using lofop::parse_model_contract;
    using lofop::unsupported_contract;

    // LOFOP's own graphs, as the exporter writes them.
    const auto dense = parse_model_contract("{\"resize\": \"letterbox\"}", "", "", "");
    check(dense.resize == "letterbox", "preprocess.resize is read from the JSON object");
    check(unsupported_contract(dense).empty(), "a letterbox dense graph is accepted");
    const auto lf_detr = parse_model_contract("{\"resize\": \"letterbox\"}", "\"xyxy\"",
                                              "\"pixels\"", "\"probabilities\"");
    check(unsupported_contract(lf_detr).empty(), "an LF-DETR query graph is accepted");
    check(unsupported_contract(parse_model_contract("", "", "", "")).empty(),
          "exports from before the contract keys existed are accepted");

    // RT-DETR (stretch, cxcywh, probabilities) and RF-DETR (stretch with
    // mean/std, cxcywh, logits) exports, as lofop.models.adapters writes them.
    const auto rt_detr = parse_model_contract("{\"resize\": \"stretch\"}", "\"cxcywh\"", "",
                                              "\"probabilities\"");
    const std::string rt_reason = unsupported_contract(rt_detr);
    check(rt_reason.find("stretch") != std::string::npos, "an RT-DETR graph is refused (stretch)");
    const auto rf_detr = parse_model_contract(
        "{\"resize\": \"stretch\", \"mean\": [0.485, 0.456, 0.406], \"std\": [0.229, 0.224, 0.225]}",
        "\"cxcywh\"", "", "\"logits\"");
    check(rf_detr.resize == "stretch", "resize is found after nested arrays are skipped");
    check(!unsupported_contract(rf_detr).empty(), "an RF-DETR graph is refused");

    // Each field on its own.
    const std::string boxes = unsupported_contract(
        parse_model_contract("{\"resize\": \"letterbox\"}", "\"cxcywh\"", "", ""));
    check(boxes.find("cxcywh") != std::string::npos, "cxcywh boxes are refused");
    check(!unsupported_contract(parse_model_contract("", "", "\"normalized\"", "")).empty(),
          "normalized box units are refused");
    check(!unsupported_contract(parse_model_contract("", "", "", "\"logits\"")).empty(),
          "logit scores are refused");

    // The JSON helpers underneath.
    using lofop::parse_json_object_string;
    using lofop::parse_json_string;
    check(parse_json_string("\"xyxy\"") == "xyxy", "a JSON string decodes");
    check(parse_json_string("xyxy").empty(), "an unquoted value is not a JSON string");
    check(parse_json_object_string("{\"a\": {\"resize\": \"x\"}, \"resize\": \"y\"}",
                                   "resize") == "y",
          "only top-level keys match");
    check(parse_json_object_string("{\"resize\": 3}", "resize").empty(),
          "a non-string value reads as absent");
    check(parse_json_object_string("[\"resize\"]", "resize").empty(), "a list is not an object");
}

void test_letterbox_golden_values() {
    std::cout << "test_letterbox_golden_values\n";
    // Pinned to the numbers tests/ops/test_preprocess.py::TestGoldenValues
    // asserts for every Python tier: one transform, one set of values.
    const lofop::Image image = make_test_image();
    std::vector<float> tensor(static_cast<std::size_t>(3) * 64 * 64);
    float meta[3] = {0.0f, 0.0f, 0.0f};
    check(lofop_letterbox(image.pixels().data(), 128, 96, 3, 64, 0.447f, tensor.data(), meta) == 0,
          "letterbox accepts the test image");
    check(meta[0] == 0.5f && meta[1] == 0.0f && meta[2] == 8.0f, "letterbox geometry");

    const struct {
        std::size_t index;
        uint32_t bits;
    } samples[] = {
        {0, 0x3EE4DD2Fu}, {512, 0x3E888889u}, {517, 0x3EC4C4C5u},
        {5409, 0x3E8D8D8Eu}, {11775, 0x3F159596u}, {12287, 0x3EE4DD2Fu},
    };
    bool exact = true;
    for (const auto& sample : samples) {
        uint32_t bits = 0;
        std::memcpy(&bits, &tensor[sample.index], sizeof(bits));
        exact = exact && bits == sample.bits;
    }
    check(exact, "letterbox samples are bit-identical to the Python references");

    double total = 0.0;
    for (float value : tensor) {
        total += static_cast<double>(value);
    }
    check(total == 5887.3046384602785, "letterbox checksum matches the Python references");
}

void test_padding_boxes_are_dropped() {
    std::cout << "test_padding_boxes_are_dropped\n";
    // With the threshold lowered, the stub's class-2 candidate (0, 0, 5, 5)
    // survives NMS but lies wholly in the 8 px top band; it maps to a
    // zero-height box and must be dropped, as both Python paths drop it.
    lofop::Options options = stub_options();
    options.score_threshold = 0.05f;
    lofop::Detector detector(std::unique_ptr<lofop::Engine>(new StubEngine(64)), options);
    const auto results = detector.predict(make_test_image());
    check(results.size() == 2, "the padding-only detection is dropped");
    bool positive = true;
    for (const auto& hit : results) {
        positive = positive && hit.x2 > hit.x1 && hit.y2 > hit.y1;
    }
    check(positive, "every reported box has positive area");
}

void test_high_class_ids() {
    std::cout << "test_high_class_ids\n";
    int failures = 0;
    for (int label = 0; label < 80; ++label) {
        lofop::Detector detector(
            std::unique_ptr<lofop::Engine>(new HighClassEngine(64, label)), lofop::Options{});
        const auto results = detector.predict(make_test_image());
        const bool ok = results.size() == 2 && results[0].label == label &&
                        results[1].label == (label + 1) % 80;
        if (!ok) {
            ++failures;
        }
    }
    check(failures == 0, "same-class duplicates are suppressed for all 80 class ids");
}

// Reports whatever counts and sizes the test asks for, as an engine wrapped
// around a damaged model file can.
class DamagedEngine : public lofop::Engine {
public:
    DamagedEngine(int size, std::size_t box_values, std::size_t score_values)
        : size_(size), box_values_(box_values), score_values_(score_values) {}

    lofop::DenseOutput run(const float*, std::size_t) override {
        lofop::DenseOutput dense;
        dense.num_candidates = 4;
        dense.num_classes = 3;
        dense.boxes.assign(box_values_, 1.0f);
        dense.scores.assign(score_values_, 0.9f);
        return dense;
    }

    int input_size() const override { return size_; }
    std::string backend() const override { return "damaged"; }

private:
    int size_;
    std::size_t box_values_;
    std::size_t score_values_;
};

std::string damaged_error(int size, std::size_t box_values, std::size_t score_values) {
    const std::vector<uint8_t> pixels(64 * 64 * 3, 128);
    try {
        lofop::Detector detector(
            std::unique_ptr<lofop::Engine>(new DamagedEngine(size, box_values, score_values)),
            stub_options());
        detector.predict(lofop::Image::from_pixels(pixels.data(), 64, 64, 3));
    } catch (const lofop::Error& exc) {
        return exc.what();
    }
    return "";
}

void test_damaged_models_are_refused() {
    std::cout << "test_damaged_models_are_refused\n";
    check(damaged_error(64, 16, 12).empty(), "outputs of the declared size are decoded");
    check(damaged_error(64, 15, 12).find("fewer values") != std::string::npos,
          "too few box values are refused, not read past");
    check(damaged_error(64, 16, 11).find("fewer values") != std::string::npos,
          "too few score values are refused, not read past");
    check(damaged_error(64, 0, 0).find("fewer values") != std::string::npos,
          "empty outputs with a candidate count are refused");
    check(damaged_error(2147483647, 16, 12).find("largest supported") != std::string::npos,
          "an absurd input size is refused before allocating");

    const std::string path = "lofop_test_damaged.ppm";
    std::ofstream(path, std::ios::binary) << "P6\n2000000000 2000000000\n255\nabc";
    std::string message;
    try {
        lofop::Image::load(path);
    } catch (const lofop::Error& exc) {
        message = exc.what();
    }
    std::remove(path.c_str());
    check(message.find("Truncated image data") != std::string::npos,
          "an image larger than its file is refused before allocating");
}

void test_error_paths() {
    std::cout << "test_error_paths\n";
    bool threw = false;
    try {
        lofop::Detector detector(std::unique_ptr<lofop::Engine>(), lofop::Options{});
    } catch (const lofop::Error&) {
        threw = true;
    }
    check(threw, "a null engine is rejected");

    threw = false;
    try {
        lofop::Detector detector(
            std::unique_ptr<lofop::Engine>(new StubEngine(64)), stub_options());
        detector.predict(lofop::Image());
    } catch (const lofop::Error&) {
        threw = true;
    }
    check(threw, "an empty image is rejected");

    if (!lofop::has_onnxruntime()) {
        threw = false;
        std::string message;
        try {
            lofop::Detector detector("missing.onnx");
        } catch (const lofop::Error& exc) {
            threw = true;
            message = exc.what();
        }
        check(threw, "loading a model without an ONNX Runtime build fails");
        check(message.find("LOFOP_WITH_ONNXRUNTIME") != std::string::npos,
              "the error explains how to enable the backend");
    }
}

void test_c_abi() {
    std::cout << "test_c_abi\n";
    check(std::string(lofop_version()) == lofop::kVersion, "C ABI reports the SDK version");

    lofop_options options;
    lofop_options_default(&options);
    check_close(options.score_threshold, 0.25f, "C ABI defaults match the C++ defaults");
    check(options.nms_iou < 0.0f && options.max_detections < 0,
          "C ABI default NMS settings follow the model");
    check(options.decoding == 0, "C ABI default decoding follows the model");

    // Failure path: a model that cannot be loaded must return NULL and leave a
    // message rather than propagating an exception across the boundary.
    lofop_detector* handle = lofop_detector_create("does-not-exist.onnx", &options);
    check(handle == nullptr, "creating a detector for a missing model returns NULL");
    check(std::string(lofop_last_error()).size() > 0, "the failure leaves an error message");

    check(lofop_detector_predict_path(nullptr, "x.ppm", nullptr) == LOFOP_ERROR,
          "null handle is reported, not dereferenced");
    check(lofop_detector_input_size(nullptr) == LOFOP_ERROR, "null handle input size is an error");
    check(lofop_detector_num_classes(nullptr) == 0, "null handle has no class names");
    check(lofop_detector_class_name(nullptr, 0) == nullptr, "null handle gives no class name");
    lofop_detector_free(nullptr);  // must be safe
}

}  // namespace

int main() {
    std::cout << "LOFOP C++ SDK tests (onnxruntime backend: "
              << (lofop::has_onnxruntime() ? "on" : "off") << ")\n";
    test_image_construction();
    test_predict_pipeline();
    test_threshold_and_names();
    test_threshold_is_inclusive();
    test_metadata_parsing();
    test_model_class_names();
    test_model_contract_guard();
    test_model_nms_settings();
    test_soft_nms_keeps_both();
    test_nms_free_decoding();
    test_high_class_ids();
    test_letterbox_golden_values();
    test_padding_boxes_are_dropped();
    test_damaged_models_are_refused();
    test_error_paths();
    test_c_abi();
    std::cout << (g_failures == 0 ? "PASSED " : "FAILED ") << (g_checks - g_failures) << '/'
              << g_checks << " checks\n";
    return g_failures == 0 ? 0 : 1;
}
