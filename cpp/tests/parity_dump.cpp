// Full-precision detection dump for the cross-language parity test.
//
// tests/test_cross_path_parity.py runs one exported model through
// lofop.Detector (PyTorch), lofop.runtime.Detector (Python, no torch) and this
// program (the C++ SDK), then compares the three detection lists. The example
// program detect_image rounds its output for people; this one prints every
// field with enough digits to round-trip a float32 exactly.
//
//   lofop_parity_dump <model.onnx> <image.ppm> <score_threshold> <max_detections>
//
// A negative <max_detections> takes the limit stored in the model; the NMS IoU
// always comes from the model.
//
// Output: one line per detection, "label score x1 y1 x2 y2<TAB>name", in rank
// order. The name is whatever the SDK resolved with no Options::class_names --
// the model's own lofop.class_names metadata -- after a tab, since names may
// contain spaces.

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

#include "lofop/lofop.hpp"

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: lofop_parity_dump <model.onnx> <image> <score_threshold> "
                     "<max_detections>\n";
        return 2;
    }
    lofop::Options options;
    options.score_threshold = std::strtof(argv[3], nullptr);
    options.max_detections = std::atoi(argv[4]);
    try {
        const lofop::Detector detector(argv[1], options);
        for (const auto& hit : detector.predict(std::string(argv[2]))) {
            std::printf("%d %.9g %.9g %.9g %.9g %.9g\t%s\n", hit.label,
                        static_cast<double>(hit.confidence), static_cast<double>(hit.x1),
                        static_cast<double>(hit.y1), static_cast<double>(hit.x2),
                        static_cast<double>(hit.y2), hit.name.c_str());
        }
    } catch (const lofop::Error& exc) {
        std::cerr << "error: " << exc.what() << '\n';
        return 1;
    }
    return 0;
}
