import AppKit
import Foundation
import Vision

guard CommandLine.arguments.count >= 2 else {
    FileHandle.standardError.write(Data("Usage: vision-ocr <image_path>\n".utf8))
    exit(1)
}

let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let nsImage = NSImage(contentsOf: url),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    FileHandle.standardError.write(Data("Could not load image: \(CommandLine.arguments[1])\n".utf8))
    exit(1)
}

let req = VNRecognizeTextRequest()
req.recognitionLevel = .accurate
req.recognitionLanguages = ["zh-Hans", "en-US"]
req.usesLanguageCorrection = false

try VNImageRequestHandler(cgImage: cgImage, options: [:]).perform([req])
let lines = (req.results ?? []).compactMap { obs -> String? in
    guard let top = obs.topCandidates(1).first, top.confidence >= 0.25 else { return nil }
    return top.string
}
print(lines.joined(separator: "\n"))
