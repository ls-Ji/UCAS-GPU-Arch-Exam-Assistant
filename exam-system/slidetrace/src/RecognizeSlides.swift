import CoreGraphics
import Foundation
import Vision

struct PageText: Encodable {
    let page: Int
    let lines: [String]
}

enum SlideOCRError: LocalizedError {
    case missingPDF
    case unreadablePDF
    case renderFailed(Int)

    var errorDescription: String? {
        switch self {
        case .missingPDF: return "Pass a PDF path to recognize-slides."
        case .unreadablePDF: return "The PDF could not be opened or has no pages."
        case .renderFailed(let number): return "Could not render PDF page \(number)."
        }
    }
}

func render(_ page: CGPDFPage) -> CGImage? {
    let crop = page.getBoxRect(.cropBox)
    let rotates = abs(page.rotationAngle) % 180 != 0
    let bounds = rotates ? CGSize(width: crop.height, height: crop.width) : crop.size
    guard bounds.width > 0, bounds.height > 0,
          bounds.width.isFinite, bounds.height.isFinite else { return nil }
    let scale = 1800 / max(bounds.width, bounds.height)
    let width = max(1, Int((bounds.width * scale).rounded()))
    let height = max(1, Int((bounds.height * scale).rounded()))
    guard let context = CGContext(
        data: nil, width: width, height: height, bitsPerComponent: 8,
        bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
    ) else { return nil }

    let rectangle = CGRect(x: 0, y: 0, width: width, height: height)
    context.setFillColor(CGColor(gray: 1, alpha: 1))
    context.fill(rectangle)
    context.concatenate(page.getDrawingTransform(
        .cropBox, rect: rectangle, rotate: 0, preserveAspectRatio: true
    ))
    context.drawPDFPage(page)
    return context.makeImage()
}

func recognize(_ image: CGImage) throws -> [String] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: image).perform([request])
    return (request.results ?? []).compactMap { observation in
        guard let candidate = observation.topCandidates(1).first,
              candidate.confidence >= 0.32 else { return nil }
        return candidate.string
    }
}

func run() throws {
    let twoUp = CommandLine.arguments.count == 3 && CommandLine.arguments[2] == "--two-up"
    guard CommandLine.arguments.count == 2 || twoUp else { throw SlideOCRError.missingPDF }
    let file = URL(fileURLWithPath: CommandLine.arguments[1])
    guard let pdf = CGPDFDocument(file as CFURL), pdf.numberOfPages > 0 else {
        throw SlideOCRError.unreadablePDF
    }

    let encoder = JSONEncoder()
    for number in 1...pdf.numberOfPages {
        try autoreleasepool {
            guard let page = pdf.page(at: number), let image = render(page) else {
                throw SlideOCRError.renderFailed(number)
            }
            let parts = twoUp ? 2 : 1
            for index in 0..<parts {
                let y = image.height * index / parts
                let height = image.height * (index + 1) / parts - y
                let rect = CGRect(x: 0, y: y, width: image.width, height: height)
                guard let crop = image.cropping(to: rect) else {
                    throw SlideOCRError.renderFailed(number)
                }
                let id = (number - 1) * parts + index + 1
                let result = PageText(page: id, lines: try recognize(crop))
                try FileHandle.standardOutput.write(contentsOf: encoder.encode(result))
                try FileHandle.standardOutput.write(contentsOf: Data([10]))
            }
        }
    }
}

do {
    try run()
} catch {
    let message = "SlideTrace OCR: \(error.localizedDescription)\n"
    FileHandle.standardError.write(Data(message.utf8))
    exit(EXIT_FAILURE)
}
