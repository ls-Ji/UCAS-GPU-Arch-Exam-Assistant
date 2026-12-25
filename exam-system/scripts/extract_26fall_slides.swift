import CoreGraphics
import Foundation
import ImageIO
import Vision

struct SlideRecord: Codable {
    let slide_id: Int
    let pdf_page: Int
    let half: String
    let image: String
    let lines: [String]
}

func renderPage(_ page: CGPDFPage, targetWidth: CGFloat = 1600.0) -> CGImage? {
    let crop = page.getBoxRect(.cropBox)
    guard crop.width > 0, crop.height > 0, crop.width.isFinite, crop.height.isFinite else {
        return nil
    }
    let scale = targetWidth / crop.width
    let width = max(1, Int((crop.width * scale).rounded()))
    let height = max(1, Int((crop.height * scale).rounded()))
    guard let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
    ) else { return nil }

    context.setFillColor(CGColor(gray: 1.0, alpha: 1.0))
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    context.interpolationQuality = .high
    context.scaleBy(x: scale, y: scale)
    context.translateBy(x: -crop.origin.x, y: -crop.origin.y)
    context.drawPDFPage(page)
    return context.makeImage()
}

func saveJPEG(_ image: CGImage, to url: URL, quality: CGFloat = 0.85) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil) else {
        return false
    }
    let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
    CGImageDestinationAddImage(dest, image, opts as CFDictionary)
    return CGImageDestinationFinalize(dest)
}

func recognizeText(_ image: CGImage) throws -> [String] {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["zh-Hans", "en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
    return (request.results ?? []).compactMap { obs in
        guard let cand = obs.topCandidates(1).first, cand.confidence >= 0.30 else { return nil }
        return cand.string
    }
}

guard CommandLine.arguments.count >= 3 else {
    FileHandle.standardError.write(Data("Usage: extract_26fall_slides <pdf_path> <out_dir>\n".utf8))
    exit(1)
}

let pdfPath = CommandLine.arguments[1]
let outDir = URL(fileURLWithPath: CommandLine.arguments[2])
let imgDir = outDir.appendingPathComponent("images")
try FileManager.default.createDirectory(at: imgDir, withIntermediateDirectories: true)

let pdfURL = URL(fileURLWithPath: pdfPath)
guard let probeDoc = CGPDFDocument(pdfURL as CFURL) else {
    FileHandle.standardError.write(Data("Failed to open PDF: \(pdfPath)\n".utf8))
    exit(1)
}
let totalPages = probeDoc.numberOfPages
print("Opened PDF with \(totalPages) pages (\(totalPages * 2) slides). Starting full-bleed Retina slicing + parallel Vision OCR...")
fflush(stdout)

let workers = 6
var results = Array<SlideRecord?>(repeating: nil, count: totalPages * 2)
let lock = NSLock()
var completedPages = 0
var firstError: Error? = nil
let startTime = Date()

DispatchQueue.concurrentPerform(iterations: workers) { workerIdx in
    guard let doc = CGPDFDocument(pdfURL as CFURL) else { return }
    var pageNum = workerIdx + 1
    while pageNum <= totalPages {
        autoreleasepool {
            if let page = doc.page(at: pageNum), let fullImg = renderPage(page) {
                for halfIdx in 0..<2 {
                    let y = fullImg.height * halfIdx / 2
                    let h = fullImg.height * (halfIdx + 1) / 2 - y
                    let cropRect = CGRect(x: 0, y: y, width: fullImg.width, height: h)
                    if let slideImg = fullImg.cropping(to: cropRect) {
                        let slideId = (pageNum - 1) * 2 + halfIdx + 1
                        let halfLabel = halfIdx == 0 ? "上半页" : "下半页"
                        let relImg = String(format: "images/slide_%04d.jpg", slideId)
                        let imgURL = outDir.appendingPathComponent(relImg)
                        _ = saveJPEG(slideImg, to: imgURL)
                        var lines: [String] = []
                        do {
                            lines = try recognizeText(slideImg)
                        } catch {
                            lock.lock()
                            if firstError == nil { firstError = error }
                            lock.unlock()
                        }
                        let rec = SlideRecord(
                            slide_id: slideId,
                            pdf_page: pageNum,
                            half: halfLabel,
                            image: relImg,
                            lines: lines
                        )
                        lock.lock()
                        results[slideId - 1] = rec
                        lock.unlock()
                    }
                }
            }
            lock.lock()
            completedPages += 1
            if completedPages % 50 == 0 || completedPages == totalPages {
                let elapsed = Date().timeIntervalSince(startTime)
                let rate = Double(completedPages) / max(0.1, elapsed)
                print(String(format: "  Progress: %d / %d PDF pages (%d slides) | %.1fs elapsed (%.1f pages/s)",
                             completedPages, totalPages, completedPages * 2, elapsed, rate))
                fflush(stdout)
            }
            lock.unlock()
        }
        pageNum += workers
    }
}

if let err = firstError {
    FileHandle.standardError.write(Data("Vision OCR error encountered: \(err)\n".utf8))
    exit(2)
}

let jsonlURL = outDir.appendingPathComponent("slides_26fall.jsonl")
let txtURL = outDir.appendingPathComponent("14周：国科大《GPU架构与编程》讲义（26秋）（PDF页码）.txt")
let encoder = JSONEncoder()

var jsonlData = Data()
var txtBuilder = ""
var nonEmptySlides = 0

for item in results {
    guard let rec = item else { continue }
    if let encoded = try? encoder.encode(rec) {
        jsonlData.append(encoded)
        jsonlData.append(10)
    }
    let header = "【出处：14周：国科大《GPU架构与编程》讲义（26秋）.pdf · PDF 第 \(rec.pdf_page) 页\(rec.half) · Slide #\(rec.slide_id)】"
    let joined = rec.lines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
    if !joined.isEmpty {
        nonEmptySlides += 1
        txtBuilder += "\(header)\n\(joined)\n\n"
    } else {
        txtBuilder += "\(header)\n（此页为纯图示或空白页，请点击查看原版幻灯片截图）\n\n"
    }
}

try jsonlData.write(to: jsonlURL)
try txtBuilder.write(to: txtURL, atomically: true, encoding: .utf8)
let totalElapsed = Date().timeIntervalSince(startTime)
print(String(format: "Done! Extracted %d/%d non-empty slides in %.1fs.", nonEmptySlides, totalPages * 2, totalElapsed))
