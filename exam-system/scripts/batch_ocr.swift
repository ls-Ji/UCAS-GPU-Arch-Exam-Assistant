import AppKit
import CoreGraphics
import Foundation
import ImageIO
import PDFKit
import Vision

struct PageInput {
    let globalIndex: Int
    let sourceName: String
    let pdfPath: String?
    let pdfPageIndex: Int // 1-based for CGPDFDocument, 0-based for PDFKit is pdfPageIndex - 1
    let imagePath: String?
}

struct OCRPageResult: Codable {
    let page_num: Int
    let source_name: String
    let image_file: String
    let source_mode: String
    let has_visual_gap: Bool
    let text: String
}

struct OCRBatchOutput: Codable {
    let page_count: Int
    let elapsed_sec: Double
    let pages: [OCRPageResult]
}

struct TextBox {
    let text: String
    let minX: CGFloat
    let maxX: CGFloat
    let minY: CGFloat
    let maxY: CGFloat
    var midY: CGFloat { (minY + maxY) * 0.5 }
    var height: CGFloat { maxY - minY }
}

func renderCGPDFPage(_ page: CGPDFPage, maxSide: CGFloat = 1600.0) -> CGImage? {
    let crop = page.getBoxRect(.cropBox)
    guard crop.width > 0, crop.height > 0, crop.width.isFinite, crop.height.isFinite else {
        return nil
    }
    let longest = max(crop.width, crop.height)
    let scale = longest > maxSide ? (maxSide / longest) : min(2.0, maxSide / max(1.0, longest))
    let width = max(1, Int((crop.width * scale).rounded()))
    let height = max(1, Int((crop.height * scale).rounded()))
    guard let ctx = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
    ) else { return nil }
    ctx.setFillColor(CGColor(gray: 1.0, alpha: 1.0))
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
    ctx.interpolationQuality = .high
    ctx.scaleBy(x: scale, y: scale)
    ctx.translateBy(x: -crop.origin.x, y: -crop.origin.y)
    ctx.drawPDFPage(page)
    return ctx.makeImage()
}

func loadAndDownscaleImage(at url: URL, maxSide: CGFloat = 1600.0) -> CGImage? {
    if let src = CGImageSourceCreateWithURL(url as CFURL, nil) {
        let opts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: Int(maxSide)
        ]
        if let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) {
            // Render onto white background in case of transparent PNG screenshots
            let w = thumb.width
            let h = thumb.height
            if let ctx = CGContext(
                data: nil,
                width: w,
                height: h,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) {
                ctx.setFillColor(CGColor(gray: 1.0, alpha: 1.0))
                ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
                ctx.draw(thumb, in: CGRect(x: 0, y: 0, width: w, height: h))
                if let out = ctx.makeImage() {
                    return out
                }
            }
            return thumb
        }
    }
    guard let nsImg = NSImage(contentsOf: url),
          let cgImg = nsImg.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return nil
    }
    return cgImg
}

func saveJPEG(_ image: CGImage, to url: URL, quality: CGFloat = 0.82) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil) else {
        return false
    }
    let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
    CGImageDestinationAddImage(dest, image, opts as CFDictionary)
    return CGImageDestinationFinalize(dest)
}

let sideBySideOptionRegex = try! NSRegularExpression(
    pattern: #"^(?:\([B-Hb-h]\)|\[[B-Hb-h]\]|[B-H][.、．)\]])(?:\s|$)"#
)

func isSideOptionStart(_ s: String) -> Bool {
    let range = NSRange(s.startIndex..<s.endIndex, in: s)
    return sideBySideOptionRegex.firstMatch(in: s, options: [], range: range) != nil
}

func recognizeOrderedText(_ image: CGImage) -> (text: String, hasVisualGap: Bool, charCount: Int) {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["zh-Hans", "en-US"]
    req.usesLanguageCorrection = false

    do {
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([req])
    } catch {
        return ("", false, 0)
    }

    let boxes: [TextBox] = (req.results ?? []).compactMap { obs in
        guard let top = obs.topCandidates(1).first, top.confidence >= 0.25 else { return nil }
        let trimmed = top.string.trimmingCharacters(in: .newlines)
        guard !trimmed.isEmpty else { return nil }
        let bb = obs.boundingBox
        return TextBox(
            text: trimmed,
            minX: bb.minX,
            maxX: bb.maxX,
            minY: bb.minY,
            maxY: bb.maxY
        )
    }

    guard !boxes.isEmpty else {
        return ("", true, 0)
    }

    // Sort top-to-bottom (Vision origin is bottom-left, so higher midY is higher on page)
    let sortedByY = boxes.sorted {
        if abs($0.midY - $1.midY) > 0.004 {
            return $0.midY > $1.midY
        }
        return $0.minX < $1.minX
    }

    var rows: [[TextBox]] = []
    for box in sortedByY {
        if rows.isEmpty {
            rows.append([box])
            continue
        }
        let lastIdx = rows.count - 1
        let rowBoxes = rows[lastIdx]
        let avgMidY = rowBoxes.reduce(CGFloat(0)) { $0 + $1.midY } / CGFloat(rowBoxes.count)
        let avgHeight = rowBoxes.reduce(CGFloat(0)) { $0 + $1.height } / CGFloat(rowBoxes.count)
        let tol = max(0.007, min(box.height, avgHeight) * 0.52)
        if abs(box.midY - avgMidY) <= tol {
            rows[lastIdx].append(box)
        } else {
            rows.append([box])
        }
    }

    // Estimate page left text margin (15th percentile of row left edges)
    let rowMinXs = rows.compactMap { r in r.map(\.minX).min() }.sorted()
    let leftMargin: CGFloat = rowMinXs.isEmpty ? 0.08 : rowMinXs[min(rowMinXs.count - 1, max(0, rowMinXs.count / 7))]

    var lines: [String] = []
    var hasVisualGap = false
    var prevRowMinY: CGFloat? = nil

    for rawRow in rows {
        let row = rawRow.sorted { $0.minX < $1.minX }
        guard let first = row.first else { continue }
        let rowMaxY = row.map(\.maxY).max() ?? first.maxY
        let rowMinY = row.map(\.minY).min() ?? first.minY

        if let prevMinY = prevRowMinY {
            // Large empty vertical gap (> 15% of page height) inside content region often indicates a figure/diagram
            let vGap = prevMinY - rowMaxY
            if vGap > 0.15 && rowMaxY > 0.12 && prevMinY < 0.90 {
                hasVisualGap = true
            }
        }
        prevRowMinY = rowMinY

        let deltaX = first.minX - leftMargin
        var indent = ""
        if deltaX > 0.10 {
            indent = "        "
        } else if deltaX > 0.065 {
            indent = "    "
        } else if deltaX > 0.035 {
            indent = "  "
        }

        var currentLine = indent + first.text
        for idx in 1..<row.count {
            let prev = row[idx - 1]
            let curr = row[idx]
            let gap = curr.minX - prev.maxX
            let prevTrim = prev.text.trimmingCharacters(in: .whitespaces)
            let prevLooksCode = prevTrim.hasSuffix("//") || prevTrim.hasSuffix("=") || prevTrim.hasSuffix("(") || prevTrim.hasSuffix(",")
            if !prevLooksCode && gap > 0.015 && isSideOptionStart(curr.text) {
                lines.append(currentLine)
                currentLine = curr.text
            } else if gap > 0.06 {
                currentLine += "    " + curr.text
            } else {
                currentLine += " " + curr.text
            }
        }
        lines.append(currentLine)
    }

    let joined = lines.joined(separator: "\n")
    let nonSpaceCount = joined.unicodeScalars.filter { !CharacterSet.whitespacesAndNewlines.contains($0) }.count
    return (joined, hasVisualGap, nonSpaceCount)
}

// CLI: batch-ocr <out_dir> <input1> [<input2> ...]
guard CommandLine.arguments.count >= 3 else {
    FileHandle.standardError.write(Data("Usage: batch-ocr <out_dir> <file1> [<file2> ...]\n".utf8))
    exit(1)
}

let startTime = Date()
let outDir = URL(fileURLWithPath: CommandLine.arguments[1])
let pagesDir = outDir.appendingPathComponent("pages")
try FileManager.default.createDirectory(at: pagesDir, withIntermediateDirectories: true)

var inputs: [PageInput] = []
var nextGlobal = 1

for argIdx in 2..<CommandLine.arguments.count {
    let path = CommandLine.arguments[argIdx]
    let url = URL(fileURLWithPath: path)
    let baseName = url.lastPathComponent
    if url.pathExtension.lowercased() == "pdf" {
        guard let doc = CGPDFDocument(url as CFURL) else {
            FileHandle.standardError.write(Data("Cannot open PDF: \(path)\n".utf8))
            continue
        }
        let n = doc.numberOfPages
        for p in 1...max(1, n) where n > 0 {
            inputs.append(PageInput(
                globalIndex: nextGlobal,
                sourceName: "\(baseName)#P\(p)",
                pdfPath: path,
                pdfPageIndex: p,
                imagePath: nil
            ))
            nextGlobal += 1
        }
    } else {
        inputs.append(PageInput(
            globalIndex: nextGlobal,
            sourceName: baseName,
            pdfPath: nil,
            pdfPageIndex: 0,
            imagePath: path
        ))
        nextGlobal += 1
    }
}

let totalPages = inputs.count
if totalPages == 0 {
    let empty = OCRBatchOutput(page_count: 0, elapsed_sec: 0.0, pages: [])
    let data = try JSONEncoder().encode(empty)
    try data.write(to: outDir.appendingPathComponent("ocr_result.json"))
    print(String(data: data, encoding: .utf8)!)
    exit(0)
}

let workers = min(6, totalPages)
var results = Array<OCRPageResult?>(repeating: nil, count: totalPages)
let lock = NSLock()

DispatchQueue.concurrentPerform(iterations: workers) { workerIdx in
    // Per-worker PDF caches so CGPDFDocument / PDFDocument are never shared across threads
    var cgPdfCache: [String: CGPDFDocument] = [:]
    var pdfKitCache: [String: PDFDocument] = [:]

    var idx = workerIdx
    while idx < totalPages {
        autoreleasepool {
            let item = inputs[idx]
            let imgFileName = String(format: "page_%04d.jpg", item.globalIndex)
            let imgOutURL = pagesDir.appendingPathComponent(imgFileName)

            var cgImg: CGImage? = nil
            var pdfEmbeddedText = ""

            if let pdfPath = item.pdfPath {
                let pdfURL = URL(fileURLWithPath: pdfPath)
                if cgPdfCache[pdfPath] == nil {
                    cgPdfCache[pdfPath] = CGPDFDocument(pdfURL as CFURL)
                }
                if pdfKitCache[pdfPath] == nil {
                    pdfKitCache[pdfPath] = PDFDocument(url: pdfURL)
                }
                if let cgDoc = cgPdfCache[pdfPath], let cgPage = cgDoc.page(at: item.pdfPageIndex) {
                    cgImg = renderCGPDFPage(cgPage, maxSide: 1600.0)
                }
                if let pkDoc = pdfKitCache[pdfPath], let pkPage = pkDoc.page(at: item.pdfPageIndex - 1) {
                    pdfEmbeddedText = (pkPage.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                }
            } else if let imgPath = item.imagePath {
                cgImg = loadAndDownscaleImage(at: URL(fileURLWithPath: imgPath), maxSide: 1600.0)
            }

            var savedFile = ""
            var finalText = ""
            var mode = "empty"
            var hasGap = false

            if let img = cgImg {
                if saveJPEG(img, to: imgOutURL, quality: 0.82) {
                    savedFile = imgFileName
                }
                let visionRes = recognizeOrderedText(img)
                hasGap = visionRes.hasVisualGap
                let pdfNonSpace = pdfEmbeddedText.unicodeScalars.filter { !CharacterSet.whitespacesAndNewlines.contains($0) }.count

                // Prefer native embedded PDF text if it captures at least 78% of Vision's characters
                // (avoids OCR symbol typos in code while still catching image-embedded screenshots!)
                if pdfNonSpace >= 80 && Double(pdfNonSpace) >= Double(max(1, visionRes.charCount)) * 0.78 {
                    finalText = pdfEmbeddedText
                    mode = "pdf_text"
                } else {
                    finalText = visionRes.text
                    mode = "vision_ocr"
                }
            } else if !pdfEmbeddedText.isEmpty {
                finalText = pdfEmbeddedText
                mode = "pdf_text"
            }

            let res = OCRPageResult(
                page_num: item.globalIndex,
                source_name: item.sourceName,
                image_file: savedFile,
                source_mode: mode,
                has_visual_gap: hasGap,
                text: finalText
            )
            lock.lock()
            results[idx] = res
            lock.unlock()
        }
        idx += workers
    }
}

let ordered = results.compactMap { $0 }
let elapsed = round(Date().timeIntervalSince(startTime) * 1000.0) / 1000.0
let payload = OCRBatchOutput(page_count: ordered.count, elapsed_sec: elapsed, pages: ordered)
let encoder = JSONEncoder()
let jsonData = try encoder.encode(payload)
try jsonData.write(to: outDir.appendingPathComponent("ocr_result.json"))
FileHandle.standardOutput.write(jsonData)
FileHandle.standardOutput.write(Data("\n".utf8))
