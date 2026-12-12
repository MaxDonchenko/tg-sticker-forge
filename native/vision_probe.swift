// vision_probe — a tiny long-running helper around Apple's Vision framework.
//
// Reads lines "<id>\t<path>" from stdin. For every image it:
//   * decodes it (HEIC/JPEG/PNG/...) with EXIF orientation applied,
//   * writes an oriented preview JPEG  <out>/<id>.jpg   (longest side = maxDim),
//   * runs on-device Vision requests (subject lifting, aesthetics, faces,
//     animals, humans, saliency, scene labels),
//   * writes the soft foreground mask   <out>/<id>_mask.png (8-bit, preview size)
//     and the instance label map        <out>/<id>_inst.png (pixel = instance id),
//   * prints one JSON line with all measurements to stdout.
//
// Everything runs locally, nothing leaves the machine.
// Build: swiftc -O native/vision_probe.swift -o bin/vision_probe

import CoreImage
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

setvbuf(stdout, nil, _IOLBF, 0)

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write("usage: vision_probe <out_dir> [maxDim=1600]\n".data(using: .utf8)!)
    exit(2)
}
let outDir = URL(fileURLWithPath: args[1], isDirectory: true)
let maxDim = args.count >= 3 ? Int(args[2]) ?? 1600 : 1600
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

// MARK: - helpers

func rectDict(_ r: CGRect) -> [String: Double] {
    // Vision uses a normalized bottom-left origin; convert to top-left.
    return ["x": Double(r.origin.x), "y": Double(1 - r.origin.y - r.size.height),
            "w": Double(r.size.width), "h": Double(r.size.height)]
}

func writeImage(_ image: CGImage, to url: URL, type: UTType, quality: Double? = nil) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type.identifier as CFString, 1, nil) else { return false }
    var props: [CFString: Any] = [:]
    if let q = quality { props[kCGImageDestinationLossyCompressionQuality] = q }
    CGImageDestinationAddImage(dest, image, props as CFDictionary)
    return CGImageDestinationFinalize(dest)
}

/// Converts a one-channel CVPixelBuffer (Float32 or UInt8) into an 8-bit grayscale CGImage.
func grayImage(from buffer: CVPixelBuffer, scaleFloat: Bool) -> CGImage? {
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer)
    let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
    guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
    var out = [UInt8](repeating: 0, count: w * h)
    let fmt = CVPixelBufferGetPixelFormatType(buffer)
    for y in 0..<h {
        let row = base.advanced(by: y * rowBytes)
        if fmt == kCVPixelFormatType_OneComponent32Float {
            let p = row.assumingMemoryBound(to: Float32.self)
            for x in 0..<w {
                let v = scaleFloat ? p[x] * 255 : p[x]
                out[y * w + x] = UInt8(max(0, min(255, v.rounded())))
            }
        } else {
            let p = row.assumingMemoryBound(to: UInt8.self)
            for x in 0..<w { out[y * w + x] = p[x] }
        }
    }
    let cs = CGColorSpaceCreateDeviceGray()
    guard let provider = CGDataProvider(data: Data(out) as CFData) else { return nil }
    return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                   space: cs, bitmapInfo: CGBitmapInfo(rawValue: 0), provider: provider,
                   decode: nil, shouldInterpolate: false, intent: .defaultIntent)
}

// MARK: - per-image processing

func probe(id: String, path: String) -> [String: Any] {
    var result: [String: Any] = ["id": id, "path": path, "ok": false]
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        result["error"] = "cannot open"; return result
    }
    let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any] ?? [:]
    result["src_width"] = props[kCGImagePropertyPixelWidth] as? Int ?? 0
    result["src_height"] = props[kCGImagePropertyPixelHeight] as? Int ?? 0
    result["uti"] = CGImageSourceGetType(src) as String? ?? ""
    var meta: [String: Any] = [:]
    if let tiff = props[kCGImagePropertyTIFFDictionary] as? [CFString: Any] {
        meta["make"] = tiff[kCGImagePropertyTIFFMake] as? String ?? ""
        meta["model"] = tiff[kCGImagePropertyTIFFModel] as? String ?? ""
        meta["software"] = tiff[kCGImagePropertyTIFFSoftware] as? String ?? ""
    }
    if let exif = props[kCGImagePropertyExifDictionary] as? [CFString: Any] {
        meta["date"] = exif[kCGImagePropertyExifDateTimeOriginal] as? String ?? ""
        meta["user_comment"] = exif[kCGImagePropertyExifUserComment] as? String ?? ""
        meta["lens"] = exif[kCGImagePropertyExifLensModel] as? String ?? ""
    }
    result["meta"] = meta

    let opts: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceCreateThumbnailWithTransform: true,   // apply EXIF orientation
        kCGImageSourceThumbnailMaxPixelSize: maxDim,
    ]
    guard let img = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
        result["error"] = "cannot decode"; return result
    }
    result["width"] = img.width
    result["height"] = img.height
    let previewURL = outDir.appendingPathComponent("\(id).jpg")
    _ = writeImage(img, to: previewURL, type: .jpeg, quality: 0.9)
    result["preview"] = previewURL.path

    let handler = VNImageRequestHandler(cgImage: img, options: [:])
    let fg = VNGenerateForegroundInstanceMaskRequest()
    let faces = VNDetectFaceCaptureQualityRequest()
    let animals = VNRecognizeAnimalsRequest()
    let humans = VNDetectHumanRectanglesRequest()
    humans.upperBodyOnly = false
    let saliency = VNGenerateAttentionBasedSaliencyImageRequest()
    let classify = VNClassifyImageRequest()
    var requests: [VNRequest] = [fg, faces, animals, humans, saliency, classify]
    var aesthetics: VNRequest? = nil
    if #available(macOS 15.0, *) {
        let a = VNCalculateImageAestheticsScoresRequest()
        aesthetics = a
        requests.append(a)
    }
    do { try handler.perform(requests) } catch {
        result["error"] = "vision: \(error.localizedDescription)"; return result
    }

    // Subject lifting (foreground instances) — works for people AND pets.
    var instanceCount = 0
    if let obs = fg.results?.first {
        instanceCount = obs.allInstances.count
        if let soft = try? obs.generateScaledMaskForImage(forInstances: obs.allInstances, from: handler),
           let maskImg = grayImage(from: soft, scaleFloat: true) {
            let mURL = outDir.appendingPathComponent("\(id)_mask.png")
            if writeImage(maskImg, to: mURL, type: .png) { result["mask"] = mURL.path }
        }
        if let instImg = grayImage(from: obs.instanceMask, scaleFloat: false) {
            let iURL = outDir.appendingPathComponent("\(id)_inst.png")
            if writeImage(instImg, to: iURL, type: .png) { result["inst"] = iURL.path }
        }
    }
    result["instances"] = instanceCount

    result["faces"] = (faces.results ?? []).map { f -> [String: Any] in
        var d: [String: Any] = ["box": rectDict(f.boundingBox), "quality": Double(f.faceCaptureQuality ?? 0)]
        if let r = f.roll { d["roll"] = r.doubleValue }
        if let y = f.yaw { d["yaw"] = y.doubleValue }
        return d
    }
    result["animals"] = (animals.results ?? []).map { a -> [String: Any] in
        ["box": rectDict(a.boundingBox), "label": a.labels.first?.identifier ?? "",
         "conf": Double(a.labels.first?.confidence ?? 0)]
    }
    result["humans"] = (humans.results ?? []).map { h -> [String: Any] in
        ["box": rectDict(h.boundingBox), "conf": Double(h.confidence)]
    }
    if let s = saliency.results?.first {
        result["salient"] = (s.salientObjects ?? []).map { rectDict($0.boundingBox) }
    }
    result["labels"] = (classify.results ?? [])
        .filter { $0.confidence > 0.25 }
        .prefix(12)
        .map { ["id": $0.identifier, "conf": Double($0.confidence)] as [String: Any] }
    if #available(macOS 15.0, *), let a = aesthetics as? VNCalculateImageAestheticsScoresRequest,
       let o = a.results?.first {
        result["aesthetics"] = Double(o.overallScore)
        result["utility"] = o.isUtility
    }
    result["ok"] = true
    return result
}

// MARK: - main loop

while let line = readLine() {
    let parts = line.split(separator: "\t", maxSplits: 1).map(String.init)
    guard parts.count == 2 else { continue }
    autoreleasepool {
        let r = probe(id: parts[0], path: parts[1])
        if let data = try? JSONSerialization.data(withJSONObject: r, options: []),
           let s = String(data: data, encoding: .utf8) {
            print(s)
        } else {
            print("{\"id\":\"\(parts[0])\",\"ok\":false,\"error\":\"json\"}")
        }
    }
}
