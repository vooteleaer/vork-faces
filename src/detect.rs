//! Faces found on a picture (YuNet) and their embeddings (SFace), with
//! tract: pure Rust, so the service builds static (musl) like the rest of
//! vØrk storage.

use std::sync::Arc;

use image::RgbImage;
use tract_onnx::prelude::*;

use crate::format::Face;

/// The detector's input: a square this many pixels.
const SIDE: usize = 640;
/// Below this score a detection isn't taken for a face.
const MIN_SCORE: f32 = 0.8;
/// Faces smaller than this (pixels, the picture's own) aren't kept: too
/// small to tell who it is.
const MIN_FACE: f32 = 12.0;
/// A picture larger than the detector's input is also looked at in pieces,
/// scaled to at most this on its longest side (two tiles across): a face
/// 25 pixels wide on a group photo is 8 when the whole of it is scaled to 640.
const TILED_SIDE: u32 = 2 * SIDE as u32 - TILE_OVERLAP;
/// How much tiles overlap: a face cut by one tile's edge is whole in the next.
const TILE_OVERLAP: u32 = 96;

type Model = Arc<TypedRunnableModel>;

pub struct Models {
    detector: Model,
    recognizer: Model,
}

/// What the models are: kept with each picture's faces, so a change of model
/// is known to need them found again.
pub const MODEL: &str = "yunet-2023mar+sface-2021dec";

impl Models {
    pub fn load(dir: &std::path::Path) -> Result<Models, String> {
        let load = |file: &str, side: usize| -> TractResult<Model> {
            tract_onnx::onnx()
                .model_for_path(dir.join(file))?
                .with_input_fact(0, f32::fact([1, 3, side, side]).into())?
                .into_optimized()?
                .into_runnable()
        };
        Ok(Models {
            detector: load("yunet.onnx", SIDE).map_err(|e| format!("yunet.onnx in {}: {e}", dir.display()))?,
            recognizer: load("sface.onnx", 112).map_err(|e| format!("sface.onnx in {}: {e}", dir.display()))?,
        })
    }

    /// Every face on `img` (as shown: turned upright already), with its
    /// embedding, best first.
    pub fn faces(&self, img: &RgbImage) -> Result<Vec<Face>, String> {
        let (w, h) = img.dimensions();
        let mut found = self.detect_scaled(img, SIDE as f32 / w.max(h) as f32)?;
        if w.max(h) as usize > SIDE * 3 / 2 {
            // In pieces: the picture at up to TILED_SIDE, cut into squares
            // of SIDE that overlap.
            let scale = (TILED_SIDE as f32 / w.max(h) as f32).min(1.0);
            let (sw, sh) = ((w as f32 * scale) as u32, (h as f32 * scale) as u32);
            let big = image::imageops::resize(img, sw, sh, image::imageops::FilterType::Triangle);
            for y in tiles(sh) {
                for x in tiles(sw) {
                    let tw = (SIDE as u32).min(sw - x);
                    let th = (SIDE as u32).min(sh - y);
                    let tile = image::imageops::crop_imm(&big, x, y, tw, th).to_image();
                    let mut more = self.detect(&tile)?;
                    for f in &mut more {
                        f.bbox = [(f.bbox[0] + x as f32) / scale, (f.bbox[1] + y as f32) / scale, f.bbox[2] / scale, f.bbox[3] / scale];
                        for p in &mut f.kps {
                            *p = [(p[0] + x as f32) / scale, (p[1] + y as f32) / scale];
                        }
                    }
                    found.extend(more);
                }
            }
        }
        found.retain(|f| f.bbox[2].min(f.bbox[3]) >= MIN_FACE);
        let found = suppress(found);
        let mut out = Vec::with_capacity(found.len());
        for f in found {
            let embedding = self.embed(&align(img, &f.kps)).map_err(|e| e.to_string())?;
            out.push(Face {
                bbox: [f.bbox[0] / w as f32, f.bbox[1] / h as f32, (f.bbox[0] + f.bbox[2]) / w as f32, (f.bbox[1] + f.bbox[3]) / h as f32].map(|v| v.clamp(0.0, 1.0)),
                score: f.score,
                kps: f.kps.map(|[x, y]| [(x / w as f32).clamp(0.0, 1.0), (y / h as f32).clamp(0.0, 1.0)]),
                embedding,
            });
        }
        Ok(out)
    }

    /// Faces on `img` scaled by `scale` to fit the detector, in `img`'s pixels.
    fn detect_scaled(&self, img: &RgbImage, scale: f32) -> Result<Vec<Found>, String> {
        let (w, h) = img.dimensions();
        let (sw, sh) = (((w as f32 * scale).round() as u32).clamp(1, SIDE as u32), ((h as f32 * scale).round() as u32).clamp(1, SIDE as u32));
        let small = image::imageops::resize(img, sw, sh, image::imageops::FilterType::Triangle);
        let mut found = self.detect(&small)?;
        for f in &mut found {
            f.bbox = f.bbox.map(|v| v / scale);
            for p in &mut f.kps {
                *p = [p[0] / scale, p[1] / scale];
            }
        }
        Ok(found)
    }

    /// Faces on `img` (at most SIDE × SIDE: padded right and below), in its pixels.
    fn detect(&self, img: &RgbImage) -> Result<Vec<Found>, String> {
        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, SIDE, SIDE));
        for (x, y, p) in img.enumerate_pixels() {
            let (x, y) = (x as usize, y as usize);
            // BGR, 0–255, as OpenCV's FaceDetectorYN gives it.
            input[[0, 0, y, x]] = p[2] as f32;
            input[[0, 1, y, x]] = p[1] as f32;
            input[[0, 2, y, x]] = p[0] as f32;
        }
        let out = self.detector.run(tvec!(Tensor::from(input).into())).map_err(|e| e.to_string())?;
        let view = |i: usize| -> Result<Vec<f32>, String> { Ok(out[i].to_plain_array_view::<f32>().map_err(|e| e.to_string())?.iter().copied().collect()) };
        // Outputs: cls, obj, bbox, kps, each for strides 8, 16 and 32.
        let mut found = Vec::new();
        for (i, stride) in [8usize, 16, 32].into_iter().enumerate() {
            let (cls, obj, bbox, kps) = (view(i)?, view(3 + i)?, view(6 + i)?, view(9 + i)?);
            let cols = SIDE / stride;
            let s = stride as f32;
            for k in 0..cls.len() {
                let score = (cls[k].clamp(0.0, 1.0) * obj[k].clamp(0.0, 1.0)).sqrt();
                if score < MIN_SCORE {
                    continue;
                }
                let (c, r) = ((k % cols) as f32, (k / cols) as f32);
                let (cx, cy) = ((c + bbox[k * 4]) * s, (r + bbox[k * 4 + 1]) * s);
                let (bw, bh) = (bbox[k * 4 + 2].exp() * s, bbox[k * 4 + 3].exp() * s);
                let mut pts = [[0f32; 2]; 5];
                for (j, pt) in pts.iter_mut().enumerate() {
                    *pt = [(c + kps[k * 10 + 2 * j]) * s, (r + kps[k * 10 + 2 * j + 1]) * s];
                }
                found.push(Found { score, bbox: [cx - bw / 2.0, cy - bh / 2.0, bw, bh], kps: pts });
            }
        }
        Ok(found)
    }

    /// Its embedding, unit length: RGB 0–255, as OpenCV's FaceRecognizerSF gives it.
    fn embed(&self, face: &RgbImage) -> TractResult<Vec<f32>> {
        let mut input = tract_ndarray::Array4::<f32>::zeros((1, 3, 112, 112));
        for (x, y, p) in face.enumerate_pixels() {
            for c in 0..3 {
                input[[0, c, y as usize, x as usize]] = p[c] as f32;
            }
        }
        let out = self.recognizer.run(tvec!(Tensor::from(input).into()))?;
        let v: Vec<f32> = out[0].to_plain_array_view::<f32>()?.iter().copied().collect();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        Ok(v.into_iter().map(|x| x / norm).collect())
    }
}

/// A detection: its box (x, y, w, h) and five points (eyes, nose, mouth's
/// corners), in pixels.
#[derive(Debug, Clone)]
struct Found {
    score: f32,
    bbox: [f32; 4],
    kps: [[f32; 2]; 5],
}

/// Where tiles of SIDE start along `len`: as few as cover it with at least
/// TILE_OVERLAP between them, evenly, the last one at the end.
fn tiles(len: u32) -> Vec<u32> {
    let side = SIDE as u32;
    if len <= side {
        return vec![0];
    }
    let n = (len - TILE_OVERLAP).div_ceil(side - TILE_OVERLAP);
    let last = len - side;
    (0..n).map(|i| last * i / (n - 1)).collect()
}

/// One detection per face: the best of those overlapping.
fn suppress(mut found: Vec<Found>) -> Vec<Found> {
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<Found> = Vec::new();
    for f in found {
        if kept.iter().all(|k| overlap(&k.bbox, &f.bbox) < 0.3) {
            kept.push(f);
        }
    }
    kept
}

/// How much two boxes (x, y, w, h) overlap: their intersection over the
/// smaller one (a face found whole and in a tile's edge is one face).
fn overlap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    inter / (a[2] * a[3]).min(b[2] * b[3]).max(1e-6)
}

/// Where ArcFace-style recognizers expect the five points in 112 × 112.
const TEMPLATE: [[f32; 2]; 5] = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];

/// The similarity (scale, turn, shift) taking `src` onto `dst` best, by
/// least squares: (a, b, tx, ty) for x' = a·x − b·y + tx, y' = b·x + a·y + ty.
fn similarity(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> [f32; 4] {
    let mean = |p: &[[f32; 2]; 5]| p.iter().fold([0.0, 0.0], |m, q| [m[0] + q[0] / 5.0, m[1] + q[1] / 5.0]);
    let ([sx, sy], [dx, dy]) = (mean(src), mean(dst));
    let (mut na, mut nb, mut den) = (0.0, 0.0, 0.0);
    for i in 0..5 {
        let (px, py) = (src[i][0] - sx, src[i][1] - sy);
        let (qx, qy) = (dst[i][0] - dx, dst[i][1] - dy);
        na += px * qx + py * qy;
        nb += px * qy - py * qx;
        den += px * px + py * py;
    }
    let (a, b) = (na / den.max(1e-6), nb / den.max(1e-6));
    [a, b, dx - (a * sx - b * sy), dy - (b * sx + a * sy)]
}

/// The face cut out and turned upright, 112 × 112, as the recognizer takes it.
fn align(img: &RgbImage, kps: &[[f32; 2]; 5]) -> RgbImage {
    let [a, b, tx, ty] = similarity(kps, &TEMPLATE);
    let det = (a * a + b * b).max(1e-12);
    let (ia, ib) = (a / det, -b / det);
    let mut out = RgbImage::new(112, 112);
    let (w, h) = img.dimensions();
    for (x, y, p) in out.enumerate_pixels_mut() {
        let (u, v) = (x as f32 - tx, y as f32 - ty);
        let (sx, sy) = (ia * u - ib * v, ib * u + ia * v);
        if sx < 0.0 || sy < 0.0 || sx >= (w - 1) as f32 || sy >= (h - 1) as f32 {
            continue;
        }
        let (x0, y0) = (sx as u32, sy as u32);
        let (fx, fy) = (sx - x0 as f32, sy - y0 as f32);
        for c in 0..3 {
            let g = |xx, yy| img.get_pixel(xx, yy)[c] as f32;
            let top = g(x0, y0) * (1.0 - fx) + g(x0 + 1, y0) * fx;
            let bottom = g(x0, y0 + 1) * (1.0 - fx) + g(x0 + 1, y0 + 1) * fx;
            p[c] = (top * (1.0 - fy) + bottom * fy).round() as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_and_overlap() {
        assert_eq!(tiles(500), [0]);
        assert_eq!(tiles(TILED_SIDE), [0, 544], "two across");
        assert_eq!(tiles(789), [0, 149]);
        assert_eq!(tiles(1920), [0, 426, 853, 1280]);
    }

    #[test]
    fn similarity_of_the_template_to_itself_is_none() {
        let [a, b, tx, ty] = similarity(&TEMPLATE, &TEMPLATE);
        assert!((a - 1.0).abs() < 1e-4 && b.abs() < 1e-4 && tx.abs() < 1e-3 && ty.abs() < 1e-3);
        // Twice the size, shifted: halved back.
        let big = TEMPLATE.map(|[x, y]| [x * 2.0 + 10.0, y * 2.0 + 5.0]);
        let [a, b, ..] = similarity(&big, &TEMPLATE);
        assert!((a - 0.5).abs() < 1e-4 && b.abs() < 1e-4);
    }

    #[test]
    fn a_face_found_twice_is_one() {
        let f = |score, x| Found { score, bbox: [x, 10.0, 20.0, 20.0], kps: [[0.0; 2]; 5] };
        let kept = suppress(vec![f(0.9, 10.0), f(0.95, 12.0), f(0.85, 100.0)]);
        assert_eq!(kept.iter().map(|k| k.score).collect::<Vec<_>>(), [0.95, 0.85]);
    }
}
