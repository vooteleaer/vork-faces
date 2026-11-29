//! A picture's faces as a record of the faces library keeps them: its
//! content, in this format (little-endian):
//!
//! ```text
//! "VFC1"                 magic and version
//! u16 n                  how many faces
//! u16 d                  the length of each embedding (128 for SFace)
//! n × {
//!   f32 x1, y1, x2, y2   its box, fractions (0–1) of the picture as shown
//!   f32 score            how sure the detector was
//!   f32 × 10             eyes, nose, mouth's corners: x, y, fractions as the box
//!   f32 × d              its embedding, unit length
//! }
//! ```
//!
//! Embeddings say who a face is (one person's are near each other): they
//! are biometric, kept in a library of their own that only the nodes doing
//! this hold, not with the photos.

#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    pub bbox: [f32; 4],
    pub score: f32,
    pub kps: [[f32; 2]; 5],
    pub embedding: Vec<f32>,
}

const MAGIC: &[u8; 4] = b"VFC1";

pub fn encode(faces: &[Face]) -> Vec<u8> {
    let d = faces.first().map_or(0, |f| f.embedding.len());
    let mut v = Vec::with_capacity(8 + faces.len() * (15 + d) * 4);
    v.extend_from_slice(MAGIC);
    v.extend_from_slice(&(faces.len() as u16).to_le_bytes());
    v.extend_from_slice(&(d as u16).to_le_bytes());
    for f in faces {
        let score = [f.score];
        let nums = f.bbox.iter().chain(score.iter()).chain(f.kps.iter().flatten()).chain(f.embedding.iter().take(d));
        for x in nums {
            v.extend_from_slice(&x.to_le_bytes());
        }
        // An embedding shorter than the first (never, with one model): zeros.
        for _ in f.embedding.len()..d {
            v.extend_from_slice(&0f32.to_le_bytes());
        }
    }
    v
}

pub fn decode(b: &[u8]) -> Result<Vec<Face>, String> {
    if b.len() < 8 || &b[..4] != MAGIC {
        return Err("not a faces record (VFC1)".into());
    }
    let n = u16::from_le_bytes([b[4], b[5]]) as usize;
    let d = u16::from_le_bytes([b[6], b[7]]) as usize;
    let each = (15 + d) * 4;
    if b.len() != 8 + n * each {
        return Err(format!("faces record of {} bytes, not {}", b.len(), 8 + n * each));
    }
    let f32_at = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    Ok((0..n)
        .map(|k| {
            let at = 8 + k * each;
            let num = |j: usize| f32_at(at + j * 4);
            Face {
                bbox: [num(0), num(1), num(2), num(3)],
                score: num(4),
                kps: [[num(5), num(6)], [num(7), num(8)], [num(9), num(10)], [num(11), num(12)], [num(13), num(14)]],
                embedding: (0..d).map(|j| num(15 + j)).collect(),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let f = Face { bbox: [0.1, 0.2, 0.3, 0.4], score: 0.9, kps: [[0.15, 0.25]; 5], embedding: vec![0.6, 0.8] };
        let b = encode(&[f.clone(), f.clone()]);
        assert_eq!(b.len(), 8 + 2 * 17 * 4);
        assert_eq!(decode(&b).unwrap(), [f.clone(), f]);
        assert_eq!(decode(&encode(&[])).unwrap(), []);
        assert!(decode(b"VFC1\x01\x00\x02\x00").is_err(), "too short");
    }
}
