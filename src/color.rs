//! Conversions between RGB and YUV, the colour space webcams and video encoders use and the one
//! the pipeline works in. The pipeline uses one fixed [`YuvEncoding`] for all of them.
//!
//! Only the matrix and the range differ between the encodings; transfer functions and colour
//! primaries are left as they are.

/// How the Y, U and V values of NV12 frames encode RGB: the matrix coefficients (BT.601 or
/// BT.709) and the range.
///
/// Limited range ("TV", "studio", "video" or "MPEG" range) puts black at Y = 16 and white at
/// Y = 235, the chroma at 16..=240; full range ("PC" or "JPEG" range) uses 0..=255. Most
/// webcams deliver BT.601 limited range at small sizes; HD cameras and encoders often
/// negotiate BT.709. Pick what the frames carry, so the model sees the right colours and
/// background images keep theirs: with [`Effects::set_encoding`](crate::Effects::set_encoding)
/// or [`Pipeline::with_encoding`](crate::Pipeline::with_encoding).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum YuvEncoding {
    /// BT.601 matrix, limited range (the default).
    #[default]
    Bt601Limited,
    /// BT.601 matrix, full range.
    Bt601Full,
    /// BT.709 matrix, limited range.
    Bt709Limited,
    /// BT.709 matrix, full range.
    Bt709Full,
}

/// The conversion coefficients of one [`YuvEncoding`], worked out once per pipeline.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Matrix {
    /// RGB (0..=255) → Y, U, V without the offsets.
    y: [f32; 3],
    u: [f32; 3],
    v: [f32; 3],
    /// Code value of black (16 or 0).
    y_offset: f32,
    /// Code value range → 0..=255: 255 / 219 and 255 / 224 for limited range, 1 for full.
    y_gain: f32,
    c_gain: f32,
    /// Chroma terms of YUV → RGB.
    r_v: f32,
    g_u: f32,
    g_v: f32,
    b_u: f32,
}

impl Matrix {
    pub(crate) fn new(encoding: YuvEncoding) -> Self {
        let (kr, kb) = match encoding {
            YuvEncoding::Bt601Limited | YuvEncoding::Bt601Full => (0.299, 0.114),
            YuvEncoding::Bt709Limited | YuvEncoding::Bt709Full => (0.2126, 0.0722),
        };
        let (y_offset, y_scale, c_scale) = match encoding {
            YuvEncoding::Bt601Limited | YuvEncoding::Bt709Limited => {
                (16.0, 219.0 / 255.0, 224.0 / 255.0)
            }
            YuvEncoding::Bt601Full | YuvEncoding::Bt709Full => (0.0, 1.0, 1.0),
        };
        let kg = 1.0 - kr - kb;
        // Cb = (B - Y') / (2 (1 - Kb)), Cr = (R - Y') / (2 (1 - Kr)).
        let (cb, cr) = (2.0 * (1.0 - kb), 2.0 * (1.0 - kr));
        Self {
            y: [kr * y_scale, kg * y_scale, kb * y_scale],
            u: [
                -kr / cb * c_scale,
                -kg / cb * c_scale,
                (1.0 - kb) / cb * c_scale,
            ],
            v: [
                (1.0 - kr) / cr * c_scale,
                -kg / cr * c_scale,
                -kb / cr * c_scale,
            ],
            y_offset,
            y_gain: 1.0 / y_scale,
            c_gain: 1.0 / c_scale,
            r_v: cr,
            g_u: -kb * cb / kg,
            g_v: -kr * cr / kg,
            b_u: cb,
        }
    }

    /// RGB → YUV for one pixel, unrounded.
    #[inline]
    fn rgb_to_yuv_f32(&self, r: u8, g: u8, b: u8) -> (f32, f32, f32) {
        let (r, g, b) = (f32::from(r), f32::from(g), f32::from(b));
        let dot = |k: [f32; 3]| k[0] * r + k[1] * g + k[2] * b;
        (
            self.y_offset + dot(self.y),
            128.0 + dot(self.u),
            128.0 + dot(self.v),
        )
    }

    /// YUV code values → RGB, unclamped, in the scale of the input (`one` is the code value
    /// 255 in that scale: 255 for bytes, 1 for values in 0..=1).
    #[inline]
    pub(crate) fn yuv_to_rgb_f32(&self, y: f32, u: f32, v: f32, one: f32) -> [f32; 3] {
        let half = 128.0 / 255.0 * one;
        let y = (y - self.y_offset / 255.0 * one) * self.y_gain;
        let u = (u - half) * self.c_gain;
        let v = (v - half) * self.c_gain;
        [
            y + self.r_v * v,
            y + self.g_u * u + self.g_v * v,
            y + self.b_u * u,
        ]
    }

    /// YUV → RGB for one pixel.
    #[inline]
    pub(crate) fn yuv_to_rgb(&self, y: u8, u: u8, v: u8) -> [u8; 3] {
        self.yuv_to_rgb_f32(f32::from(y), f32::from(u), f32::from(v), 255.0)
            .map(to_u8)
    }
}

#[inline]
fn to_u8(value: f32) -> u8 {
    (value + 0.5).clamp(0.0, 255.0) as u8
}

/// Converts packed RGB(A) pixels (`bpp` bytes each, RGB first) of `w × h` into NV12 (`y` then
/// interleaved `uv`). Chroma is the mean of each 2×2 block. Each pixel is converted once, in
/// one pass over the block rows; allocates nothing.
pub(crate) fn packed_to_nv12(
    matrix: &Matrix,
    src: &[u8],
    bpp: usize,
    w: usize,
    h: usize,
    nv12: &mut [u8],
) {
    let (y_plane, uv_plane) = nv12.split_at_mut(w * h);
    for cy in 0..h / 2 {
        let (top, bottom) = y_plane[cy * 2 * w..][..2 * w].split_at_mut(w);
        let uv = &mut uv_plane[cy * w..][..w];
        let src_top = &src[cy * 2 * w * bpp..][..w * bpp];
        let src_bottom = &src[(cy * 2 + 1) * w * bpp..][..w * bpp];
        for cx in 0..w / 2 {
            let (mut su, mut sv) = (0.0, 0.0);
            for (row, out) in [(src_top, &mut *top), (src_bottom, &mut *bottom)] {
                for x in [cx * 2, cx * 2 + 1] {
                    let px = &row[x * bpp..x * bpp + 3];
                    let (y, u, v) = matrix.rgb_to_yuv_f32(px[0], px[1], px[2]);
                    out[x] = to_u8(y);
                    su += u;
                    sv += v;
                }
            }
            uv[cx * 2] = to_u8(su * 0.25);
            uv[cx * 2 + 1] = to_u8(sv * 0.25);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [YuvEncoding; 4] = [
        YuvEncoding::Bt601Limited,
        YuvEncoding::Bt601Full,
        YuvEncoding::Bt709Limited,
        YuvEncoding::Bt709Full,
    ];

    fn rgb_to_yuv(matrix: &Matrix, r: u8, g: u8, b: u8) -> (u8, u8, u8) {
        let (y, u, v) = matrix.rgb_to_yuv_f32(r, g, b);
        (to_u8(y), to_u8(u), to_u8(v))
    }

    #[test]
    fn converts_white_and_black_to_the_range() {
        for encoding in ALL {
            let matrix = Matrix::new(encoding);
            let (black, white) = match encoding {
                YuvEncoding::Bt601Limited | YuvEncoding::Bt709Limited => (16, 235),
                _ => (0, 255),
            };
            assert_eq!(rgb_to_yuv(&matrix, 255, 255, 255), (white, 128, 128));
            assert_eq!(rgb_to_yuv(&matrix, 0, 0, 0), (black, 128, 128));
        }
    }

    #[test]
    fn round_trips_within_rounding() {
        for encoding in ALL {
            let matrix = Matrix::new(encoding);
            for rgb in [[0, 255, 0], [200, 30, 90], [12, 140, 250], [128, 128, 128]] {
                let (y, u, v) = rgb_to_yuv(&matrix, rgb[0], rgb[1], rgb[2]);
                let back = matrix.yuv_to_rgb(y, u, v);
                for (a, b) in rgb.iter().zip(back) {
                    assert!(
                        a.abs_diff(b) <= 3,
                        "{encoding:?} {rgb:?} came back as {back:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn packs_rgba_into_nv12() {
        let (w, h) = (4, 2);
        let rgba: Vec<u8> = (0..w * h).flat_map(|_| [0, 255, 0, 7]).collect();
        let mut nv12 = vec![0u8; w * h * 3 / 2];
        packed_to_nv12(
            &Matrix::new(YuvEncoding::default()),
            &rgba,
            4,
            w,
            h,
            &mut nv12,
        );
        assert!(nv12[..w * h].iter().all(|&y| y == 145));
        assert_eq!(&nv12[w * h..], &[54, 34, 54, 34]);
    }
}
