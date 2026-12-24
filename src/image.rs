/*
 * // Copyright (c) Radzivon Bartoshyk 5/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

use crate::util::{EncodeError, try_vec};

#[derive(Clone)]
pub(crate) struct Plane<T> {
    data: Vec<T>,
    xsize: usize,
    /// Full image height. A band slab (see [`Plane::new_band`]) stores
    /// only rows `y_offset..y_offset + stored_rows` but still reports
    /// the full height, so bounds clamping against `ysize()` matches
    /// the whole image; `row`/`row_mut` take absolute image rows.
    ysize: usize,
    y_offset: usize,
}

impl<T: Copy + Default> Plane<T> {
    pub(crate) fn new(xsize: usize, ysize: usize) -> Self {
        Self {
            data: vec![T::default(); xsize * ysize],
            xsize,
            ysize,
            y_offset: 0,
        }
    }

    /// A horizontal band slab of a taller image: `stored_rows` rows
    /// starting at absolute row `y_offset`, reporting `full_ysize`.
    pub(crate) fn new_band(
        xsize: usize,
        full_ysize: usize,
        y_offset: usize,
        stored_rows: usize,
    ) -> Self {
        debug_assert!(y_offset + stored_rows <= full_ysize);
        Self {
            data: vec![T::default(); xsize * stored_rows],
            xsize,
            ysize: full_ysize,
            y_offset,
        }
    }

    #[cfg(test)]
    pub(crate) fn new_fill(xsize: usize, ysize: usize, val: T) -> Self {
        Self {
            data: vec![val; xsize * ysize],
            xsize,
            ysize,
            y_offset: 0,
        }
    }

    pub(crate) fn try_new(xsize: usize, ysize: usize) -> Result<Self, EncodeError> {
        Self::try_new_fill(xsize, ysize, T::default())
    }

    pub(crate) fn try_new_fill(xsize: usize, ysize: usize, val: T) -> Result<Self, EncodeError> {
        let len = xsize
            .checked_mul(ysize)
            .ok_or(EncodeError::AllocationFailed { size: usize::MAX })?;
        Ok(Self {
            data: try_vec![val; len]?,
            xsize,
            ysize,
            y_offset: 0,
        })
    }

    #[cfg(feature = "extraslow")]
    fn resize(&mut self, xsize: usize, ysize: usize) {
        debug_assert_eq!(self.y_offset, 0);
        self.data.resize(xsize * ysize, T::default());
        self.xsize = xsize;
        self.ysize = ysize;
    }

    #[inline]
    pub(crate) fn xsize(&self) -> usize {
        self.xsize
    }
    #[inline]
    pub(crate) fn ysize(&self) -> usize {
        self.ysize
    }
    /// Absolute row of the first stored row (0 except for band slabs).
    #[inline]
    pub(crate) fn y_offset(&self) -> usize {
        self.y_offset
    }
    /// Rows actually stored (`ysize()` for whole planes).
    #[inline]
    pub(crate) fn stored_rows(&self) -> usize {
        if self.xsize == 0 {
            0
        } else {
            self.data.len() / self.xsize
        }
    }

    #[inline]
    pub(crate) fn row(&self, y: usize) -> &[T] {
        let w = self.xsize;
        let y = y - self.y_offset;
        &self.data[y * w..(y + 1) * w]
    }

    /// The stored rows only: for a band slab this is the slab, not the
    /// whole image.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[T] {
        &self.data
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    #[inline]
    pub(crate) fn row_mut(&mut self, y: usize) -> &mut [T] {
        let w = self.xsize;
        let y = y - self.y_offset;
        &mut self.data[y * w..(y + 1) * w]
    }
}

pub(crate) type ImageB = Plane<u8>;
pub(crate) type ImageSB = Plane<i8>;

#[derive(Clone)]
pub(crate) struct Image3<T> {
    planes: [Plane<T>; 3],
}

impl<T: Copy + Default> Image3<T> {
    /// Wrap three tightly packed planes without copying their pixel storage.
    pub(crate) fn from_plane_data(xsize: usize, ysize: usize, data: [Vec<T>; 3]) -> Self {
        let len = xsize.checked_mul(ysize).expect("image dimensions overflow");
        assert!(data.iter().all(|plane| plane.len() == len));
        Self {
            planes: data.map(|data| Plane {
                data,
                xsize,
                ysize,
                y_offset: 0,
            }),
        }
    }

    /// Transfer plane ownership without copying pixel storage, allowing
    /// callers to release channels whose last use precedes the others'.
    pub(crate) fn into_planes(self) -> [Plane<T>; 3] {
        self.planes
    }

    /// Builds an image whose planes have independent dimensions, as chroma
    /// subsampling requires.
    pub(crate) fn try_new_per_plane(sizes: [(usize, usize); 3]) -> Result<Self, EncodeError> {
        Ok(Self {
            planes: [
                Plane::try_new(sizes[0].0, sizes[0].1)?,
                Plane::try_new(sizes[1].0, sizes[1].1)?,
                Plane::try_new(sizes[2].0, sizes[2].1)?,
            ],
        })
    }

    pub(crate) fn new(xsize: usize, ysize: usize) -> Self {
        Self {
            planes: [
                Plane::new(xsize, ysize),
                Plane::new(xsize, ysize),
                Plane::new(xsize, ysize),
            ],
        }
    }

    pub(crate) fn try_new(xsize: usize, ysize: usize) -> Result<Self, EncodeError> {
        Ok(Self {
            planes: [
                Plane::try_new(xsize, ysize)?,
                Plane::try_new(xsize, ysize)?,
                Plane::try_new(xsize, ysize)?,
            ],
        })
    }

    /// A horizontal band slab of a taller image (see [`Plane::new_band`]):
    /// rows are addressed absolutely, `ysize()` is the full height.
    pub(crate) fn new_band(
        xsize: usize,
        full_ysize: usize,
        y_offset: usize,
        stored_rows: usize,
    ) -> Self {
        Self {
            planes: [
                Plane::new_band(xsize, full_ysize, y_offset, stored_rows),
                Plane::new_band(xsize, full_ysize, y_offset, stored_rows),
                Plane::new_band(xsize, full_ysize, y_offset, stored_rows),
            ],
        }
    }

    /// Absolute row of the first stored row (0 except for band slabs).
    #[inline]
    pub(crate) fn y_offset(&self) -> usize {
        self.planes[0].y_offset()
    }

    /// Reuse pixel storage for a new image that the caller will overwrite.
    #[cfg(feature = "extraslow")]
    pub(crate) fn resize(&mut self, xsize: usize, ysize: usize) {
        for plane in &mut self.planes {
            plane.resize(xsize, ysize);
        }
    }

    #[inline]
    pub(crate) fn xsize(&self) -> usize {
        self.planes[0].xsize
    }

    #[inline]
    pub(crate) fn ysize(&self) -> usize {
        self.planes[0].ysize
    }

    #[inline]
    pub(crate) fn plane(&self, c: usize) -> &Plane<T> {
        &self.planes[c]
    }
    #[inline]
    pub(crate) fn plane_mut(&mut self, c: usize) -> &mut Plane<T> {
        &mut self.planes[c]
    }

    #[inline]
    pub(crate) fn all_planes_mut(&mut self) -> [&mut Plane<T>; 3] {
        let [a, b, c] = &mut self.planes;
        [a, b, c]
    }

    #[inline]
    pub(crate) fn plane_row(&self, c: usize, y: usize) -> &[T] {
        self.planes[c].row(y)
    }

    /// Whole plane as a contiguous row-major slice (length `xsize*ysize`).
    /// Lets hot inner loops index `data[y*w + x]` directly instead of paying a
    /// row-slice creation per access through `plane_row`. For a band slab
    /// this is only the stored rows: index `(y - y_offset()) * w + x`.
    pub(crate) fn plane_data(&self, c: usize) -> &[T] {
        &self.planes[c].data
    }

    #[inline]
    pub(crate) fn plane_row_mut(&mut self, c: usize, y: usize) -> &mut [T] {
        self.planes[c].row_mut(y)
    }

    /// Borrow one row from each plane simultaneously (mutable).
    pub(crate) fn all_plane_rows_mut(&mut self, y: usize) -> [&mut [T]; 3] {
        let [p0, p1, p2] = &mut self.planes;
        [p0.row_mut(y), p1.row_mut(y), p2.row_mut(y)]
    }

    /// Split every plane into `n` disjoint row-bands of `[r, g, b]` slices, for
    /// per-pixel passes that run bands in parallel.
    pub(crate) fn row_bands_mut(&mut self, n: usize) -> Vec<[&mut [T]; 3]> {
        // Bands cover the stored rows (the whole image, or one band slab).
        let (w, h) = (self.xsize(), self.planes[0].stored_rows());
        let n = n.max(1).min(h.max(1));
        let band = h.div_ceil(n);
        let [p0, p1, p2] = &mut self.planes;
        let (mut d0, mut d1, mut d2) = (&mut p0.data[..], &mut p1.data[..], &mut p2.data[..]);
        let mut bands = Vec::with_capacity(n);
        let mut y = 0;
        while y < h {
            let cut = band.min(h - y) * w;
            let (a0, r0) = d0.split_at_mut(cut);
            let (a1, r1) = d1.split_at_mut(cut);
            let (a2, r2) = d2.split_at_mut(cut);
            bands.push([a0, a1, a2]);
            (d0, d1, d2) = (r0, r1, r2);
            y += cut / w;
        }
        bands
    }
}

pub(crate) type Image3B = Image3<u8>;
pub(crate) type Image3S = Image3<i16>;
pub(crate) type Image3Si = Image3<i32>;
pub(crate) type Image3F = Image3<f32>;

/// Axis-aligned rectangle within an image (coordinates in units of the image:
/// pixels, blocks, or tiles depending on context).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rect {
    pub(crate) x0: usize,
    pub(crate) y0: usize,
    pub(crate) xsize: usize,
    pub(crate) ysize: usize,
}

impl Rect {
    pub(crate) const fn new(x0: usize, y0: usize, xsize: usize, ysize: usize) -> Self {
        Self {
            x0,
            y0,
            xsize,
            ysize,
        }
    }
}
