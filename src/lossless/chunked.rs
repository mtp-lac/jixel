/*
 * // Copyright (c) Radzivon Bartoshyk 9/2026. All rights reserved.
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

//! Chunked (band-streamed) lossless encoding: the flat coder, the
//! per-group palette frame and the level-compacted flat frame of
//! [`super::encoder`] over horizontal bands of the caller-owned input,
//! streamed to a `Write` sink as `jxlp` boxes in counter order.
//!
//! Each candidate is the frame the one-shot encoder writes at
//! `Speed::Fast` and below, exactly — fixed predictors, default
//! weighted-predictor parameters, the RCT ranking over its sampled rows,
//! WP-bucketed contexts at Fast, one global entropy code from exact
//! whole-image token histograms — and the candidates race on their exact
//! sized codestream bytes, so the winner is never larger than the flat
//! frame alone. Nothing is approximated: gray-content and constant-alpha
//! detection, the RCT ranking, the per-group palette decisions (each
//! group priced against its plain channels, index orders raced), the
//! level-compaction detection and the token histograms are accumulated
//! exactly over band passes, so the reassembled codestream is independent
//! of band height. The price is several re-tokenize passes over the input
//! instead of one, plus a sizing pass per eligible candidate.
//!
//! Eligibility is cheap to decline: a photographic group exceeds the
//! 256-color palette cap within its first rows, so the palette census
//! bails per group before any band planes are built, and level compaction
//! is screened on a sampled histogram. Retained palette state is the
//! accepted groups' colors only (at most 256 colors of at most 4 channels
//! per 256x256 group); index planes are recomputed from the input in each
//! pass. Peak memory is one band of planes plus one band of group token
//! streams and the retained palettes, independent of image height. A
//! single-group frame (at most 256x256) is bounded by construction and
//! races its candidate sections directly.

use super::context::{WpContextTree, wp_context_tree, write_flat_tree};
use super::groups::{write_lz_groups, write_lz_groups_with_header};
use super::header::{
    write_dc_quant, write_frame_header_modular_kind, write_modular_transforms, write_toc_entry,
};
use super::level_compaction::{
    MIN_GAIN_BITS, MIN_PIXELS, MIN_PIXELS_PER_LEVEL, SAMPLE_ROW_STEP, level_gain,
};
use super::lz77::{
    ConstantTail, FastPrefix, LzToken, RunLzWriter, build_lz_pixel_code_ans,
    build_lz_pixel_code_from_histograms, build_lz_pixel_code_tails_with, lz_add_histograms,
    lz77_compress_channels_for_speed, merge_histograms, run_tokens_in_channels,
    write_literal_ans_chunks, write_local_tree_lz77, write_lz_section, write_lz_section_tail,
    write_lz_token,
};
use super::palette::{
    FLAT_LOCAL_PALETTE_MAX_COLORS, LOCAL_PALETTE_MAX_COLORS, LocalPaletteGroup,
    build_local_palette_group, build_local_palette_group_limited, local_palette_is_better,
    local_palette_order_candidates, race_local_palette_orders, write_local_lz_stream,
    write_palette_transform, write_palette_transform_entry,
};
use super::predictor::{
    PREDICTOR_GRADIENT, PREDICTOR_WEIGHTED, SqueezePredictorCost, WpChannelContexts,
    channel_to_context, fixed_predictor, selected_grad_pack_interior_fn,
    tokenize_channels_band_with_wp, tokenize_runs_band_with_wp,
};
use super::rct::{BandRctRanker, rct_candidates, write_rct_transform};
use super::{GroupGrid, GroupLayout, lossless_min_symbol};
use crate::bit_writer::BitWriter;
use crate::chunked_io::{io_err, write_box, write_container_preamble, write_jxlp};
use crate::coder_scratch::CoderScratch;
use crate::encode_image::{
    AlphaPlane, BitsPerSample, EncodeConfig, ImageMetadataParams, write_image_metadata,
    write_size_header,
};
use crate::entropy::Histogram;
use crate::image::Image3Si;
use crate::patches::ModularFrameKind;
use crate::thread_pool::ThreadPool;
use crate::util::EncodeError;
use crate::weighted_predictor::{WpParams, write_wp_header};
use crate::xyb::XybMatrix;
use crate::{DecodingSpeed, Speed};
use std::collections::HashSet;

/// AC group side of the flat layout.
const GROUP_DIM: usize = 256;

/// A level compaction decided from the input's channel histograms: the
/// palettes signaled before the color transform, and the rank lookup of
/// each compacted channel. Input samples are 8-bit, so a lookup is one
/// entry per level.
struct Compaction {
    /// `(channel, levels ascending)` in channel order.
    palettes: Vec<(usize, Vec<i32>)>,
    luts: [Option<Box<[u16; 256]>>; 3],
}

impl Compaction {
    fn rank(&self, channel: usize, value: u8) -> i32 {
        match &self.luts[channel] {
            Some(lut) => i32::from(lut[value as usize]),
            None => i32::from(value),
        }
    }
}

/// The flat model of the frame, decided before the band passes: everything
/// [`super::encoder`]'s `FlatCoder` derives from the frame, without planes.
struct FlatModel {
    num_color: usize,
    rct_type: u32,
    /// One predictor per tree channel: the level palettes of a
    /// single-group frame, then the color planes, then alpha.
    predictors: Vec<u32>,
    offsets: Vec<i32>,
    /// Tree channels ahead of the color planes (single-group palettes).
    palette_chans: usize,
    wp_tree: Option<WpContextTree>,
    alpha_constant: Option<i32>,
    min_symbol: u32,
    fast_rgb_ans: bool,
    compaction: Option<Compaction>,
}

impl FlatModel {
    fn nb_chans(&self) -> usize {
        self.predictors.len()
    }

    fn plane_predictors(&self) -> &[u32] {
        &self.predictors[self.palette_chans..]
    }

    fn num_contexts(&self) -> usize {
        self.wp_tree
            .as_ref()
            .map_or(self.predictors.len(), |tree| tree.num_ctx)
    }

    fn distance_context(&self) -> u32 {
        self.num_contexts() as u32
    }

    /// The WP contexts of the color planes and alpha.
    fn buckets(&self) -> Option<&[WpChannelContexts]> {
        self.wp_tree
            .as_ref()
            .map(|tree| &tree.buckets[self.palette_chans..])
    }

    fn tail(&self, w: usize, h: usize) -> ConstantTail {
        let nb_chans = self.predictors.len();
        match self.alpha_constant {
            Some(_) => ConstantTail {
                context: self
                    .wp_tree
                    .as_ref()
                    .map_or(channel_to_context(nb_chans - 1, nb_chans), |tree| {
                        tree.buckets[nb_chans - 1].contexts[0]
                    }),
                count: w * h,
            },
            None => ConstantTail::NONE,
        }
    }

    /// The transforms a GroupHeader of the whole image signals: the level
    /// palettes (each puts its meta-channel first, so the k-th palette
    /// finds k meta-channels ahead of its channel), then the RCT.
    fn write_transforms(&self, writer: &mut BitWriter) {
        let Some(compaction) = &self.compaction else {
            write_modular_transforms(self.nb_chans(), self.rct_type, writer);
            return;
        };
        let palettes = compaction.palettes.len();
        let rct = self.nb_chans() - self.palette_chans >= 3;
        let count = palettes + usize::from(rct);
        if count == 1 {
            writer.write(2, 0b01);
        } else {
            writer.write(2, 0b10);
            writer.write(4, count as u64 - 2);
        }
        for (k, (channel, levels)) in compaction.palettes.iter().enumerate() {
            write_palette_transform_entry((k + channel) as u32, 1, levels.len() as u32, writer);
        }
        if rct {
            write_rct_transform(palettes as u32, self.rct_type, writer);
        }
    }

    fn write_local_code(
        &self,
        code: &crate::entropy::EntropyCode<'_>,
        huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
        section: &mut BitWriter,
    ) {
        write_flat_tree(
            self.wp_tree.as_ref(),
            &self.predictors,
            &self.offsets,
            code,
            self.min_symbol,
            huffman_pool,
            section,
        );
    }
}

/// One band of planes ready to tokenize: YCoCg (or gray) color planes under
/// the model's RCT, and the band's alpha rows.
struct Band {
    planes: Image3Si,
    alpha: Option<AlphaPlane>,
    y0: usize,
}

/// An accepted group palette: its colors in the winning index order, rows
/// of `nb_chans` components. Indices are recomputed from the input.
struct GroupPalette {
    palette: Vec<i32>,
    nb_colors: usize,
}

/// A candidate frame with its exact histograms and section sizes, ready
/// to emit. The entropy code is rebuilt from the histograms at emission;
/// equal histograms build an equal code.
enum Prepared {
    Flat(Box<FlatPlan>),
    Palette(Box<PalettePlan>),
}

struct FlatPlan {
    model: FlatModel,
    histograms: Vec<Histogram>,
    tails: Vec<ConstantTail>,
    /// The level palettes' global-stream tokens (empty without them).
    global_tokens: Vec<LzToken>,
    sizes: Vec<usize>,
    total: usize,
}

struct PalettePlan {
    num_color: usize,
    /// Color channels plus alpha: a palette group's component count.
    nb_chans: usize,
    /// One predictor per tree channel slot (palette, index, plain...).
    predictors: Vec<u32>,
    groups: Vec<Option<GroupPalette>>,
    min_symbol: u32,
    ans: bool,
    histograms: Vec<Histogram>,
    sizes: Vec<usize>,
    total: usize,
}

impl Prepared {
    fn num_contexts(&self) -> usize {
        match self {
            Prepared::Flat(plan) => plan.model.num_contexts(),
            Prepared::Palette(plan) => plan.predictors.len(),
        }
    }

    fn min_symbol(&self) -> u32 {
        match self {
            Prepared::Flat(plan) => plan.model.min_symbol,
            Prepared::Palette(plan) => plan.min_symbol,
        }
    }

    fn ans(&self) -> bool {
        match self {
            Prepared::Flat(plan) => plan.model.fast_rgb_ans,
            Prepared::Palette(plan) => plan.ans,
        }
    }

    fn histograms(&self) -> &[Histogram] {
        match self {
            Prepared::Flat(plan) => &plan.histograms,
            Prepared::Palette(plan) => &plan.histograms,
        }
    }

    fn sizes(&self) -> &[usize] {
        match self {
            Prepared::Flat(plan) => &plan.sizes,
            Prepared::Palette(plan) => &plan.sizes,
        }
    }

    fn total(&self) -> usize {
        match self {
            Prepared::Flat(plan) => plan.total,
            Prepared::Palette(plan) => plan.total,
        }
    }
}

pub(crate) struct ChunkedLossless<'a> {
    input: &'a [u8],
    width: usize,
    height: usize,
    has_alpha: bool,
    config: &'a EncodeConfig,
    band_rows: usize,
    grid: GroupGrid,
    pool: ThreadPool,
    scratch: Box<CoderScratch>,
}

impl<'a> ChunkedLossless<'a> {
    pub(crate) fn new(
        input: &'a [u8],
        width: usize,
        height: usize,
        has_alpha: bool,
        config: &'a EncodeConfig,
        band_rows: usize,
    ) -> Self {
        Self {
            input,
            width,
            height,
            has_alpha,
            config,
            band_rows,
            grid: GroupGrid::new(width, height, GroupLayout::DEFAULT),
            pool: ThreadPool::new_lossless(config.num_threads),
            scratch: Box::new(CoderScratch::lossless()),
        }
    }

    fn channels(&self) -> usize {
        if self.has_alpha { 4 } else { 3 }
    }

    fn row(&self, y: usize) -> &[u8] {
        let stride = self.width * self.channels();
        &self.input[y * stride..][..stride]
    }

    /// Band starts: multiples of the band height, each holding whole AC
    /// group rows.
    fn bands(&self) -> Vec<(usize, usize)> {
        let mut bands = Vec::new();
        let mut y0 = 0;
        while y0 < self.height {
            let rows = self.band_rows.min(self.height - y0);
            bands.push((y0, rows));
            y0 += rows;
        }
        bands
    }

    /// Exact gray-content and constant-alpha detection over the input, as
    /// the one-shot front end decides them.
    fn scan(&self) -> (bool, Option<i32>) {
        let channels = self.channels();
        let mut gray = self.config.icc_profile.is_none();
        let mut alpha_constant = if self.has_alpha {
            Some(i32::from(self.input[3]))
        } else {
            None
        };
        for pixel in self.input.chunks_exact(channels) {
            if gray && !(pixel[0] == pixel[1] && pixel[1] == pixel[2]) {
                gray = false;
            }
            if let Some(value) = alpha_constant
                && i32::from(pixel[3]) != value
            {
                alpha_constant = None;
            }
            if !gray && alpha_constant.is_none() {
                break;
            }
        }
        (gray, alpha_constant)
    }

    /// Only Fast codes with the Weighted Predictor, and only when the
    /// decoding-speed setting allows it (`CoreFrame::use_wp` at Fast and
    /// below, near-lossless off).
    fn use_wp(&self) -> bool {
        self.config.speed == Speed::Fast && self.config.decoding_speed == DecodingSpeed::Slow
    }

    /// The RCT ranking over its sampled rows (one in 16 at Fast and below),
    /// fed row by row; YCoCg (6) when the tier does not rank.
    fn rank_rct(&mut self, num_color: usize, compaction: Option<&Compaction>) -> u32 {
        if num_color != 3 || !self.config.speed.effort().rct_search {
            return if num_color == 3 { 6 } else { 0 };
        }
        let mut ranker = BandRctRanker::new(self.width, 16, rct_candidates(false));
        let mut ycocg = Image3Si::new(self.width, 1);
        for y in 0..self.height {
            if !ranker.row_needed(y) {
                continue;
            }
            self.fill_ycocg_row(y, &mut ycocg, 0, compaction);
            ranker.feed_row(
                y,
                [
                    ycocg.plane_row(0, 0),
                    ycocg.plane_row(1, 0),
                    ycocg.plane_row(2, 0),
                ],
            );
        }
        ranker.finish(self.scratch.entropy_of_hist)[0].0
    }

    /// YCoCg of input row `y` into row `dst_y` of `planes`, over the
    /// level ranks when `compaction` remaps a channel.
    fn fill_ycocg_row(
        &self,
        y: usize,
        planes: &mut Image3Si,
        dst_y: usize,
        compaction: Option<&Compaction>,
    ) {
        let row = self.row(y);
        let channels = self.channels();
        let [r, g, b] = planes.all_plane_rows_mut(dst_y);
        match compaction {
            None => {
                for (x, ((r, g), b)) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()).enumerate()
                {
                    let pixel = &row[x * channels..];
                    *r = i32::from(pixel[0]);
                    *g = i32::from(pixel[1]);
                    *b = i32::from(pixel[2]);
                }
            }
            Some(compaction) => {
                for (x, ((r, g), b)) in r.iter_mut().zip(g.iter_mut()).zip(b.iter_mut()).enumerate()
                {
                    let pixel = &row[x * channels..];
                    *r = compaction.rank(0, pixel[0]);
                    *g = compaction.rank(1, pixel[1]);
                    *b = compaction.rank(2, pixel[2]);
                }
            }
        }
        super::rct::row_kernels::forward_ycocg_in_place(planes.all_plane_rows_mut(dst_y));
    }

    fn model(
        &mut self,
        gray: bool,
        alpha_constant: Option<i32>,
        compaction: Option<Compaction>,
        single_group: bool,
    ) -> FlatModel {
        let num_color = if gray { 1 } else { 3 };
        let rct_type = self.rank_rct(num_color, compaction.as_ref());
        let speed = self.config.speed;
        let use_wp = self.use_wp();
        let palette_chans = match &compaction {
            Some(compaction) if single_group => compaction.palettes.len(),
            _ => 0,
        };
        let nb_chans = palette_chans + num_color + usize::from(self.has_alpha);
        // A palette is one ascending row: Gradient predicts the level to
        // the left.
        let mut predictors = vec![PREDICTOR_GRADIENT; palette_chans];
        predictors.extend(std::iter::repeat_n(
            fixed_predictor(use_wp),
            num_color + usize::from(self.has_alpha),
        ));
        let mut offsets = vec![0i32; nb_chans];
        if let Some(value) = alpha_constant {
            predictors[nb_chans - 1] = 0;
            offsets[nb_chans - 1] = value;
        }
        let first_extra = palette_chans + num_color;
        let wp_tree = (speed.effort().flat_wp_contexts && use_wp)
            .then(|| {
                let bucketed: Vec<bool> = (0..nb_chans)
                    .map(|chan| {
                        chan >= palette_chans
                            && predictors[chan] == PREDICTOR_WEIGHTED
                            && !(chan >= first_extra && alpha_constant.is_some())
                    })
                    .collect();
                bucketed
                    .contains(&true)
                    .then(|| wp_context_tree(&predictors, &offsets, &bucketed, 0))
            })
            .flatten();
        let fast_rgb_ans = matches!(speed, Speed::Fastest) || (speed == Speed::Fast && use_wp);
        FlatModel {
            num_color,
            rct_type,
            predictors,
            offsets,
            palette_chans,
            wp_tree,
            alpha_constant,
            min_symbol: lossless_min_symbol(8),
            fast_rgb_ans: fast_rgb_ans && num_color == 3 && !self.has_alpha,
            compaction,
        }
    }

    /// The band's planes: gray R (or its ranks), or YCoCg of the RGB (or
    /// its ranks) re-expressed under `rct_type`, plus the band's alpha rows.
    fn band(
        &self,
        num_color: usize,
        rct_type: u32,
        compaction: Option<&Compaction>,
        y0: usize,
        rows: usize,
    ) -> Band {
        let mut planes = Image3Si::new_band(self.width, self.height, y0, rows);
        if num_color == 1 {
            let channels = self.channels();
            for y in y0..y0 + rows {
                let row = self.row(y);
                let dst = planes.plane_row_mut(0, y);
                match compaction {
                    None => {
                        for (x, dst) in dst.iter_mut().enumerate() {
                            *dst = i32::from(row[x * channels]);
                        }
                    }
                    Some(compaction) => {
                        for (x, dst) in dst.iter_mut().enumerate() {
                            *dst = compaction.rank(0, row[x * channels]);
                        }
                    }
                }
            }
        } else {
            for y in y0..y0 + rows {
                self.fill_ycocg_row(y, &mut planes, y, compaction);
            }
            if rct_type != 6 {
                let transform = super::selected_rct_row_fn();
                let mut scratch = Image3Si::new(self.width, 1);
                for y in y0..y0 + rows {
                    let [s0, s1, s2] = scratch.all_plane_rows_mut(0);
                    s0.copy_from_slice(planes.plane_row(0, y));
                    s1.copy_from_slice(planes.plane_row(1, y));
                    s2.copy_from_slice(planes.plane_row(2, y));
                    let [d0, d1, d2] = planes.all_plane_rows_mut(y);
                    transform([s0, s1, s2], rct_type, [d0, d1, d2]);
                }
            }
        }
        let alpha = self.has_alpha.then(|| {
            let mut data = vec![0u8; self.width * rows];
            for (i, y) in (y0..y0 + rows).enumerate() {
                let row = self.row(y);
                for (dst, pixel) in data[i * self.width..][..self.width]
                    .iter_mut()
                    .zip(row.as_chunks::<4>().0.iter())
                {
                    *dst = pixel[3];
                }
            }
            AlphaPlane::U8(data)
        });
        Band { planes, alpha, y0 }
    }

    /// Group indices whose rows lie in the band, in raster order.
    fn band_groups(&self, y0: usize, rows: usize) -> Vec<usize> {
        let first_row = y0 / GROUP_DIM;
        let last_row = (y0 + rows).div_ceil(GROUP_DIM);
        (first_row * self.grid.x_groups..last_row * self.grid.x_groups).collect()
    }

    /// The run-compressed token stream of one AC group of the band under
    /// the candidate's model.
    fn group_tokens(
        grid: GroupGrid,
        width: usize,
        prepared: &Prepared,
        band: &Band,
        group: usize,
        scratch: &mut CoderScratch,
    ) -> Vec<LzToken> {
        let (x0, y0, gw, gh) = grid.rect(group);
        match prepared {
            Prepared::Flat(plan) => {
                let model = &plan.model;
                tokenize_runs_band_with_wp(
                    &band.planes,
                    band.alpha.as_ref(),
                    band.y0,
                    width,
                    x0,
                    y0,
                    gw,
                    gh,
                    model.num_color,
                    model.plane_predictors(),
                    selected_grad_pack_interior_fn(),
                    scratch,
                    WpParams::DEFAULT,
                    model.alpha_constant,
                    model.buckets(),
                )
            }
            Prepared::Palette(plan) => match &plan.groups[group] {
                Some(palette) => {
                    let indices = Self::palette_indices(plan, band, x0, y0, gw, gh, palette);
                    let group = LocalPaletteGroup {
                        palette: palette.palette.clone(),
                        indices,
                        nb_colors: palette.nb_colors,
                        w: gw,
                        h: gh,
                    };
                    let capacity = plan.nb_chans * palette.nb_colors + gw * gh;
                    let mut runs = RunLzWriter::with_capacity(capacity.min(16 * 1024));
                    group.tokenize(
                        plan.predictors.len(),
                        &plan.predictors,
                        selected_grad_pack_interior_fn(),
                        &mut scratch.gradient,
                        &mut runs,
                    );
                    runs.finish()
                }
                None => {
                    let shift = (plan.predictors.len() - plan.nb_chans) as u32;
                    let mut runs = tokenize_runs_band_with_wp(
                        &band.planes,
                        band.alpha.as_ref(),
                        band.y0,
                        width,
                        x0,
                        y0,
                        gw,
                        gh,
                        plan.num_color,
                        &plan.predictors[..plan.nb_chans],
                        selected_grad_pack_interior_fn(),
                        scratch,
                        WpParams::DEFAULT,
                        None,
                        None,
                    );
                    if shift != 0 {
                        for token in &mut runs {
                            token.raise_context(shift);
                        }
                    }
                    runs
                }
            },
        }
    }

    /// The index plane of a palette group, recomputed from the band's
    /// planes: each pixel's tuple looked up in the retained palette.
    fn palette_indices(
        plan: &PalettePlan,
        band: &Band,
        x0: usize,
        y0: usize,
        gw: usize,
        gh: usize,
        palette: &GroupPalette,
    ) -> Vec<u16> {
        let n = palette.nb_colors;
        let mut lookup: Vec<([i32; 4], u16)> = (0..n)
            .map(|i| {
                let mut tuple = [0i32; 4];
                for (c, component) in tuple.iter_mut().enumerate().take(plan.nb_chans) {
                    *component = palette.palette[c * n + i];
                }
                (tuple, i as u16)
            })
            .collect();
        lookup.sort_unstable();
        let alpha = match &band.alpha {
            Some(AlphaPlane::U8(data)) => Some(data.as_slice()),
            _ => None,
        };
        let mut indices = Vec::with_capacity(gw * gh);
        let mut previous = ([0i32; 4], 0u16);
        let mut first = true;
        for y in y0..y0 + gh {
            for x in x0..x0 + gw {
                let mut tuple = [0i32; 4];
                if plan.num_color == 1 {
                    tuple[0] = band.planes.plane_row(0, y)[x];
                    if let Some(alpha) = alpha {
                        tuple[1] = i32::from(alpha[(y - band.y0) * band.planes.xsize() + x]);
                    }
                } else {
                    for c in 0..3 {
                        tuple[c] = band.planes.plane_row(c, y)[x];
                    }
                    if let Some(alpha) = alpha {
                        tuple[3] = i32::from(alpha[(y - band.y0) * band.planes.xsize() + x]);
                    }
                }
                if first || previous.0 != tuple {
                    let at = lookup
                        .binary_search_by(|(color, _)| color.cmp(&tuple))
                        .expect("palette group color");
                    previous = (tuple, lookup[at].1);
                    first = false;
                }
                indices.push(previous.1);
            }
        }
        indices
    }

    /// Token streams of the band's groups, in raster order.
    fn band_tokens(
        &mut self,
        prepared: &Prepared,
        band: &Band,
        groups: &[usize],
    ) -> Vec<Vec<LzToken>> {
        let (grid, width) = (self.grid, self.width);
        self.pool
            .steal_map(&mut self.scratch, groups.len(), |i, scratch| {
                Self::group_tokens(grid, width, prepared, band, groups[i], scratch)
            })
    }

    /// The band a candidate tokenizes: its planes under its transform.
    fn candidate_band(&self, prepared: &Prepared, y0: usize, rows: usize) -> Band {
        match prepared {
            Prepared::Flat(plan) => self.band(
                plan.model.num_color,
                plan.model.rct_type,
                plan.model.compaction.as_ref(),
                y0,
                rows,
            ),
            Prepared::Palette(plan) => self.band(plan.num_color, 6, None, y0, rows),
        }
    }

    /// The level palettes' residual tokens, one stream per palette in
    /// channel order (the last palette first), as the flat coder codes
    /// them in the global stream.
    fn palette_tokens(&mut self, model: &FlatModel) -> Vec<Vec<crate::entropy::Token>> {
        let Some(compaction) = &model.compaction else {
            return Vec::new();
        };
        let palettes: Vec<Vec<i32>> = compaction
            .palettes
            .iter()
            .rev()
            .map(|(_, levels)| levels.clone())
            .collect();
        palettes
            .iter()
            .enumerate()
            .map(|(chan, levels)| {
                let mut row = Image3Si::new(levels.len(), 1);
                row.plane_row_mut(0, 0).copy_from_slice(levels);
                let buckets = model
                    .wp_tree
                    .as_ref()
                    .map(|tree| &tree.buckets[chan..=chan]);
                let mut tokens = tokenize_channels_band_with_wp(
                    &row,
                    None,
                    0,
                    levels.len(),
                    1,
                    0,
                    0,
                    levels.len(),
                    1,
                    1,
                    &model.predictors[chan..=chan],
                    selected_grad_pack_interior_fn(),
                    &self.pool,
                    &mut self.scratch,
                    WpParams::DEFAULT,
                    None,
                    buckets,
                )
                .swap_remove(0);
                if model.wp_tree.is_none() {
                    let context = channel_to_context(chan, model.predictors.len());
                    for token in &mut tokens {
                        token.context = context;
                    }
                }
                tokens
            })
            .collect()
    }

    fn header_chunk(&mut self, grayscale: bool) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write(8, 0xFF);
        w.write(8, 0x0A);
        write_size_header(self.width, self.height, &mut w);
        let alpha = self.has_alpha.then(|| AlphaPlane::U8(Vec::new()));
        let mut metadata_scratch = Box::new(CoderScratch::lossless());
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: self.config.tone_mapping(),
                color_encoding: &self.config.color_encoding,
                alpha: alpha.as_ref(),
                black: false,
                icc_profile: self.config.icc_profile.as_deref(),
                bps: BitsPerSample::Eight,
                lossless: true,
                xyb_encoded: false,
                xyb: &XybMatrix::SPEC,
                grayscale,
                orientation: self.config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: None,
            },
            &mut metadata_scratch,
            &mut w,
        );
        write_frame_header_modular_kind(
            self.has_alpha,
            ModularFrameKind::Regular,
            GroupLayout::DEFAULT,
            &mut w,
        );
        // The TOC's permutation bit follows the frame header before the
        // byte alignment, so it closes the header chunk; the TOC chunk
        // then holds the section sizes alone.
        w.write(1, 0); // no permutation
        w.zero_pad_to_byte();
        w.into_bytes()
    }

    fn toc_chunk(&self, section_sizes: &[usize]) -> Vec<u8> {
        let mut w = BitWriter::new();
        for &size in section_sizes {
            write_toc_entry(size, &mut w);
        }
        w.zero_pad_to_byte();
        w.into_bytes()
    }

    fn write_metadata_boxes<W: std::io::Write>(&self, out: &mut W) -> Result<(), EncodeError> {
        if let Some(exif) = &self.config.exif {
            let mut contents = Vec::with_capacity(4 + exif.len());
            contents.extend_from_slice(&0u32.to_be_bytes());
            contents.extend_from_slice(exif);
            self.write_metadata_box(out, b"Exif", &contents)?;
        }
        if let Some(xmp) = &self.config.xmp {
            self.write_metadata_box(out, b"xml ", xmp)?;
        }
        Ok(())
    }

    fn write_metadata_box<W: std::io::Write>(
        &self,
        out: &mut W,
        kind: &[u8; 4],
        contents: &[u8],
    ) -> Result<(), EncodeError> {
        if let Some(compressor) = &self.config.brotli_compression {
            let compressed = compressor.compress(contents)?;
            let mut brob = Vec::with_capacity(4 + compressed.len());
            brob.extend_from_slice(kind);
            brob.extend_from_slice(&compressed);
            write_box(out, b"brob", &brob)
        } else {
            write_box(out, kind, contents)
        }
    }

    /// The DC global section of a candidate: the global tree, the global
    /// GroupHeader with its transforms, and the global stream (the level
    /// palettes, or empty).
    fn dc_global(
        &self,
        prepared: &Prepared,
        code: &crate::entropy::EntropyCode<'_>,
        huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    ) -> Vec<u8> {
        let mut section = BitWriter::new();
        write_dc_quant(ModularFrameKind::Regular, &mut section);
        section.write(1, 1); // has_tree = 1
        match prepared {
            Prepared::Flat(plan) => {
                plan.model
                    .write_local_code(code, huffman_pool, &mut section);
                section.write(1, 1); // use_global_tree
                write_wp_header(WpParams::DEFAULT, &mut section);
                plan.model.write_transforms(&mut section);
                write_lz_section(
                    &plan.global_tokens,
                    plan.model.distance_context(),
                    code,
                    plan.model.min_symbol,
                    &mut section,
                );
            }
            Prepared::Palette(plan) => {
                write_local_tree_lz77(
                    &plan.predictors,
                    code,
                    plan.min_symbol,
                    huffman_pool,
                    &mut section,
                );
                section.write(1, 1); // use_global_tree
                section.write(1, 1); // wp_default
                write_modular_transforms(plan.nb_chans, 6, &mut section);
                // An empty global stream still carries its ANS state:
                // jxl-oxide reads it.
                write_lz_section::<LzToken>(
                    &[],
                    plan.predictors.len() as u32,
                    code,
                    plan.min_symbol,
                    &mut section,
                );
            }
        }
        section.zero_pad_to_byte();
        section.into_bytes()
    }

    /// The AC group sections of one band, sized or emitted.
    fn ac_sections(
        &self,
        prepared: &Prepared,
        groups: &[usize],
        tokens: &[Vec<LzToken>],
        code: &crate::entropy::EntropyCode<'_>,
    ) -> Vec<BitWriter> {
        let mut sections: Vec<BitWriter> = (0..groups.len()).map(|_| BitWriter::new()).collect();
        match prepared {
            Prepared::Flat(plan) => {
                let tails: Vec<ConstantTail> = groups.iter().map(|&g| plan.tails[g]).collect();
                write_lz_groups(
                    tokens,
                    &tails,
                    code,
                    plan.model.distance_context(),
                    plan.model.min_symbol,
                    WpParams::DEFAULT,
                    &self.pool,
                    &mut sections,
                );
            }
            Prepared::Palette(plan) => {
                write_lz_groups_with_header(
                    tokens,
                    &[],
                    code,
                    plan.predictors.len() as u32,
                    plan.min_symbol,
                    &self.pool,
                    &mut sections,
                    |i, section| {
                        section.write(1, 1); // use_global_tree
                        section.write(1, 1); // wp_default
                        match &plan.groups[groups[i]] {
                            Some(palette) => write_palette_transform(
                                plan.nb_chans as u32,
                                palette.nb_colors as u32,
                                section,
                            ),
                            None => section.write(2, 0), // no local transforms
                        }
                    },
                );
            }
        }
        sections
    }

    /// The code a candidate's histograms build, in scratch kept apart from
    /// the tokenize scratch (the code borrows it).
    fn build_code<'s>(
        prepared: &Prepared,
        lz_entropy: &'s mut crate::coder_scratch::LzEntropyScratch,
        huffman_pool: &mut Vec<crate::entropy::HuffmanNode>,
    ) -> crate::entropy::EntropyCode<'s> {
        let tails: Vec<ConstantTail> = match prepared {
            Prepared::Flat(plan) => {
                let mut tails = plan.tails.clone();
                if !plan.global_tokens.is_empty() {
                    tails.push(ConstantTail::NONE);
                }
                tails
            }
            Prepared::Palette(_) => Vec::new(),
        };
        build_lz_pixel_code_from_histograms(
            prepared.histograms(),
            &tails,
            prepared.num_contexts(),
            prepared.min_symbol(),
            prepared.ans(),
            prepared.ans(),
            lz_entropy,
            huffman_pool,
        )
    }

    /// Exact histograms and section sizes of a multi-group candidate: a
    /// histogram pass and a sizing pass over the bands.
    fn prepare(&mut self, prepared: &mut Prepared, grayscale: bool) {
        let num_contexts = prepared.num_contexts();
        let distance_ctx = num_contexts as u32;
        let min_symbol = prepared.min_symbol();
        let bands = self.bands();

        let mut histograms = vec![Histogram::new(); num_contexts + 1];
        if let Prepared::Flat(plan) = prepared
            && !plan.global_tokens.is_empty()
        {
            lz_add_histograms(
                plan.global_tokens.iter().copied(),
                &mut histograms,
                min_symbol,
                distance_ctx,
            );
        }
        for &(y0, rows) in &bands {
            let band = self.candidate_band(prepared, y0, rows);
            let groups = self.band_groups(y0, rows);
            let (grid, width) = (self.grid, self.width);
            let parts = self
                .pool
                .steal_map(&mut self.scratch, groups.len(), |i, scratch| {
                    let tokens =
                        Self::group_tokens(grid, width, prepared, &band, groups[i], scratch);
                    let mut part = vec![Histogram::new(); num_contexts + 1];
                    lz_add_histograms(tokens.iter().copied(), &mut part, min_symbol, distance_ctx);
                    part
                });
            for part in &parts {
                merge_histograms(&mut histograms, part);
            }
        }
        match prepared {
            Prepared::Flat(plan) => plan.histograms = histograms,
            Prepared::Palette(plan) => plan.histograms = histograms,
        }

        let mut code_scratch = Box::new(CoderScratch::lossless());
        let code = Self::build_code(
            prepared,
            &mut code_scratch.lz_entropy,
            &mut code_scratch.huffman_pool,
        );
        let dc_global = self.dc_global(prepared, &code, &mut code_scratch.huffman_pool);
        let num_dc_groups = self.grid.num_dc_groups();
        let mut sizes = Vec::with_capacity(2 + num_dc_groups + self.grid.num_groups());
        sizes.push(dc_global.len());
        sizes.extend(std::iter::repeat_n(dc_group_section().len(), num_dc_groups));
        sizes.push(ac_global_section().len());
        for &(y0, rows) in &bands {
            let band = self.candidate_band(prepared, y0, rows);
            let groups = self.band_groups(y0, rows);
            let tokens = self.band_tokens(prepared, &band, &groups);
            let sections = self.ac_sections(prepared, &groups, &tokens, &code);
            sizes.extend(sections.iter().map(|s| s.bits_written() / 8));
        }
        let total = self.header_chunk(grayscale).len()
            + self.toc_chunk(&sizes).len()
            + sizes.iter().sum::<usize>();
        match prepared {
            Prepared::Flat(plan) => {
                plan.sizes = sizes;
                plan.total = total;
            }
            Prepared::Palette(plan) => {
                plan.sizes = sizes;
                plan.total = total;
            }
        }
    }

    /// Emits a prepared multi-group candidate in counter order,
    /// re-tokenizing each band.
    fn emit<W: std::io::Write>(
        &mut self,
        prepared: &Prepared,
        grayscale: bool,
        out: &mut W,
    ) -> Result<(), EncodeError> {
        let mut code_scratch = Box::new(CoderScratch::lossless());
        let code = Self::build_code(
            prepared,
            &mut code_scratch.lz_entropy,
            &mut code_scratch.huffman_pool,
        );
        let dc_global = self.dc_global(prepared, &code, &mut code_scratch.huffman_pool);
        debug_assert_eq!(dc_global.len(), prepared.sizes()[0]);
        let header = self.header_chunk(grayscale);
        let toc = self.toc_chunk(prepared.sizes());
        write_container_preamble(out, 5)?;
        let mut counter = 0u32;
        write_jxlp(out, counter, false, &header)?;
        counter += 1;
        write_jxlp(out, counter, false, &toc)?;
        counter += 1;
        write_jxlp(out, counter, false, &dc_global)?;
        counter += 1;
        let dc_group = dc_group_section();
        for _ in 0..self.grid.num_dc_groups() {
            write_jxlp(out, counter, false, &dc_group)?;
            counter += 1;
        }
        write_jxlp(out, counter, false, &ac_global_section())?;
        counter += 1;
        let num_groups = self.grid.num_groups();
        let mut group = 0usize;
        for &(y0, rows) in &self.bands() {
            let band = self.candidate_band(prepared, y0, rows);
            let groups = self.band_groups(y0, rows);
            let tokens = self.band_tokens(prepared, &band, &groups);
            let sections = self.ac_sections(prepared, &groups, &tokens, &code);
            for section in sections {
                group += 1;
                let last = group == num_groups;
                write_jxlp(out, counter, last, &section.into_bytes())?;
                counter += 1;
            }
        }
        debug_assert_eq!(group, num_groups);
        self.write_metadata_boxes(out)?;
        out.flush().map_err(io_err)
    }

    fn flat_plan(&mut self, model: FlatModel) -> Prepared {
        let grid = self.grid;
        let tails: Vec<ConstantTail> = (0..grid.num_groups())
            .map(|group| {
                let (_, _, gw, gh) = grid.rect(group);
                model.tail(gw, gh)
            })
            .collect();
        let palette_tokens = self.palette_tokens(&model);
        let global_tokens = if palette_tokens.is_empty() {
            Vec::new()
        } else {
            lz77_compress_channels_for_speed(
                palette_tokens,
                model.distance_context(),
                self.config.speed,
                &mut self.scratch,
            )
        };
        Prepared::Flat(Box::new(FlatPlan {
            model,
            histograms: Vec::new(),
            tails,
            global_tokens,
            sizes: Vec::new(),
            total: 0,
        }))
    }

    /// The level compaction of the input, when the tier codes one and a
    /// channel's levels leave gaps worth a palette: the one-shot
    /// detection over the input's own channel histograms (sampled first,
    /// then complete), without building rank planes.
    fn detect_compaction(&self, num_color: usize) -> Option<Compaction> {
        if !self.config.speed.effort().level_compaction {
            return None;
        }
        let pixels = self.width * self.height;
        if pixels < MIN_PIXELS {
            return None;
        }
        let histogram = |row_step: usize| {
            let mut counts = [[0u32; 256]; 3];
            let channels = self.channels();
            for y in (0..self.height).step_by(row_step) {
                for pixel in self.row(y).chunks_exact(channels) {
                    for (c, counts) in counts.iter_mut().enumerate().take(num_color) {
                        counts[pixel[c] as usize] += 1;
                    }
                }
            }
            counts
        };
        let sampled = histogram(SAMPLE_ROW_STEP);
        if !(0..num_color).any(|c| level_gain(&sampled[c]).1 >= MIN_GAIN_BITS) {
            return None;
        }
        let complete = histogram(1);
        let mut palettes = Vec::new();
        let mut luts: [Option<Box<[u16; 256]>>; 3] = [None, None, None];
        for c in 0..num_color {
            let (levels, gain) = level_gain(&complete[c]);
            if gain < MIN_GAIN_BITS || levels * MIN_PIXELS_PER_LEVEL > pixels {
                continue;
            }
            let levels: Vec<i32> = complete[c]
                .iter()
                .enumerate()
                .filter(|&(_, &count)| count > 0)
                .map(|(level, _)| level as i32)
                .collect();
            let mut lut = Box::new([0u16; 256]);
            for (rank, &level) in levels.iter().enumerate() {
                lut[level as usize] = rank as u16;
            }
            luts[c] = Some(lut);
            palettes.push((c, levels));
        }
        (!palettes.is_empty()).then_some(Compaction { palettes, luts })
    }

    /// Whether a group's distinct colors fit the flat palette cap,
    /// counted on the raw input tuples (a bijection of the YCoCg tuples
    /// the palette codes) and bailing as soon as the cap is exceeded:
    /// a photographic group declines within its first rows.
    fn group_fits_palette_cap(
        &self,
        num_color: usize,
        x0: usize,
        y0: usize,
        gw: usize,
        gh: usize,
    ) -> bool {
        let channels = self.channels();
        let mut seen: HashSet<u32> = HashSet::with_capacity(FLAT_LOCAL_PALETTE_MAX_COLORS + 1);
        let mut previous = u32::MAX;
        for y in y0..y0 + gh {
            let row = self.row(y);
            for x in x0..x0 + gw {
                let pixel = &row[x * channels..];
                let color = if num_color == 1 {
                    u32::from(pixel[0]) | (u32::from(pixel[channels - 1]) << 8)
                } else {
                    u32::from_le_bytes([pixel[0], pixel[1], pixel[2], pixel[channels - 1]])
                };
                if color != previous {
                    seen.insert(color);
                    if seen.len() > FLAT_LOCAL_PALETTE_MAX_COLORS {
                        return false;
                    }
                    previous = color;
                }
            }
        }
        true
    }

    /// A group's crop of a band, as a whole image the one-shot palette
    /// builders can price.
    fn crop(
        band: &Band,
        num_color: usize,
        x0: usize,
        y0: usize,
        gw: usize,
        gh: usize,
    ) -> (Image3Si, Option<AlphaPlane>) {
        let mut planes = Image3Si::new(gw, gh);
        for c in 0..num_color {
            for gy in 0..gh {
                planes
                    .plane_row_mut(c, gy)
                    .copy_from_slice(&band.planes.plane_row(c, y0 + gy)[x0..x0 + gw]);
            }
        }
        let alpha = band.alpha.as_ref().map(|alpha| {
            let AlphaPlane::U8(data) = alpha else {
                unreachable!("chunked alpha is 8-bit")
            };
            let width = band.planes.xsize();
            let mut crop = vec![0u8; gw * gh];
            for gy in 0..gh {
                let src = (y0 + gy - band.y0) * width + x0;
                crop[gy * gw..][..gw].copy_from_slice(&data[src..src + gw]);
            }
            AlphaPlane::U8(crop)
        });
        (planes, alpha)
    }

    /// The per-group palette candidate, when at least one group accepts
    /// its palette over its plain channels (the one-shot decision, priced
    /// per group): the retained palettes and the pooled slot predictors.
    fn palette_plan(&mut self, num_color: usize) -> Option<Prepared> {
        let grid = self.grid;
        let nb_chans = num_color + usize::from(self.has_alpha);
        let use_wp = self.use_wp();
        let speed = self.config.speed;
        let min_symbol = lossless_min_symbol(8);
        let grad_pack_fn = selected_grad_pack_interior_fn();
        let mut groups: Vec<Option<GroupPalette>> = (0..grid.num_groups()).map(|_| None).collect();
        for &(y0, rows) in &self.bands() {
            let band_groups = self.band_groups(y0, rows);
            let candidates: Vec<usize> = band_groups
                .iter()
                .copied()
                .filter(|&group| {
                    let (x0, gy0, gw, gh) = grid.rect(group);
                    self.group_fits_palette_cap(num_color, x0, gy0, gw, gh)
                })
                .collect();
            if candidates.is_empty() {
                continue;
            }
            let band = self.band(num_color, 6, None, y0, rows);
            let width = self.width;
            let decided = self
                .pool
                .steal_map(&mut self.scratch, candidates.len(), |i, scratch| {
                    let group = candidates[i];
                    let (x0, gy0, gw, gh) = grid.rect(group);
                    let (crop, alpha) = Self::crop(&band, num_color, x0, gy0, gw, gh);
                    let palette = build_local_palette_group(
                        &crop,
                        alpha.as_ref(),
                        num_color,
                        gw,
                        0,
                        0,
                        gw,
                        gh,
                    )?;
                    let (palette, _) = local_palette_is_better(
                        palette,
                        &crop,
                        alpha.as_ref(),
                        num_color,
                        gw,
                        0,
                        0,
                        min_symbol,
                        grad_pack_fn,
                        speed,
                        use_wp,
                        scratch,
                    )?;
                    let _ = width;
                    Some(GroupPalette {
                        palette: palette.palette,
                        nb_colors: palette.nb_colors,
                    })
                });
            for (group, palette) in candidates.into_iter().zip(decided) {
                groups[group] = palette;
            }
        }
        if !groups.iter().any(Option::is_some) {
            return None;
        }
        let predictors = self.palette_predictors(num_color, nb_chans, &groups, use_wp);
        let ans = (matches!(speed, Speed::Fastest) || (speed == Speed::Fast && use_wp))
            && num_color == 3
            && !self.has_alpha;
        Some(Prepared::Palette(Box::new(PalettePlan {
            num_color,
            nb_chans,
            predictors,
            groups,
            min_symbol,
            ans,
            histograms: Vec::new(),
            sizes: Vec::new(),
            total: 0,
        })))
    }

    /// The palette frame's slot predictors, pooled as the one-shot frame
    /// pools them at Fast and below: palette-meta rows of every accepted
    /// group, index rows of sampled gray groups, and plain channels of
    /// sampled plain groups (a diagonal of every fourth group).
    fn palette_predictors(
        &mut self,
        num_color: usize,
        nb_chans: usize,
        groups: &[Option<GroupPalette>],
        use_wp: bool,
    ) -> Vec<u32> {
        let tree_chans = nb_chans.max(2);
        if !self.config.speed.effort().local_palette_predictors {
            return vec![fixed_predictor(use_wp); tree_chans];
        }
        let grid = self.grid;
        let sampled =
            |group: usize| (group % grid.x_groups + group / grid.x_groups).is_multiple_of(4);
        let mut costs: [SqueezePredictorCost; 4] =
            std::array::from_fn(|_| SqueezePredictorCost::default());
        for (group, palette) in groups.iter().enumerate() {
            let Some(palette) = palette else { continue };
            costs[0].add_rows(
                |y| &palette.palette[y * palette.nb_colors..][..palette.nb_colors],
                palette.nb_colors,
                nb_chans,
                use_wp,
            );
            // A gray frame samples its index rows here: its index slot is
            // otherwise costed on the alpha of its plain groups alone.
            if num_color == 1 && sampled(group) {
                let (x0, y0, gw, gh) = grid.rect(group);
                let indices = self.gray_group_indices(palette, nb_chans, x0, y0, gw, gh);
                costs[1].add_rows(|y| &indices[y * gw..][..gw], gw, gh, use_wp);
            }
        }
        // Plain channels of sampled plain groups, band by band.
        for &(y0, rows) in &self.bands() {
            let plain: Vec<usize> = self
                .band_groups(y0, rows)
                .into_iter()
                .filter(|&group| groups[group].is_none() && sampled(group))
                .collect();
            if plain.is_empty() {
                continue;
            }
            let band = self.band(num_color, 6, None, y0, rows);
            let width = self.width;
            let parts = self
                .pool
                .steal_map(&mut self.scratch, plain.len(), |i, _scratch| {
                    let group = plain[i];
                    let (x0, gy0, gw, gh) = grid.rect(group);
                    let mut part: [SqueezePredictorCost; 4] =
                        std::array::from_fn(|_| SqueezePredictorCost::default());
                    for (slot, cost) in part.iter_mut().enumerate().take(tree_chans) {
                        if slot >= nb_chans {
                            continue;
                        }
                        if slot < num_color {
                            cost.add_rows(
                                |y| &band.planes.plane_row(slot, gy0 + y)[x0..x0 + gw],
                                gw,
                                gh,
                                use_wp,
                            );
                        } else if let Some(AlphaPlane::U8(data)) = &band.alpha {
                            cost.add_rows(
                                |y| &data[(gy0 + y - band.y0) * width + x0..][..gw],
                                gw,
                                gh,
                                use_wp,
                            );
                        }
                    }
                    part
                });
            for part in parts {
                for (cost, part) in costs.iter_mut().zip(part) {
                    cost.costs.merge(&part.costs);
                }
            }
        }
        costs[..tree_chans]
            .iter()
            .map(|cost| cost.predictor(use_wp))
            .collect()
    }

    /// A gray palette group's indices from the raw input (its tuples are
    /// the gray value and alpha, untransformed).
    fn gray_group_indices(
        &self,
        palette: &GroupPalette,
        nb_chans: usize,
        x0: usize,
        y0: usize,
        gw: usize,
        gh: usize,
    ) -> Vec<u16> {
        let n = palette.nb_colors;
        let mut lookup: Vec<([i32; 2], u16)> = (0..n)
            .map(|i| {
                (
                    [
                        palette.palette[i],
                        if nb_chans > 1 {
                            palette.palette[n + i]
                        } else {
                            0
                        },
                    ],
                    i as u16,
                )
            })
            .collect();
        lookup.sort_unstable();
        let channels = self.channels();
        let mut indices = Vec::with_capacity(gw * gh);
        for y in y0..y0 + gh {
            let row = self.row(y);
            for x in x0..x0 + gw {
                let pixel = &row[x * channels..];
                let tuple = [
                    i32::from(pixel[0]),
                    if nb_chans > 1 {
                        i32::from(pixel[channels - 1])
                    } else {
                        0
                    },
                ];
                let at = lookup
                    .binary_search_by(|(color, _)| color.cmp(&tuple))
                    .expect("palette group color");
                indices.push(lookup[at].1);
            }
        }
        indices
    }

    pub(crate) fn run<W: std::io::Write>(&mut self, out: &mut W) -> Result<(), EncodeError> {
        let (gray, alpha_constant) = self.scan();
        if self.grid.single_group() {
            return self.run_single_group(gray, alpha_constant, out);
        }
        let num_color = if gray { 1 } else { 3 };
        let mut candidates: Vec<Prepared> = Vec::new();
        if let Some(mut palette) = self.palette_plan(num_color) {
            self.prepare(&mut palette, gray);
            candidates.push(palette);
        }
        if let Some(compaction) = self.detect_compaction(num_color) {
            let model = self.model(gray, alpha_constant, Some(compaction), false);
            let mut compacted = self.flat_plan(model);
            self.prepare(&mut compacted, gray);
            candidates.push(compacted);
        }
        let model = self.model(gray, alpha_constant, None, false);
        let mut flat = self.flat_plan(model);
        self.prepare(&mut flat, gray);
        candidates.push(flat);
        let winner = candidates
            .iter()
            .enumerate()
            .min_by_key(|(_, candidate)| candidate.total())
            .map(|(i, _)| i)
            .expect("flat candidate");
        self.emit(&candidates[winner], gray, out)
    }

    /// One section, as the flat coder writes a single-group frame, raced
    /// against the palette and level-compacted sections. The frame is at
    /// most 256x256, so its planes and tokens are bounded.
    fn run_single_group<W: std::io::Write>(
        &mut self,
        gray: bool,
        alpha_constant: Option<i32>,
        out: &mut W,
    ) -> Result<(), EncodeError> {
        let num_color = if gray { 1 } else { 3 };
        let mut sections: Vec<Vec<u8>> = Vec::new();
        if let Some(section) = self.palette_single_section(num_color) {
            sections.push(section);
        }
        if let Some(compaction) = self.detect_compaction(num_color) {
            let model = self.model(gray, alpha_constant, Some(compaction), true);
            sections.push(self.flat_single_section(&model));
        }
        let model = self.model(gray, alpha_constant, None, true);
        sections.push(self.flat_single_section(&model));
        let section = sections
            .into_iter()
            .min_by_key(Vec::len)
            .expect("flat section");

        let header = self.header_chunk(gray);
        let toc = self.toc_chunk(&[section.len()]);
        write_container_preamble(out, 5)?;
        write_jxlp(out, 0, false, &header)?;
        write_jxlp(out, 1, false, &toc)?;
        write_jxlp(out, 2, true, &section)?;
        self.write_metadata_boxes(out)?;
        out.flush().map_err(io_err)
    }

    fn flat_single_section(&mut self, model: &FlatModel) -> Vec<u8> {
        let band = self.band(
            model.num_color,
            model.rct_type,
            model.compaction.as_ref(),
            0,
            self.height,
        );
        let mut section = BitWriter::new();
        write_dc_quant(ModularFrameKind::Regular, &mut section);
        section.write(1, 0); // has_tree = 0
        section.write(1, 0); // use_global_tree = 0
        write_wp_header(WpParams::DEFAULT, &mut section);
        model.write_transforms(&mut section);

        let mut channel_tokens = self.palette_tokens(model);
        channel_tokens.extend(tokenize_channels_band_with_wp(
            &band.planes,
            band.alpha.as_ref(),
            0,
            self.width,
            self.height,
            0,
            0,
            self.width,
            self.height,
            model.num_color,
            model.plane_predictors(),
            selected_grad_pack_interior_fn(),
            &self.pool,
            &mut self.scratch,
            WpParams::DEFAULT,
            model.alpha_constant,
            model.buckets(),
        ));
        let tail = model.tail(self.width, self.height);
        let distance_ctx = model.distance_context();
        let written = if model.fast_rgb_ans {
            match self.write_rgb_policy_section(model, &channel_tokens, section) {
                Ok(done) => {
                    section = done;
                    true
                }
                Err(unwritten) => {
                    section = unwritten;
                    false
                }
            }
        } else {
            false
        };
        if !written {
            let lz_tokens = lz77_compress_channels_for_speed(
                channel_tokens,
                distance_ctx,
                self.config.speed,
                &mut self.scratch,
            );
            let mut code_scratch = Box::new(CoderScratch::lossless());
            let code = build_lz_pixel_code_tails_with(
                false,
                &[lz_tokens.as_slice()],
                &[tail],
                model.num_contexts(),
                model.min_symbol,
                false,
                model.fast_rgb_ans,
                model.fast_rgb_ans,
                None,
                &mut code_scratch.lz_entropy,
                &mut code_scratch.huffman_pool,
            );
            model.write_local_code(&code, &mut code_scratch.huffman_pool, &mut section);
            write_lz_section_tail(
                &lz_tokens,
                tail,
                distance_ctx,
                &code,
                model.min_symbol,
                &mut section,
            );
        }
        section.zero_pad_to_byte();
        section.into_bytes()
    }

    /// The single-group palette section, as the one-shot palette path
    /// writes it: a palette meta-channel and an index channel under a
    /// Palette transform, index orders raced. `None` past the color cap.
    fn palette_single_section(&mut self, num_color: usize) -> Option<Vec<u8>> {
        let (w, h) = (self.width, self.height);
        let num_c = num_color + usize::from(self.has_alpha);
        let palette = if num_color == 1 {
            let band = self.band(1, 0, None, 0, h);
            let (crop, alpha) = Self::crop(&band, 1, 0, 0, w, h);
            build_local_palette_group_limited(
                &crop,
                alpha.as_ref(),
                1,
                w,
                0,
                0,
                w,
                h,
                LOCAL_PALETTE_MAX_COLORS,
            )?
        } else {
            // Distinct RGB(A) tuples, bailing past the cap.
            let channels = self.channels();
            let mut seen: HashSet<[u8; 4]> = HashSet::with_capacity(LOCAL_PALETTE_MAX_COLORS + 1);
            let mut previous = [0u8; 4];
            let mut first = true;
            for pixel in self.input.chunks_exact(channels) {
                let color = [pixel[0], pixel[1], pixel[2], pixel[channels - 1]];
                if first || color != previous {
                    seen.insert(color);
                    if seen.len() > LOCAL_PALETTE_MAX_COLORS {
                        return None;
                    }
                    previous = color;
                    first = false;
                }
            }
            if seen.is_empty() {
                return None;
            }
            let mut colors: Vec<[i32; 4]> = seen
                .iter()
                .map(|c| {
                    [
                        i32::from(c[0]),
                        i32::from(c[1]),
                        i32::from(c[2]),
                        i32::from(c[3]),
                    ]
                })
                .collect();
            colors.sort_unstable();
            let nb_colors = colors.len();
            let mut palette_ch = vec![0i32; num_c * nb_colors];
            for (c, row) in palette_ch.chunks_exact_mut(nb_colors).enumerate() {
                for (value, color) in row.iter_mut().zip(&colors) {
                    *value = color[c];
                }
            }
            let mut indices = Vec::with_capacity(w * h);
            let mut previous = ([0i32; 4], 0u16);
            let mut first = true;
            for pixel in self.input.chunks_exact(channels) {
                let color = [
                    i32::from(pixel[0]),
                    i32::from(pixel[1]),
                    i32::from(pixel[2]),
                    i32::from(pixel[channels - 1]),
                ];
                if first || previous.0 != color {
                    let at = colors.binary_search(&color).expect("palette color");
                    previous = (color, at as u16);
                    first = false;
                }
                indices.push(previous.1);
            }
            LocalPaletteGroup {
                palette: palette_ch,
                indices,
                nb_colors,
                w,
                h,
            }
        };
        let nb_colors = palette.nb_colors;
        let speed = self.config.speed;
        let use_wp = self.use_wp();
        let min_symbol = lossless_min_symbol(8);
        let grad_pack_fn = selected_grad_pack_interior_fn();
        let orders = local_palette_order_candidates(&palette);
        let reuse_price = speed != Speed::UltraFast;
        let (palette, price) = if reuse_price && orders.is_empty() {
            (palette, None)
        } else {
            let (palette, price) = race_local_palette_orders(
                palette,
                orders,
                num_c,
                min_symbol,
                grad_pack_fn,
                speed,
                use_wp,
                reuse_price,
                &mut self.scratch,
            );
            (palette, Some(price))
        };
        let preds = price
            .as_ref()
            .map_or([fixed_predictor(use_wp); 2], |price| price.predictors);
        let mut section = BitWriter::new();
        write_dc_quant(ModularFrameKind::Regular, &mut section);
        section.write(1, 0); // has_tree = 0
        section.write(1, 0); // use_global_tree = 0
        section.write(1, 1); // wp_default = 1
        write_palette_transform(num_c as u32, nb_colors as u32, &mut section);
        if let Some(stream) = price.and_then(|price| price.stream) {
            section.append(&stream);
        } else {
            let mut runs = RunLzWriter::with_capacity((num_c * nb_colors + w * h).min(16 * 1024));
            palette.tokenize(
                2,
                &preds,
                grad_pack_fn,
                &mut self.scratch.gradient,
                &mut runs,
            );
            let lz_tokens = runs.finish();
            write_local_lz_stream(
                &lz_tokens,
                &preds,
                2,
                min_symbol,
                speed,
                &mut self.scratch,
                &mut section,
            );
        }
        section.zero_pad_to_byte();
        Some(section.into_bytes())
    }

    /// The Fast RGB literal-rANS race of the flat coder's single-group
    /// section, verbatim.
    fn write_rgb_policy_section(
        &mut self,
        model: &FlatModel,
        channels: &[Vec<crate::entropy::Token>],
        mut section: BitWriter,
    ) -> Result<BitWriter, BitWriter> {
        let distance_context = model.distance_context();
        let min_symbol = model.min_symbol;
        let prefix = FastPrefix::count(
            run_tokens_in_channels(channels),
            distance_context,
            min_symbol,
        );
        let raw = channels.iter().map(Vec::len).sum();
        if !try_rgb_literal_ans(raw, prefix.token_count) {
            return Err(section);
        }
        let candidate = {
            let chunks: Vec<_> = channels.iter().map(Vec::as_slice).collect();
            let code = build_lz_pixel_code_ans(
                false,
                chunks.iter().copied(),
                model.num_contexts(),
                min_symbol,
                false,
                true,
                &mut self.scratch.lz_entropy,
                &mut self.scratch.huffman_pool,
            );
            let mut candidate = section.clone();
            model.write_local_code(&code, &mut self.scratch.huffman_pool, &mut candidate);
            write_literal_ans_chunks(&chunks, &code, &mut candidate);
            candidate
        };
        if candidate.bits_written().div_ceil(8)
            < (section.bits_written() + prefix.payload_lower_bound()).div_ceil(8)
        {
            return Ok(candidate);
        }
        let (code, payload_bits) =
            prefix.build(&mut self.scratch.lz_entropy, &mut self.scratch.huffman_pool);
        model.write_local_code(&code, &mut self.scratch.huffman_pool, &mut section);
        let prefix_bits = section.bits_written() + payload_bits;
        if candidate.bits_written().div_ceil(8) < prefix_bits.div_ceil(8) {
            return Ok(candidate);
        }
        for token in run_tokens_in_channels(channels) {
            write_lz_token(token, distance_context, &code, min_symbol, &mut section);
        }
        debug_assert_eq!(prefix_bits, section.bits_written());
        Ok(section)
    }
}

/// The empty DC group section: global tree, default WP, no transforms.
fn dc_group_section() -> Vec<u8> {
    let mut section = BitWriter::new();
    section.write(1, 1); // use_global_tree
    write_wp_header(WpParams::DEFAULT, &mut section);
    section.write(2, 0); // 0 transforms
    section.zero_pad_to_byte();
    section.into_bytes()
}

/// The trivial AC global section.
fn ac_global_section() -> Vec<u8> {
    let mut section = BitWriter::new();
    section.write(1, 1);
    write_wp_header(WpParams::DEFAULT, &mut section);
    section.zero_pad_to_byte();
    section.into_bytes()
}

/// Whether a single-group Fast RGB frame tries rANS over its literals alone
/// (the flat coder's fitted gate).
fn try_rgb_literal_ans(raw_tokens: usize, run_tokens: usize) -> bool {
    const MIN_RUN_REDUCTION: f64 = 0.020_861_308_090_388_775;
    let reduction = (raw_tokens - run_tokens) as f32 / raw_tokens as f32;
    f64::from(reduction) > MIN_RUN_REDUCTION
}

#[cfg(test)]
mod tests {
    use crate::{EncodeConfig, EncodeError, Speed, encode_lossless_chunked};

    fn photo(w: usize, h: usize, alpha: bool) -> Vec<u8> {
        let channels = if alpha { 4 } else { 3 };
        let mut img = vec![0u8; w * h * channels];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * channels;
                img[i] = ((x * 255 / w.max(1)) as u8).wrapping_add((y % 17) as u8);
                img[i + 1] = (y * 255 / h.max(1)) as u8;
                img[i + 2] = ((x + y) % 251) as u8;
                if alpha {
                    img[i + 3] = (x % 256) as u8;
                }
            }
        }
        img
    }

    /// Few-color blocks: every group fits a palette.
    fn palette_img(w: usize, h: usize) -> Vec<u8> {
        let colors: [[u8; 3]; 6] = [
            [255, 255, 255],
            [0, 0, 0],
            [200, 30, 30],
            [30, 200, 30],
            [30, 30, 200],
            [240, 220, 40],
        ];
        let mut img = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let c = colors[((x / 37) + (y / 53) * 3) % colors.len()];
                let i = (y * w + x) * 3;
                img[i..i + 3].copy_from_slice(&c);
            }
        }
        img
    }

    /// Photo channels on even levels only: gaps for level compaction at
    /// Fast, too many colors for a group palette.
    fn even_photo(w: usize, h: usize) -> Vec<u8> {
        let mut img = photo(w, h, false);
        for px in img.chunks_exact_mut(3) {
            px[0] &= 0xFE;
            px[1] &= 0xFE;
            px[2] &= 0xFE;
        }
        img
    }

    /// Pseudo-random RGB: every group is far past the palette cap.
    fn noise_img(w: usize, h: usize) -> Vec<u8> {
        let mut img = vec![0u8; w * h * 3];
        let mut state = 0x9e37_79b9u32;
        for v in &mut img {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *v = (state >> 24) as u8;
        }
        img
    }

    fn lossless(speed: Speed) -> EncodeConfig {
        EncodeConfig {
            lossless: true,
            speed,
            ..EncodeConfig::default()
        }
    }

    /// `(counter, last, payload)` of every jxlp box, in file order.
    fn chunks(data: &[u8]) -> Vec<(u32, bool, &[u8])> {
        let mut out = Vec::new();
        let mut pos = 0;
        while pos + 8 <= data.len() {
            let size = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            if &data[pos + 4..pos + 8] == b"jxlp" {
                let counter = u32::from_be_bytes(data[pos + 8..pos + 12].try_into().unwrap());
                out.push((
                    counter & 0x7fff_ffff,
                    counter >> 31 != 0,
                    &data[pos + 12..pos + size],
                ));
            }
            pos += size;
        }
        assert_eq!(pos, data.len());
        out
    }

    fn reassemble(data: &[u8]) -> Vec<u8> {
        chunks(data)
            .iter()
            .flat_map(|(_, _, payload)| payload.iter().copied())
            .collect()
    }

    fn assert_band_invariant(img: &[u8], w: usize, h: usize, alpha: bool, speed: Speed) -> Vec<u8> {
        let mut out = Vec::new();
        encode_lossless_chunked(img, w, h, alpha, &lossless(speed), 256, &mut out).unwrap();
        let mut out2 = Vec::new();
        encode_lossless_chunked(img, w, h, alpha, &lossless(speed), 100_000, &mut out2).unwrap();
        assert_eq!(reassemble(&out), reassemble(&out2));
        out
    }

    #[test]
    fn container_structure_and_band_invariance() {
        // 300x600: 2x3 AC groups, 1 DC group.
        let (w, h) = (300, 600);
        for alpha in [false, true] {
            let img = photo(w, h, alpha);
            let out = assert_band_invariant(&img, w, h, alpha, Speed::Fast);
            let chunks = chunks(&out);
            // Header, TOC, DC global, 1 DC group, AC global, 6 AC groups.
            assert_eq!(chunks.len(), 2 + 1 + 1 + 1 + 6);
            for (i, (counter, last, _)) in chunks.iter().enumerate() {
                assert_eq!(*counter, i as u32);
                assert_eq!(*last, i + 1 == chunks.len());
            }
            assert_eq!(&chunks[0].2[..2], &[0xFF, 0x0A]);
        }
    }

    #[test]
    fn palette_arm_wins_few_color_content() {
        let (w, h) = (300, 600);
        for speed in [Speed::UltraFast, Speed::Fastest, Speed::Fast] {
            let img = palette_img(w, h);
            let out = assert_band_invariant(&img, w, h, false, speed);
            assert_eq!(chunks(&out).len(), 2 + 1 + 1 + 1 + 6);
            // The flat arm alone codes this an order of magnitude larger.
            assert!(out.len() < w * h / 4, "{} bytes at {speed:?}", out.len());
        }
        // Single group: the palette section races the flat one.
        let img = palette_img(64, 48);
        let out = assert_band_invariant(&img, 64, 48, false, Speed::Fast);
        assert_eq!(chunks(&out).len(), 3);
        assert!(out.len() < 64 * 48 / 4, "{} bytes", out.len());
    }

    #[test]
    fn census_cap_falls_back_to_flat() {
        // Photographic groups exceed the palette cap: the flat frame,
        // byte for byte the reassembled codestream at any band height.
        let (w, h) = (300, 600);
        let img = noise_img(w, h);
        let out = assert_band_invariant(&img, w, h, false, Speed::Fastest);
        assert!(out.len() > w * h, "{} bytes", out.len());
    }

    #[test]
    fn level_compaction_arm_at_fast() {
        let (w, h) = (300, 600);
        let img = even_photo(w, h);
        let fast = assert_band_invariant(&img, w, h, false, Speed::Fast);
        let fastest = assert_band_invariant(&img, w, h, false, Speed::Fastest);
        assert_eq!(chunks(&fast).len(), 2 + 1 + 1 + 1 + 6);
        // Ranks code the gapped levels smaller than the levels do.
        assert!(
            fast.len() < fastest.len(),
            "{} vs {}",
            fast.len(),
            fastest.len()
        );
    }

    #[test]
    fn single_group_and_metadata() {
        let (w, h) = (64, 48);
        let img = photo(w, h, false);
        let mut config = lossless(Speed::Fast);
        config.exif = Some(b"II*\0".to_vec());
        config.xmp = Some(b"<x:xmpmeta/>".to_vec());
        let mut out = Vec::new();
        encode_lossless_chunked(&img, w, h, false, &config, 256, &mut out).unwrap();
        // Header, TOC, one section.
        assert_eq!(chunks(&out).len(), 3);
        assert!(out.windows(4).any(|w| w == b"Exif"));
        assert!(out.windows(4).any(|w| w == b"xml "));
    }

    #[test]
    fn gates_write_nothing() {
        let img = photo(64, 64, false);
        for config in [
            EncodeConfig::default(), // not lossless
            lossless(Speed::Medium),
            EncodeConfig {
                progressive: true,
                ..lossless(Speed::Fast)
            },
            EncodeConfig {
                patches: true,
                ..lossless(Speed::Fast)
            },
            EncodeConfig {
                near_lossless: 1,
                ..lossless(Speed::Fast)
            },
            EncodeConfig {
                upsampling: true,
                ..lossless(Speed::Fast)
            },
        ] {
            let mut out = Vec::new();
            let result = encode_lossless_chunked(&img, 64, 64, false, &config, 256, &mut out);
            assert!(matches!(result, Err(EncodeError::Unsupported(_))));
            assert!(out.is_empty());
        }
        let mut out = Vec::new();
        let result =
            encode_lossless_chunked(&img, 64, 64, false, &lossless(Speed::Fast), 0, &mut out);
        assert!(matches!(result, Err(EncodeError::Unsupported(_))));
        assert!(out.is_empty());
    }

    #[test]
    fn sink_failure_is_io_error() {
        struct Fail;
        impl std::io::Write for Fail {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("sink"))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let img = photo(300, 600, false);
        let result = encode_lossless_chunked(
            &img,
            300,
            600,
            false,
            &lossless(Speed::Fast),
            256,
            &mut Fail,
        );
        assert!(matches!(result, Err(EncodeError::Io(_))));
    }
}
