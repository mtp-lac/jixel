/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * //     list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * //     this list of conditions and the following disclaimer in the documentation
 * //     and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * //     contributors may be used to endorse or promote products derived from
 * //     this software without specific prior written permission.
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

//! Band-streamed lossy VarDCT encoding at Fast tier and below: the
//! chunked counterpart of `encode_frame_core_inner` for the gated
//! subset documented on `encode_image_chunked`.
//!
//! The caller-owned RGB input is re-read band by band (a band is one
//! or more DC-group rows, 2048 px) and XYB is recomputed per band
//! into a slab with a small halo, so every whole-image decision of the
//! one-shot encoder is reproduced from exact band-summed statistics:
//! chroma classification, DC-group setup, matrix-header accounting,
//! the QF threshold, coefficient orders and RDOQ prices at Fast,
//! entropy-code clustering, hybrid-uint selection, ANS refinement and
//! context-map smoothing. Retained across passes is only the compact
//! per-DC-group data (quant DC, quant field, transform layout, CfL
//! maps) plus histograms and, for the DC-smoothing decision, the luma
//! block means. The output is a container of `jxlp` boxes in counter
//! order, so a sizing pass precedes emission.
//!
//! The DC entropy plan is one-shot's, run on the retained per-DC-group
//! data: static/learned/MA context-tree arms and the
//! weighted-predictor preset race, candidates evaluated sequentially
//! with only the winner's DC/metadata tokens retained (a few bytes per
//! block). Dropped against one-shot, rate-only: the whole-image arm
//! races (bi-level/few-level exact coding, palette arms). The price of
//! the memory bound is re-tokenize passes: about ten band walks at
//! Fast, fewer below.

use super::ac_groups::{AcGroupCapture, PendingAcGroup, ac_qf_threshold, process_ac_group};
use super::chroma::{
    chromacity_steps_from_counts, chunked_needs_chromacity, configure_chroma_chunked,
    constant_blocks_in_rows, pixel_chromacity_counts, screen_from_constant_blocks,
};
use super::dc_entropy::{
    DcEntropy, prepare_dc_entropy, race_dc_wp_params, write_dc_section,
    write_dc_tree_and_code_chunked,
};
use super::dc_groups::{merge_quant_dc, setup_dc_group};
use super::dc_smoothing::{
    dc_value_steps, dequantized_dc, flatten_chroma_dc_band, score_rows_means, y_block_means_row,
};
use super::header::{
    used_quant_table_slots, write_ac_global, write_dc_global, write_frame_header_kind,
};
use super::quantization::{DistanceParams, compute_distance_params, epf_sharpness_id};
use super::sections::write_toc_sizes;
use super::{ImageDim, K_BLOCK_DIM, K_DC_GROUP_DIM, K_GROUP_DIM_IN_BLOCKS};
use crate::ac_context::{AcCtxPlan, K_NUM_FINE_AC_CONTEXTS};
use crate::bit_writer::BitWriter;
use crate::chunked_io::{io_err, write_box, write_container_preamble, write_jxlp};
use crate::coder_scratch::CoderScratch;
use crate::coeff_order::{CoeffOrders, OrderStats};
use crate::color::{ColorTransform, RgbBlockTransform, TransferLut};
use crate::dc_group_data::DcGroupData;
use crate::encode_image::{
    BitsPerSample, EncodeConfig, GroupOrder, ImageMetadataParams, LossyModular, MAX_DIMENSION,
    MIN_DISTANCE, Speed, ToneMappingParams, checked_buffer_size, lossy_context,
    write_image_metadata, write_size_header,
};
use crate::encoding_context::{EncodingContext, FrameRole};
use crate::entropy::{
    BandedRefinement, FrozenTokenPrices, Histogram, HybridUintSamples, OwnedEntropyCode,
    PendingJpegEntropyCode, Token, accumulate_context_histograms_with, accumulate_context_rows,
    gather_hybrid_samples_into, refine_entropy_bundles_banded, smooth_config_groups,
    smooth_context_map_banded, smooth_context_map_possible, uint_encode, write_ans_tokens,
    write_token,
};
use crate::image::{Image3F, Plane};
use crate::patches::VarDctFrameKind;
use crate::util::{EncodeError, try_vec};

/// Slab halo rows above and below a band: covers the AQ one-row halo,
/// transform footprints reaching past a DC-group edge in cost
/// evaluation, and the DC-flatten block neighborhood.
const HALO: usize = 64;

/// One tokenized AC group with its merge-back data.
type BandGroup = (
    usize,
    usize,
    usize,
    PendingAcGroup,
    crate::image::Image3S,
    Option<crate::group::SourceDc>,
    Option<OrderStats>,
);

/// Chunked VarDCT entry; see `encode_image_chunked` for the contract.
pub(crate) fn encode_image_chunked<W: std::io::Write>(
    input: &[u8],
    width: usize,
    height: usize,
    config: &EncodeConfig,
    band_rows: usize,
    out: &mut W,
) -> Result<(), EncodeError> {
    gate(config, band_rows)?;
    if width == 0 || height == 0 {
        return Err(EncodeError::EmptyImage);
    }
    if width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(EncodeError::DimensionTooLarge { width, height });
    }
    let needed = checked_buffer_size::<u8>(width, height, 3)?;
    if input.len() != needed {
        return Err(EncodeError::InputSizeMismatch {
            expected: needed,
            actual: input.len(),
        });
    }
    if !config.distance.is_finite() || config.distance <= 0.0 {
        return Err(EncodeError::InvalidDistance(config.distance));
    }
    let mut encoder = Encoder::new(input, width, height, config, band_rows);
    encoder.run(out)
}

fn gate(config: &EncodeConfig, band_rows: usize) -> Result<(), EncodeError> {
    let reject = |what: &'static str| Err(EncodeError::Unsupported(what));
    if band_rows == 0 {
        return reject("chunked VarDCT band_rows must be nonzero");
    }
    if config.speed > Speed::Fast {
        return reject("chunked VarDCT supports Speed::Fast and below");
    }
    if config.lossless {
        return reject("chunked VarDCT does not support lossless");
    }
    if config.patches || config.patch_epf || config.glyph_templates || config.templates_active {
        return reject("chunked VarDCT does not support patches or glyph templates");
    }
    #[cfg(feature = "splines")]
    if config.splines || config.edge_splines || config.dots {
        return reject("chunked VarDCT does not support splines or dots");
    }
    if config.progressive || config.progressive_dc {
        return reject("chunked VarDCT does not support progressive coding");
    }
    if !matches!(config.progressive_passes, None | Some(1))
        || (config.progressive_shifts.is_some()
            && config.progressive_shifts.as_deref() != Some(&[0]))
    {
        return reject("chunked VarDCT does not support progressive passes");
    }
    if config.ink_layer || config.vector_layers || config.crop_frames || config.patches_lite {
        return reject("chunked VarDCT does not support layered frames");
    }
    if config.upsampling {
        return reject("chunked VarDCT does not support upsampling");
    }
    if config.lossy_modular != LossyModular::Off || config.lossy_fallback {
        return reject("chunked VarDCT does not support the lossy-modular arm");
    }
    if config.group_order != GroupOrder::Scanline {
        return reject("chunked VarDCT supports scanline group order only");
    }
    if config.coding_transform != crate::coding::CodingTransform::Xyb {
        return reject("chunked VarDCT supports XYB coding only");
    }
    if config.grain != crate::noise::Grain::Off {
        return reject("chunked VarDCT does not support grain synthesis");
    }
    if config.gain_map.is_some() {
        return reject("chunked VarDCT does not support gain maps");
    }
    if config.min_nits != 0.0 || config.relative_to_max_display || config.linear_below != 0.0 {
        return reject("chunked VarDCT supports intensity_target tone mapping only");
    }
    if config.template_probe.is_some() {
        return reject("chunked VarDCT does not support template probes");
    }
    Ok(())
}

/// The final tokenization inputs, fixed after AC pass 1.
struct AcPlan {
    orders: CoeffOrders,
    prices: Option<FrozenTokenPrices>,
    ytob_dc: i32,
}

struct Encoder<'a> {
    input: &'a [u8],
    width: usize,
    height: usize,
    config: &'a EncodeConfig,
    ctx: EncodingContext,
    scratch: Box<CoderScratch>,
    dim: ImageDim,
    /// Band row ranges `[y0, y1)`, each a whole number of DC-group rows.
    bands: Vec<(usize, usize)>,
    transform: ColorTransform<TransferLut>,
    distance: f32,
}

impl<'a> Encoder<'a> {
    fn new(
        input: &'a [u8],
        width: usize,
        height: usize,
        config: &'a EncodeConfig,
        band_rows: usize,
    ) -> Self {
        let distance = config.distance.max(MIN_DISTANCE);
        let transform = ColorTransform::for_integer(
            8,
            config.color_encoding.transfer,
            config.color_encoding.primaries,
            config.intensity_target,
        );
        let mut ctx = lossy_context(
            config,
            distance,
            crate::xyb::XybMatrix::SPEC,
            width * height,
        );
        ctx.set_coding(crate::coding::CodingTransform::Xyb, distance);
        let band = band_rows
            .div_ceil(K_DC_GROUP_DIM)
            .saturating_mul(K_DC_GROUP_DIM)
            .max(K_DC_GROUP_DIM);
        let mut bands = Vec::new();
        let mut y = 0;
        while y < height {
            let y1 = (y + band).min(height);
            bands.push((y, y1));
            y = y1;
        }
        Self {
            input,
            width,
            height,
            config,
            ctx,
            scratch: Box::default(),
            dim: ImageDim::new(width, height),
            bands,
            transform,
            distance,
        }
    }

    /// XYB slab for rows `[y0, y1)` plus `halo` rows each side,
    /// addressed absolutely.
    fn slab(&mut self, y0: usize, y1: usize, halo: usize) -> Result<Image3F, EncodeError> {
        slab_xyb(
            self.input,
            self.width,
            self.height,
            &self.transform,
            &self.ctx,
            &mut self.scratch,
            y0,
            y1,
            halo,
        )
    }

    fn run<W: std::io::Write>(&mut self, out: &mut W) -> Result<(), EncodeError> {
        let dim = self.dim;
        let effort = self.ctx.speed.effort();
        let mut distp = compute_distance_params(self.distance);

        // Chroma classification: exact band sums, then the floors the
        // DC-group setup reads.
        let (mut x_counts, mut b_counts, mut exposed) = ([0u32; 3], [0u32; 3], 0u32);
        if chunked_needs_chromacity(&self.ctx, self.distance) {
            for &(y0, y1) in &self.bands.clone() {
                let slab = self.slab(y0, y1, 1)?;
                let (x, b, e) =
                    pixel_chromacity_counts(&slab, y0.max(1)..y1, &self.ctx.thread_pool);
                for (count, extra) in x_counts.iter_mut().zip(x) {
                    *count += extra;
                }
                for (count, extra) in b_counts.iter_mut().zip(b) {
                    *count += extra;
                }
                exposed += e;
            }
        }
        let (x_steps, _b_steps) = chromacity_steps_from_counts((x_counts, b_counts, exposed));
        configure_chroma_chunked(&self.ctx, self.distance, x_steps, false);
        distp.x_qm_scale = distp.x_qm_scale.max(self.ctx.x_qm_scale_floor());

        // Setup pass: DC-group setup per band, matrix accounting,
        // screen-content count.
        let group_coords: Vec<(usize, usize)> = (0..dim.ysize_dc_groups)
            .flat_map(|gy| (0..dim.xsize_dc_groups).map(move |gx| (gx, gy)))
            .collect();
        let num_threads = self.ctx.thread_pool.num_threads();
        let outer = group_coords.len().min(num_threads.max(1));
        let setup_budget = num_threads.max(1).div_ceil(outer);
        let mut dc_datas: Vec<DcGroupData> = Vec::with_capacity(group_coords.len());
        let mut ac_tasks: Vec<(usize, usize, usize)> = Vec::new();
        let mut accounting = crate::ac_strategy::MatrixHeaderAccounting::new(&self.ctx);
        let mut constant_blocks = 0usize;
        for &(y0, y1) in &self.bands.clone() {
            let slab = self.slab(y0, y1, HALO)?;
            constant_blocks +=
                constant_blocks_in_rows(&slab, y0 / K_BLOCK_DIM..y1.div_ceil(K_BLOCK_DIM));
            let base = dc_datas.len();
            for gy in y0 / K_DC_GROUP_DIM..y1.div_ceil(K_DC_GROUP_DIM) {
                let setups = self.ctx.thread_pool.steal_map(
                    &mut self.scratch,
                    dim.xsize_dc_groups,
                    |gx, scratch| {
                        setup_dc_group(
                            &self.ctx,
                            scratch,
                            &slab,
                            &dim,
                            &distp,
                            gx,
                            gy,
                            setup_budget,
                        )
                    },
                );
                for (gx, setup) in setups.into_iter().enumerate() {
                    let (data, gxs, gys) = setup?;
                    let dc_idx = gy * dim.xsize_dc_groups + gx;
                    debug_assert_eq!(dc_idx, dc_datas.len());
                    ac_tasks.extend((0..gxs * gys).map(|g| (dc_idx, g % gxs, g / gxs)));
                    dc_datas.push(data);
                }
            }
            if let Some(accounting) = &mut accounting {
                accounting.add_band(
                    &self.ctx,
                    &mut self.scratch,
                    &slab,
                    self.distance,
                    distp.scale,
                    distp.x_qm_scale,
                    &group_coords,
                    &dc_datas,
                    base..dc_datas.len(),
                );
            }
        }
        if let Some(accounting) = accounting {
            accounting.finish(self.distance, &mut dc_datas);
        }
        for data in &mut dc_datas {
            data.block_quant_field = None;
        }
        let total_blocks = (self.width / K_BLOCK_DIM) * (self.height / K_BLOCK_DIM);
        let screen = screen_from_constant_blocks(constant_blocks, total_blocks);
        self.ctx.set_screen_content(screen);
        let qf_threshold = ac_qf_threshold(&dc_datas);
        let ac_plan_ctx = if effort.square_merges {
            AcCtxPlan::baseline()
        } else {
            AcCtxPlan::dct8_only()
        };

        // AC pass 1 (below Fast, the final tokenization).
        let coeff_orders = effort.coeff_orders;
        let mut order_stats = coeff_orders.then(OrderStats::new);
        let mut fine_histograms: Vec<Histogram> =
            try_vec![Histogram::new(); K_NUM_FINE_AC_CONTEXTS]?;
        let mut baseline_histograms: Vec<Histogram> =
            try_vec![Histogram::new(); ac_plan_ctx.num_ac_contexts()]?;
        let natural = CoeffOrders::natural();
        self.ac_pass(
            &mut dc_datas,
            &ac_tasks,
            &distp,
            qf_threshold,
            &natural,
            None,
            0,
            order_stats.as_mut(),
            if coeff_orders {
                &mut fine_histograms
            } else {
                &mut baseline_histograms
            },
            (!coeff_orders).then_some(&ac_plan_ctx),
        )?;

        let plan = if coeff_orders {
            let mut orders = CoeffOrders::natural();
            let scan_moved = order_stats.as_ref().map_or(0.0, |stats| {
                crate::coeff_order::derive_orders(stats, &mut orders)
            });
            drop(order_stats);
            let candidate = crate::color_correlation::choose_ytob_dc(
                &dc_datas,
                self.ctx.fill_ytob_row,
                self.ctx.accumulate_ytob_weights,
                self.ctx.fill_ytob_residuals,
                &mut self.scratch.dc_cfl_cur,
                &mut self.scratch.dc_cfl_prev,
                distp.dc_step,
                self.ctx.cfl_frame().color_factor,
                &self.ctx.thread_pool,
            );
            let ytob_dc = crate::color_correlation::validate_ytob_dc(
                &dc_datas,
                candidate,
                distp.scale_dc,
                distp.dc_step,
                self.ctx.cfl_frame(),
                self.ctx.quantize_dc_cfl,
            );
            distp.dc_step = crate::color_correlation::choose_dc_steps(
                &dc_datas,
                &self.ctx,
                distp.scale_dc,
                ytob_dc,
                distp.dc_step,
                self.ctx.cfl_frame(),
            );
            for data in &mut dc_datas {
                data.source_dc_b = None;
                data.source_dc_y = None;
                data.source_dc_x = None;
            }
            if scan_moved >= 0.35 {
                fine_histograms = try_vec![Histogram::new(); K_NUM_FINE_AC_CONTEXTS]?;
                self.ac_pass(
                    &mut dc_datas,
                    &ac_tasks,
                    &distp,
                    qf_threshold,
                    &orders,
                    None,
                    ytob_dc,
                    None,
                    &mut fine_histograms,
                    None,
                )?;
            }
            let provisional = PendingJpegEntropyCode::cluster_vardct(
                fine_histograms,
                effort.wide_clustering,
                &mut self.scratch.huffman_pool,
                Some(&self.ctx.thread_pool),
            )
            .finish(
                None,
                &mut self.scratch.huffman_pool,
                Some(&self.ctx.thread_pool),
            );
            let prices = FrozenTokenPrices::new(&provisional);
            let plan = AcPlan {
                orders,
                prices: Some(prices),
                ytob_dc,
            };
            self.ac_pass(
                &mut dc_datas,
                &ac_tasks,
                &distp,
                qf_threshold,
                &plan.orders,
                plan.prices.as_ref(),
                plan.ytob_dc,
                None,
                &mut baseline_histograms,
                Some(&ac_plan_ctx),
            )?;
            plan
        } else {
            AcPlan {
                orders: natural,
                prices: None,
                ytob_dc: 0,
            }
        };

        // DC flatten + smoothing decision, band by band; luma block
        // means retained for the decision.
        let mut y_means = Plane::<f32>::try_new(dim.xsize_blocks, dim.ysize_blocks)?;
        for &(y0, y1) in &self.bands.clone() {
            let slab = self.slab(y0, y1, HALO)?;
            let by_range = y0 / K_BLOCK_DIM..y1.div_ceil(K_BLOCK_DIM);
            flatten_chroma_dc_band(
                &slab,
                &dim,
                &mut dc_datas,
                &distp,
                plan.ytob_dc,
                self.ctx.cfl_frame(),
                by_range.clone(),
            )?;
            for by in by_range {
                y_block_means_row(&slab, by, y_means.row_mut(by));
            }
        }
        let skip_smoothing =
            self.skip_smoothing(&dc_datas, &group_coords, &distp, plan.ytob_dc, &y_means)?;
        drop(y_means);
        let epf_sharpness = epf_sharpness_id(self.distance, screen);

        // DC entropy exactly as one-shot plans it, from the retained
        // per-DC-group data: static/learned/MA tree arms inside
        // `prepare_dc_entropy`, then the weighted-predictor preset
        // race. Candidates are evaluated sequentially; only the
        // winner's DC/metadata tokens are retained.
        let dc_entropy = prepare_dc_entropy(
            &self.ctx,
            &mut self.scratch,
            &dc_datas,
            dim.num_dc_groups,
            epf_sharpness,
            false,
            self.distance,
            crate::weighted_predictor::WpParams::DEFAULT,
            None,
        );
        let dc_entropy = race_dc_wp_params(
            &self.ctx,
            &mut self.scratch,
            &dc_datas,
            dim.num_dc_groups,
            epf_sharpness,
            false,
            self.distance,
            dc_entropy,
        );
        // AC code from exact histograms, finalized band by band.
        let ac_histograms = baseline_histograms.clone();
        let ac_pending = if effort.ac_prefix_clustering {
            PendingJpegEntropyCode::cluster_vardct(
                baseline_histograms,
                effort.wide_clustering,
                &mut self.scratch.huffman_pool,
                Some(&self.ctx.thread_pool),
            )
        } else {
            PendingJpegEntropyCode::cluster_coarse(baseline_histograms)
        };
        let ac_code = self.finalize_ac_code(
            ac_pending,
            ac_histograms,
            &dc_datas,
            &ac_tasks,
            &distp,
            qf_threshold,
            &plan,
            &ac_plan_ctx,
        )?;

        self.emit(
            out,
            &dc_datas,
            &ac_tasks,
            &distp,
            qf_threshold,
            &plan,
            &ac_plan_ctx,
            skip_smoothing,
            dc_entropy,
            &ac_code,
        )
    }

    /// One AC tokenize walk over all bands, merging quant DC (and
    /// source DC when collecting order stats) and accumulating token
    /// histograms: fine contexts, or plan-remapped when `remap` is set.
    #[allow(clippy::too_many_arguments)]
    fn ac_pass(
        &mut self,
        dc_datas: &mut [DcGroupData],
        ac_tasks: &[(usize, usize, usize)],
        distp: &DistanceParams,
        qf_threshold: u32,
        orders: &CoeffOrders,
        prices: Option<&FrozenTokenPrices>,
        ytob_dc: i32,
        mut order_stats: Option<&mut OrderStats>,
        histograms: &mut [Histogram],
        remap: Option<&AcCtxPlan>,
    ) -> Result<(), EncodeError> {
        for &(y0, y1) in &self.bands.clone() {
            let slab = self.slab(y0, y1, HALO)?;
            let groups = self.band_ac_groups(
                &slab,
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                orders,
                prices,
                ytob_dc,
                order_stats.is_some(),
                y0,
                y1,
            );
            for (dc_idx, gx, gy, pending, local, source, stats) in groups {
                merge_quant_dc(&mut dc_datas[dc_idx], gx, gy, &local);
                if let Some(source) = source {
                    let dc = &mut dc_datas[dc_idx];
                    let (w, h) = (dc.quant_dc.xsize(), dc.quant_dc.ysize());
                    let ox = gx * K_GROUP_DIM_IN_BLOCKS;
                    let oy = gy * K_GROUP_DIM_IN_BLOCKS;
                    for (target, source) in [
                        (&mut dc.source_dc_y, &source.y),
                        (&mut dc.source_dc_b, &source.b),
                        (&mut dc.source_dc_x, &source.x),
                    ] {
                        let target = target.get_or_insert_with(|| Plane::new(w, h));
                        for y in 0..source.ysize() {
                            target.row_mut(oy + y)[ox..ox + source.xsize()]
                                .copy_from_slice(source.row(y));
                        }
                    }
                }
                if let (Some(total), Some(stats)) = (&mut order_stats, &stats) {
                    total.merge(stats);
                }
                accumulate_ac_tokens(&pending.tokens[0], histograms, remap);
            }
        }
        Ok(())
    }

    /// Tokenize one band's AC groups in parallel, in task order.
    #[allow(clippy::too_many_arguments)]
    fn band_ac_groups(
        &mut self,
        slab: &Image3F,
        dc_datas: &[DcGroupData],
        ac_tasks: &[(usize, usize, usize)],
        distp: &DistanceParams,
        qf_threshold: u32,
        orders: &CoeffOrders,
        prices: Option<&FrozenTokenPrices>,
        ytob_dc: i32,
        collect_stats: bool,
        y0: usize,
        y1: usize,
    ) -> Vec<BandGroup> {
        band_ac_groups(
            &self.ctx,
            &mut self.scratch,
            self.dim,
            slab,
            dc_datas,
            ac_tasks,
            distp,
            qf_threshold,
            orders,
            prices,
            ytob_dc,
            collect_stats,
            y0,
            y1,
        )
    }

    fn skip_smoothing(
        &mut self,
        dc_datas: &[DcGroupData],
        group_coords: &[(usize, usize)],
        distp: &DistanceParams,
        ytob_dc: i32,
        y_means: &Plane<f32>,
    ) -> Result<bool, EncodeError> {
        let dim = self.dim;
        if dim.xsize_blocks <= 2 || dim.ysize_blocks <= 2 {
            return Ok(true);
        }
        let recon = dequantized_dc(
            &dim,
            dc_datas,
            group_coords,
            distp,
            ytob_dc,
            self.ctx.cfl_frame(),
            self.ctx.dc_rows.reconstruct,
        )?;
        let steps = dc_value_steps(distp);
        let band_rows = 16.max(1024usize.div_ceil(dim.xsize_blocks - 2));
        let mut delta = 0.0f32;
        let mut start = 1;
        while start < dim.ysize_blocks - 1 {
            let end = (start + band_rows).min(dim.ysize_blocks - 1);
            delta += score_rows_means(y_means, &recon, steps, start..end)?;
            start = end;
        }
        Ok(delta >= 0.0)
    }

    /// Hybrid-uint selection, recount, ANS refinement and context-map
    /// smoothing of the AC code over banded re-tokenize walks,
    /// mirroring `optimize_entropy_code_ac_streams` + refinement +
    /// smoothing at this tier. (The DC code arrives finished from
    /// `prepare_dc_entropy` and its WP race.)
    #[allow(clippy::too_many_arguments)]
    fn finalize_ac_code(
        &mut self,
        mut ac_pending: PendingJpegEntropyCode,
        ac_histograms: Vec<Histogram>,
        dc_datas: &[DcGroupData],
        ac_tasks: &[(usize, usize, usize)],
        distp: &DistanceParams,
        qf_threshold: u32,
        plan: &AcPlan,
        ac_plan_ctx: &AcCtxPlan,
    ) -> Result<OwnedEntropyCode, EncodeError> {
        let effort = self.ctx.speed.effort();
        let refinement = if effort.ans_fast_refine && !effort.ans_prefix_race {
            Some(crate::entropy::AnsRefinement::FastNoRace)
        } else if effort.ans_fast_refine {
            Some(crate::entropy::AnsRefinement::Fast {
                recluster: (self.distance >= 3.0 && effort.ans_recluster_coarse)
                    || effort.ans_recluster,
            })
        } else {
            None
        };
        let reclusters = matches!(
            refinement,
            Some(crate::entropy::AnsRefinement::Fast { recluster: true })
        );
        let ac_context_histograms = reclusters.then(|| ac_histograms.clone());
        let mut ac_config_histograms = refinement.is_some().then(|| ac_histograms.clone());
        drop(ac_histograms);

        if effort.huc_select {
            let mut ac_samples = HybridUintSamples::new(&ac_pending.cluster_counts());
            let mut ac_seen = vec![0usize; ac_pending.cluster_counts().len()];
            let ac_map = ac_pending.context_map().to_vec();
            self.ac_walk(
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                plan,
                &mut |encoder, groups| {
                    let streams: Vec<Vec<Token>> = groups
                        .iter()
                        .map(|g| remapped_tokens(&g.3.tokens[0], ac_plan_ctx))
                        .collect();
                    gather_hybrid_samples_into(
                        &streams,
                        &ac_map,
                        &mut ac_samples,
                        &mut ac_seen,
                        None,
                        &encoder.ctx.thread_pool,
                        &mut encoder.scratch,
                    );
                },
            )?;
            ac_pending.select_configs(
                &ac_samples,
                None,
                true,
                &self.ctx.thread_pool,
                &mut self.scratch,
            );
        }

        let mut ac_recount = ac_pending
            .needs_recount()
            .then(|| vec![Histogram::new(); ac_plan_ctx.num_ac_contexts()]);
        if let Some(histograms) = &mut ac_recount {
            let ac_map = ac_pending.context_map().to_vec();
            let ac_configs = ac_pending.configs().to_vec();
            self.ac_walk(
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                plan,
                &mut |encoder, groups| {
                    let streams: Vec<Vec<Token>> = groups
                        .iter()
                        .map(|g| remapped_tokens(&g.3.tokens[0], ac_plan_ctx))
                        .collect();
                    accumulate_context_histograms_with(
                        &streams,
                        histograms,
                        &ac_map,
                        &ac_configs,
                        &encoder.ctx.thread_pool,
                        &mut encoder.scratch,
                    );
                },
            )?;
        }
        let ac_clustered = ac_recount.as_ref().map(|context_histograms| {
            let mut clustered = vec![Histogram::new(); ac_pending.configs().len()];
            for (context, histogram) in context_histograms.iter().enumerate() {
                let cluster = &mut clustered[ac_pending.context_map()[context] as usize];
                for (count, &added) in cluster.counts.iter_mut().zip(&histogram.counts) {
                    *count += added;
                }
                cluster.total_count += histogram.total_count;
            }
            clustered
        });
        if ac_recount.is_some() {
            ac_config_histograms = ac_recount;
        }
        let mut ac_code = ac_pending.finish(
            ac_clustered,
            &mut self.scratch.huffman_pool,
            Some(&self.ctx.thread_pool),
        );

        if let Some(refinement) = refinement {
            let dim = self.dim;
            let mut bundles = [BandedRefinement {
                code: &mut ac_code,
                refinement,
                num_streams: dim.num_groups,
                context_histograms: ac_context_histograms.as_deref(),
                context_histograms_config: ac_config_histograms.as_deref(),
            }];
            let (input, width, height) = (self.input, self.width, self.height);
            let transform = &self.transform;
            let ctx = &self.ctx;
            let bands = self.bands.clone();
            let mut source = |scratch: &mut CoderScratch,
                              sink: &mut dyn FnMut(usize, &[Vec<Token>], &mut CoderScratch)|
             -> Result<(), EncodeError> {
                for &(y0, y1) in &bands {
                    let slab =
                        slab_xyb(input, width, height, transform, ctx, scratch, y0, y1, HALO)?;
                    let groups = band_ac_groups(
                        ctx,
                        scratch,
                        dim,
                        &slab,
                        dc_datas,
                        ac_tasks,
                        distp,
                        qf_threshold,
                        &plan.orders,
                        plan.prices.as_ref(),
                        plan.ytob_dc,
                        false,
                        y0,
                        y1,
                    );
                    let ac_streams: Vec<Vec<Token>> = groups
                        .iter()
                        .map(|g| remapped_tokens(&g.3.tokens[0], ac_plan_ctx))
                        .collect();
                    sink(0, &ac_streams, scratch);
                }
                Ok(())
            };
            refine_entropy_bundles_banded(
                &mut bundles,
                &ctx.thread_pool,
                &mut self.scratch,
                &mut source,
            )?;
        }
        if smooth_context_map_possible(&ac_code) {
            let groups = smooth_config_groups(&ac_code);
            let num_contexts = ac_code.context_map.len();
            let mut rows: Vec<Vec<Histogram>> = groups
                .iter()
                .map(|_| try_vec![Histogram::new(); num_contexts])
                .collect::<Result<_, _>>()?;
            self.ac_walk(
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                plan,
                &mut |encoder, band_groups| {
                    let streams: Vec<Vec<Token>> = band_groups
                        .iter()
                        .map(|g| remapped_tokens(&g.3.tokens[0], ac_plan_ctx))
                        .collect();
                    for (config, row) in groups.iter().zip(rows.iter_mut()) {
                        accumulate_context_rows(
                            &streams,
                            *config,
                            row,
                            &encoder.ctx.thread_pool,
                            &mut encoder.scratch,
                        );
                    }
                },
            )?;
            smooth_context_map_banded(
                &mut ac_code,
                &rows,
                &self.ctx.thread_pool,
                &mut self.scratch,
            );
        }
        Ok(ac_code)
    }

    /// Re-tokenize walk over the final AC groups, band by band,
    /// handing each band's groups to `visit`.
    #[allow(clippy::too_many_arguments)]
    fn ac_walk(
        &mut self,
        dc_datas: &[DcGroupData],
        ac_tasks: &[(usize, usize, usize)],
        distp: &DistanceParams,
        qf_threshold: u32,
        plan: &AcPlan,
        visit: &mut dyn FnMut(&mut Encoder<'_>, &[BandGroup]),
    ) -> Result<(), EncodeError> {
        for &(y0, y1) in &self.bands.clone() {
            let slab = self.slab(y0, y1, HALO)?;
            let groups = self.band_ac_groups(
                &slab,
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                &plan.orders,
                plan.prices.as_ref(),
                plan.ytob_dc,
                false,
                y0,
                y1,
            );
            visit(self, &groups);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit<W: std::io::Write>(
        &mut self,
        out: &mut W,
        dc_datas: &[DcGroupData],
        ac_tasks: &[(usize, usize, usize)],
        distp: &DistanceParams,
        qf_threshold: u32,
        plan: &AcPlan,
        ac_plan_ctx: &AcCtxPlan,
        skip_smoothing: bool,
        mut dc_entropy: DcEntropy,
        ac_code: &OwnedEntropyCode,
    ) -> Result<(), EncodeError> {
        let dim = self.dim;
        // LfGlobal and HfGlobal are built once and retained.
        let mut lf_global = BitWriter::new();
        write_dc_global(
            distp,
            ac_plan_ctx,
            0,
            plan.ytob_dc,
            self.ctx.cfl_frame(),
            &mut self.scratch,
            &mut lf_global,
        );
        let dc_leaf_remap = write_dc_tree_and_code_chunked(
            &dc_entropy.tree,
            &mut dc_entropy.code,
            dim.num_dc_groups,
            &mut self.scratch,
            &mut lf_global,
        );
        // A compacted tree renumbers leaves; apply the remap to the
        // retained winner tokens once, as one-shot does in place.
        if let Some(remap) = &dc_leaf_remap {
            for token in dc_entropy
                .dc
                .iter_mut()
                .chain(dc_entropy.meta.iter_mut())
                .flatten()
            {
                token.context = remap[token.context as usize];
            }
        }
        let mut hf_global = BitWriter::new();
        write_ac_global(
            self.ctx.matrices(),
            &used_quant_table_slots(dc_datas),
            &plan.orders,
            dim.num_groups,
            std::slice::from_ref(ac_code),
            &mut self.scratch,
            &mut hf_global,
        );

        // Header chunk: codestream signature, size, image metadata,
        // frame header, TOC permutation bit.
        let mut header = BitWriter::new();
        header.write(8, 0xFF);
        header.write(8, 0x0A);
        write_size_header(self.width, self.height, &mut header);
        write_image_metadata(
            &ImageMetadataParams {
                tone_mapping: ToneMappingParams {
                    intensity_target: self.config.intensity_target,
                    min_nits: 0.0,
                    relative_to_max_display: false,
                    linear_below: 0.0,
                },
                color_encoding: &self.config.color_encoding,
                alpha: None,
                black: false,
                icc_profile: self.config.icc_profile.as_deref(),
                bps: BitsPerSample::Eight,
                lossless: false,
                xyb_encoded: true,
                xyb: &self.ctx.xyb,
                grayscale: false,
                orientation: self.config.orientation,
                lossy_modular_16: false,
                extra_16: false,
                upsampling_kernel: None,
            },
            &mut self.scratch,
            &mut header,
        );
        write_frame_header_kind(
            distp.x_qm_scale,
            self.ctx.b_qm_scale(),
            distp.epf_iters,
            distp.epf_pass0_scale,
            distp.epf_quant_mul,
            distp.gab_enabled,
            false,
            &[0],
            VarDctFrameKind::Regular,
            false,
            false,
            skip_smoothing,
            false,
            self.ctx.coding,
            self.ctx.epf_channel_scale,
            FrameRole::Last,
            &mut header,
        );
        header.write(1, 0); // no TOC permutation
        header.zero_pad_to_byte();

        let single_group = dim.num_groups == 1 && dim.num_dc_groups == 1;
        // Sizing pass: DC sections from retained data, AC sections by
        // re-tokenizing bands and discarding the bytes.
        let mut dc_sizes = Vec::with_capacity(dc_datas.len());
        for i in 0..dc_datas.len() {
            let section = dc_section(dc_datas, &dc_entropy, i);
            dc_sizes.push(section.bits_written().div_ceil(8));
        }
        let mut ac_sizes = vec![0usize; dim.num_groups];
        self.ac_walk(
            dc_datas,
            ac_tasks,
            distp,
            qf_threshold,
            plan,
            &mut |_encoder, groups| {
                for group in groups {
                    let section = ac_section(&group.3, ac_plan_ctx, ac_code);
                    ac_sizes[group.3.group_idx] = section.bits_written().div_ceil(8);
                }
            },
        )?;

        let sizes: Vec<usize> = if single_group {
            // One section: LfGlobal + DC + HfGlobal + AC bitwise.
            let mut total = lf_global.bits_written() + hf_global.bits_written();
            // DC/AC bit lengths, not byte lengths, for the concat.
            total += dc_section(dc_datas, &dc_entropy, 0).bits_written();
            let mut ac_bits = 0;
            self.ac_walk(
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                plan,
                &mut |_encoder, groups| {
                    for group in groups {
                        ac_bits = ac_section(&group.3, ac_plan_ctx, ac_code).bits_written();
                    }
                },
            )?;
            vec![(total + ac_bits).div_ceil(8)]
        } else {
            let mut sizes = Vec::with_capacity(2 + dim.num_dc_groups + dim.num_groups);
            sizes.push(lf_global.bits_written().div_ceil(8));
            sizes.extend_from_slice(&dc_sizes);
            sizes.push(hf_global.bits_written().div_ceil(8));
            sizes.extend_from_slice(&ac_sizes);
            sizes
        };
        let mut toc = BitWriter::new();
        write_toc_sizes(&sizes, &mut toc);

        // Emission in counter order. All compute passes are done;
        // only IO can fail from here.
        write_container_preamble(out, 5)?;
        let mut counter = 0u32;
        let last = if single_group {
            2
        } else {
            1 + sizes.len() as u32
        };
        let mut emit_chunk = |out: &mut W, bytes: &[u8]| -> Result<(), EncodeError> {
            write_jxlp(out, counter, counter == last, bytes)?;
            counter += 1;
            Ok(())
        };
        emit_chunk(out, &header.into_bytes())?;
        emit_chunk(out, &toc.into_bytes())?;
        if single_group {
            let mut section = lf_global;
            let dc = dc_section(dc_datas, &dc_entropy, 0);
            section.append(&dc);
            section.append(&hf_global);
            let mut ac = BitWriter::new();
            self.ac_walk(
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                plan,
                &mut |_encoder, groups| {
                    for group in groups {
                        ac = ac_section(&group.3, ac_plan_ctx, ac_code);
                    }
                },
            )?;
            section.append(&ac);
            emit_chunk(out, &section_bytes(section))?;
        } else {
            emit_chunk(out, &section_bytes(lf_global))?;
            for i in 0..dc_datas.len() {
                let section = dc_section(dc_datas, &dc_entropy, i);
                emit_chunk(out, &section_bytes(section))?;
            }
            emit_chunk(out, &section_bytes(hf_global))?;
            // AC sections in group order: bands are raster-ordered, so
            // group indices arrive ascending within and across bands.
            let mut next_group = 0usize;
            let mut pending: Vec<(usize, Vec<u8>)> = Vec::new();
            let mut write_error: Option<EncodeError> = None;
            self.ac_walk(
                dc_datas,
                ac_tasks,
                distp,
                qf_threshold,
                plan,
                &mut |_encoder, groups| {
                    for group in groups {
                        let section = ac_section(&group.3, ac_plan_ctx, ac_code);
                        pending.push((group.3.group_idx, section_bytes(section)));
                    }
                    pending.sort_by_key(|(idx, _)| *idx);
                    while pending.first().is_some_and(|(idx, _)| *idx == next_group) {
                        let (_, bytes) = pending.remove(0);
                        if write_error.is_none() {
                            if let Err(e) = emit_chunk(out, &bytes) {
                                write_error = Some(e);
                            }
                        }
                        next_group += 1;
                    }
                },
            )?;
            if let Some(e) = write_error {
                return Err(e);
            }
            debug_assert_eq!(next_group, dim.num_groups);
            debug_assert!(pending.is_empty());
        }
        self.write_metadata_boxes(out)?;
        out.flush().map_err(io_err)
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
}

/// AC tokens with contexts remapped through the context plan.
fn remapped_tokens(tokens: &crate::entropy::AcTokens, plan: &AcCtxPlan) -> Vec<Token> {
    tokens
        .iter()
        .map(|mut token| {
            token.context = plan.remap(token.context);
            token
        })
        .collect()
}

/// One DC group's section from the retained winner tokens.
fn dc_section(dc_datas: &[DcGroupData], dc_entropy: &DcEntropy, group: usize) -> BitWriter {
    let (mut prefix, suffix) = write_dc_section(
        &dc_datas[group],
        &dc_entropy.dc[group],
        &dc_entropy.meta[group],
        &dc_entropy.code.as_ref(),
        dc_entropy.wp_params,
    );
    prefix.append(&suffix);
    prefix
}

/// One AC group's section under the final code.
fn ac_section(group: &PendingAcGroup, plan: &AcCtxPlan, code: &OwnedEntropyCode) -> BitWriter {
    let tokens = remapped_tokens(&group.tokens[0], plan);
    let code_ref = code.as_ref();
    let mut w = BitWriter::new();
    if code_ref.use_prefix_code {
        for token in &tokens {
            write_token(*token, &code_ref, &mut w);
        }
    } else {
        write_ans_tokens(
            &tokens,
            code_ref.context_map,
            code_ref.ans_symbols,
            code_ref.ans_reverse_maps,
            code_ref.hybrid_uint_configs,
            &mut w,
        );
    }
    w
}

/// XYB slab for rows `[y0, y1)` plus `halo` rows each side, addressed
/// absolutely.
#[allow(clippy::too_many_arguments)]
fn slab_xyb(
    input: &[u8],
    w: usize,
    h: usize,
    transform: &ColorTransform<TransferLut>,
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    y0: usize,
    y1: usize,
    halo: usize,
) -> Result<Image3F, EncodeError> {
    let top = y0.saturating_sub(halo);
    let bottom = (y1 + halo).min(h);
    let mut slab = Image3F::new_band(w, h, top, bottom - top);
    let mut bands = slab.row_bands_mut(ctx.thread_pool.num_threads());
    // Band pixel offsets in stored-row order.
    let mut offsets = Vec::with_capacity(bands.len());
    let mut pixel_start = top * w;
    for band in &bands {
        offsets.push(pixel_start);
        pixel_start += band[0].len();
    }
    ctx.thread_pool
        .steal_for_each_mut(scratch, &mut bands, |i, band, _scratch| {
            let src = &input[offsets[i] * 3..][..band[0].len() * 3];
            let [r, g, b] = band;
            transform.transform_block(src.as_chunks::<3>().0, [r.as_mut(), g.as_mut(), b.as_mut()]);
        });
    crate::xyb::to_xyb_in_place_with_fn(
        ctx.to_xyb_band,
        &ctx.xyb,
        &mut slab,
        &ctx.thread_pool,
        scratch,
    );
    Ok(slab)
}

/// Tokenize one band's AC groups in parallel, in task order.
#[allow(clippy::too_many_arguments)]
fn band_ac_groups(
    ctx: &EncodingContext,
    scratch: &mut CoderScratch,
    dim: ImageDim,
    slab: &Image3F,
    dc_datas: &[DcGroupData],
    ac_tasks: &[(usize, usize, usize)],
    distp: &DistanceParams,
    qf_threshold: u32,
    orders: &CoeffOrders,
    prices: Option<&FrozenTokenPrices>,
    ytob_dc: i32,
    collect_stats: bool,
    y0: usize,
    y1: usize,
) -> Vec<(
    usize,
    usize,
    usize,
    PendingAcGroup,
    crate::image::Image3S,
    Option<crate::group::SourceDc>,
    Option<OrderStats>,
)> {
    let tasks: Vec<(usize, usize, usize)> = ac_tasks
        .iter()
        .copied()
        .filter(|&(dc_idx, _, _)| {
            let gy = dc_idx / dim.xsize_dc_groups;
            (y0 / K_DC_GROUP_DIM..y1.div_ceil(K_DC_GROUP_DIM)).contains(&gy)
        })
        .collect();
    ctx.thread_pool
        .steal_map(scratch, tasks.len(), |t, scratch| {
            let (dc_idx, gx, gy) = tasks[t];
            let (dc_gx, dc_gy) = (dc_idx % dim.xsize_dc_groups, dc_idx / dim.xsize_dc_groups);
            let (pending, local, source, stats, _capture) = process_ac_group(
                ctx,
                scratch,
                slab,
                &dim,
                distp,
                &dc_datas[dc_idx],
                1,
                &[0],
                dc_gx,
                dc_gy,
                gx,
                gy,
                ytob_dc,
                prices,
                orders,
                &[],
                collect_stats,
                qf_threshold,
                AcGroupCapture::None,
                None,
            );
            (dc_idx, gx, gy, pending, local, source, stats)
        })
}

/// Section bytes: zero-pad to the byte the TOC size promises.
fn section_bytes(mut w: BitWriter) -> Vec<u8> {
    w.zero_pad_to_byte();
    w.into_bytes()
}

fn accumulate_ac_tokens(
    tokens: &crate::entropy::AcTokens,
    histograms: &mut [Histogram],
    remap: Option<&AcCtxPlan>,
) {
    for token in tokens.iter() {
        let context = remap.map_or(token.context as usize, |plan| {
            plan.remap(token.context) as usize
        });
        histograms[context].add(uint_encode(token.value).0);
    }
}

#[cfg(test)]
mod tests {
    use crate::{EncodeConfig, EncodeError, Speed, encode_image_chunked};

    fn photo(w: usize, h: usize) -> Vec<u8> {
        let mut img = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                img[i] = ((x * 255 / w.max(1)) as u8).wrapping_add((y % 17) as u8);
                img[i + 1] = (y * 255 / h.max(1)) as u8;
                img[i + 2] = ((x + y) % 251) as u8;
            }
        }
        img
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

    #[test]
    fn container_structure_and_band_invariance() {
        let (w, h) = (300, 2100);
        let img = photo(w, h);
        let config = EncodeConfig::default();
        let mut out = Vec::new();
        encode_image_chunked(&img, w, h, &config, 2048, &mut out).unwrap();
        let chunks = chunks(&out);
        // Header, TOC, LfGlobal, 2 DC groups, HfGlobal, 2x9 AC groups.
        assert_eq!(chunks.len(), 2 + 1 + 2 + 1 + 18);
        for (i, (counter, last, _)) in chunks.iter().enumerate() {
            assert_eq!(*counter, i as u32);
            assert_eq!(*last, i + 1 == chunks.len());
        }
        assert_eq!(&chunks[0].2[..2], &[0xFF, 0x0A]);
        // Band height does not change the codestream.
        let mut out2 = Vec::new();
        encode_image_chunked(&img, w, h, &config, 100_000, &mut out2).unwrap();
        assert_eq!(reassemble(&out), reassemble(&out2));
    }

    #[test]
    fn single_group_and_metadata() {
        let (w, h) = (64, 48);
        let img = photo(w, h);
        let mut config = EncodeConfig::default();
        config.exif = Some(b"II*\0".to_vec());
        config.xmp = Some(b"<x:xmpmeta/>".to_vec());
        let mut out = Vec::new();
        encode_image_chunked(&img, w, h, &config, 2048, &mut out).unwrap();
        // Header, TOC, one combined section.
        assert_eq!(chunks(&out).len(), 3);
        assert!(out.windows(4).any(|w| w == b"Exif"));
        assert!(out.windows(4).any(|w| w == b"xml "));
    }

    #[test]
    fn gates_write_nothing() {
        let img = photo(64, 64);
        for config in [
            EncodeConfig {
                speed: Speed::Medium,
                ..EncodeConfig::default()
            },
            EncodeConfig {
                lossless: true,
                ..EncodeConfig::default()
            },
            EncodeConfig {
                patches: true,
                ..EncodeConfig::default()
            },
            EncodeConfig {
                progressive_dc: true,
                ..EncodeConfig::default()
            },
        ] {
            let mut out = Vec::new();
            let result = encode_image_chunked(&img, 64, 64, &config, 2048, &mut out);
            assert!(matches!(result, Err(EncodeError::Unsupported(_))));
            assert!(out.is_empty());
        }
        let mut out = Vec::new();
        let result = encode_image_chunked(&img, 64, 64, &EncodeConfig::default(), 0, &mut out);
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
        let img = photo(64, 64);
        let result = encode_image_chunked(&img, 64, 64, &EncodeConfig::default(), 2048, &mut Fail);
        assert!(matches!(result, Err(EncodeError::Io(_))));
    }
}
