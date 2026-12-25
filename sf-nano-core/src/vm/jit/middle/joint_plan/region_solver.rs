//! Cost-based public cached-local residency on the Wasm loop region tree.
//!
//! This implements the `ALGORITHM4.md` public-state solver:
//! - regions are `{ root } + one node per semantic Wasm loop`
//! - rewards are weighted frame-op savings minus a simple call tax
//! - mismatch cost is paid only when residency changes at a region boundary
//! - capacities are enforced per region/bank during the final extraction pass

use crate::collections;

use crate::{
    error::WasmError,
    value_type::ValueType,
    vm::{
        jit::backend::BackendConfig,
        jit::middle::{
            budget::gp_value_budget_units,
            cell::CellId,
            cfg::{block_returns, block_traps, CfgBlock, SemanticCfg},
            joint_plan::facts::{BlockCellSummary, RowSpan},
        },
        jit::wasm::semantic_ir::{SemanticOpKind, SemanticProgram},
    },
};

const DEFAULT_ASSUMED_TRIP_COUNT: f64 = 8.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    Gp,
    Fp,
}

/// One register bank's per-block residency envelope: block `b` can host
/// `budget - peaks[b]` resident units of `bank` beside its own transient
/// operand-stack values.
#[derive(Clone, Copy)]
struct BankEnvelope<'a> {
    bank: Bank,
    peaks: &'a [usize],
    budget: usize,
}

impl BankEnvelope<'_> {
    fn region_peak(&self, node: &RegionNode) -> usize {
        node.owned_blocks
            .iter()
            .map(|&b| self.peaks[b])
            .max()
            .unwrap_or(0)
    }

    /// What holding `units` more units of `slot` costs in the region's blocks
    /// that cannot host `need` resident units: the slot's own benefit there,
    /// plus a spill and a reload around each of them.
    fn tight_block_cost(
        &self,
        node: &RegionNode,
        slot: usize,
        units: usize,
        need: usize,
        block_local_summaries: &[BlockCellSummary],
        block_weights: &[f64],
        params: &Algorithm4Params,
    ) -> f64 {
        let crossings = 2.0 * units as f64 * params.edge_cost_scale;
        node.owned_blocks
            .iter()
            .filter(|&&block| self.peaks[block] + need > self.budget)
            .map(|&block| {
                let accesses: f64 = block_local_summaries[block]
                    .slot_scores
                    .iter()
                    .filter(|score| score.slot.0 as usize == slot)
                    .map(|score| f64::from(score.access_count))
                    .sum();
                block_weights[block] * (accesses + crossings)
            })
            .sum()
    }

    /// The first region the capacity raise considers. Loop regions start
    /// at 1; the function root region (0) is raised only in the FP bank.
    /// Raising the GP root as well re-planned most functions and cost
    /// +2.0% (lua) and +2.6% (sqlite) compile instructions (callgrind,
    /// --compile-only) through downstream cache-parameter, rewrite and
    /// edge-lowering work, and CI confirmed wasmi startup/spidermonkey at
    /// -4%; the FP root alone costs +0.07% on both.
    fn first_raised_region(&self) -> usize {
        match self.bank {
            Bank::Gp => 1,
            Bank::Fp => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Algorithm4Params {
    assumed_trip_count: f64,
    edge_cost_scale: f64,
    call_tax_scale: f64,
    /// Residual per-crossing cost of a preserved-nominated resident relative
    /// to a volatile one at a direct local-JIT call: the value survives in its
    /// callee-saved register, so only the safepoint publish of a dirty cache
    /// remains (no drop, no reload). 1.0 disables the class distinction.
    preserved_keep_factor: f64,
}

impl Default for Algorithm4Params {
    fn default() -> Self {
        Self {
            assumed_trip_count: DEFAULT_ASSUMED_TRIP_COUNT,
            edge_cost_scale: 1.0,
            call_tax_scale: 1.0,
            preserved_keep_factor: 0.5,
        }
    }
}

impl Algorithm4Params {
    #[inline]
    const fn benefit_scale(&self) -> f64 {
        1.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ResidencyPolicy {
    Algorithm4(Algorithm4Params),
}

impl ResidencyPolicy {
    pub(super) fn from_env() -> Result<Self, WasmError> {
        #[cfg(any(sf_has_cache_policy_env, test))]
        {
            match std::env::var("SF_CACHE_POLICY") {
                Ok(spec) => Self::parse(&spec),
                Err(std::env::VarError::NotPresent) => Ok(Self::default()),
                Err(_) => Err(WasmError::internal("invalid SF_CACHE_POLICY")),
            }
        }

        #[cfg(not(any(sf_has_cache_policy_env, test)))]
        {
            Ok(Self::default())
        }
    }

    #[cfg(any(sf_has_cache_policy_env, test))]
    fn parse(spec: &str) -> Result<Self, WasmError> {
        let trimmed = spec.trim();
        if trimmed.is_empty() || trimmed == "algorithm4" {
            return Ok(Self::default());
        }
        // Only `algorithm4` and its parameterized form (`algorithm4:trip/
        // edge/call=…`) are supported; the named diagnostic shorthands were
        // retired — express them as `algorithm4:edge=0`, etc.
        let Some(params) = trimmed.strip_prefix("algorithm4:") else {
            return Err(WasmError::internal("unknown SF_CACHE_POLICY"));
        };
        let mut cfg = Algorithm4Params::default();
        for part in params.split(',') {
            let Some((key, value)) = part.split_once('=') else {
                return Err(WasmError::internal("invalid SF_CACHE_POLICY option"));
            };
            match key.trim() {
                "trip" => {
                    cfg.assumed_trip_count = value
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| WasmError::internal("invalid SF_CACHE_POLICY trip value"))?;
                    if cfg.assumed_trip_count <= 0.0 {
                        return Err(WasmError::internal("invalid SF_CACHE_POLICY trip value"));
                    }
                }
                "edge" => {
                    cfg.edge_cost_scale = value
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| WasmError::internal("invalid SF_CACHE_POLICY edge value"))?;
                    if cfg.edge_cost_scale < 0.0 {
                        return Err(WasmError::internal("invalid SF_CACHE_POLICY edge value"));
                    }
                }
                "call" => {
                    cfg.call_tax_scale = value
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| WasmError::internal("invalid SF_CACHE_POLICY call value"))?;
                    if cfg.call_tax_scale < 0.0 {
                        return Err(WasmError::internal("invalid SF_CACHE_POLICY call value"));
                    }
                }
                "pkeep" => {
                    cfg.preserved_keep_factor = value
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| WasmError::internal("invalid SF_CACHE_POLICY pkeep value"))?;
                    if !(0.0..=1.0).contains(&cfg.preserved_keep_factor) {
                        return Err(WasmError::internal("invalid SF_CACHE_POLICY pkeep value"));
                    }
                }
                _ => return Err(WasmError::internal("unknown SF_CACHE_POLICY option")),
            }
        }
        Ok(Self::Algorithm4(cfg))
    }
}

impl Default for ResidencyPolicy {
    fn default() -> Self {
        Self::Algorithm4(Algorithm4Params::default())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CellMeta {
    bank: Bank,
    units: usize,
    is_ref: bool,
}

#[derive(Clone, Debug, Default)]
struct RegionNode {
    children: collections::Vec<usize>,
    depth: usize,
    owned_blocks: collections::Vec<usize>,
    entry_freq: f64,
    exit_freq: f64,
    gp_capacity: usize,
    fp_capacity: usize,
}

impl RegionNode {
    fn capacity(&self, bank: Bank) -> usize {
        match bank {
            Bank::Gp => self.gp_capacity,
            Bank::Fp => self.fp_capacity,
        }
    }

    fn set_capacity(&mut self, bank: Bank, capacity: usize) {
        match bank {
            Bank::Gp => self.gp_capacity = capacity,
            Bank::Fp => self.fp_capacity = capacity,
        }
    }
}

#[derive(Clone, Debug)]
struct RegionTree {
    nodes: collections::Vec<RegionNode>,
    owner_by_block: collections::Vec<usize>,
}

#[derive(Clone, Debug)]
struct SlotDp {
    force_value: collections::Vec<[[f64; 2]; 2]>,
}

impl SlotDp {
    fn new(region_count: usize) -> Self {
        Self {
            force_value: collections::vec![[[0.0; 2]; 2]; region_count],
        }
    }

    #[inline]
    fn best(&self, region: usize, parent_state: usize) -> f64 {
        self.force_value[region][parent_state][0].max(self.force_value[region][parent_state][1])
    }
}

/// The residency solver's output: per-block resident sets plus the
/// function-scope preserved-class nomination the residency was priced with.
pub(super) struct ResidencySolution {
    /// Each block's resident row, as a span into `resident_arena`.
    pub block_residents: collections::Vec<RowSpan>,
    pub resident_arena: collections::Vec<CellId>,
    pub preferred_preserved: collections::Vec<bool>,
}

pub(super) fn solve_public_cache_sets(
    semantic: &SemanticProgram,
    cfg: &SemanticCfg,
    config: BackendConfig,
    block_peak_gp: &[usize],
    block_peak_fp: &[usize],
    block_local_summaries: &[BlockCellSummary],
    is_local_func: &[bool],
    policy: ResidencyPolicy,
) -> ResidencySolution {
    let gp_dynamic_budget = config.allocatable_gp_dynamic_budget();
    let fp_dynamic_budget = config.fp_dynamic_budget;
    let local_count = semantic.local_count as usize;
    if cfg.blocks.is_empty() || local_count == 0 {
        return ResidencySolution {
            block_residents: collections::vec![RowSpan::default(); cfg.blocks.len()],
            resident_arena: collections::Vec::new(),
            preferred_preserved: collections::vec![false; local_count],
        };
    }

    let ResidencyPolicy::Algorithm4(policy_params) = policy;
    let mut regions = build_region_tree(semantic, cfg, &policy_params);
    let cell_meta = build_cell_meta(&semantic.local_types, local_count, config.gp_unit_bytes);
    let block_weights = compute_block_weights(&regions, &policy_params);
    let call_counts = compute_block_call_counts(semantic, cfg, is_local_func);
    let (peak_gp, peak_fp) = (block_peak_gp, block_peak_fp);

    for region in &mut regions.nodes {
        let mut gp_headroom = 0usize;
        let mut fp_headroom = 0usize;
        for &block_index in &region.owned_blocks {
            gp_headroom = gp_headroom.max(peak_gp[block_index]);
            fp_headroom = fp_headroom.max(peak_fp[block_index]);
        }
        region.gp_capacity = usize::from(gp_dynamic_budget).saturating_sub(gp_headroom);
        region.fp_capacity = usize::from(fp_dynamic_budget).saturating_sub(fp_headroom);
    }

    let region_count = regions.nodes.len();
    let mut benefit = collections::vec![collections::vec![0.0; local_count]; region_count];
    let mut survivable_call_weight = collections::vec![0.0; region_count];
    let mut barrier_call_weight = collections::vec![0.0; region_count];

    for (block_index, region_id) in regions.owner_by_block.iter().copied().enumerate() {
        let weight = block_weights[block_index];
        for score in &block_local_summaries[block_index].slot_scores {
            let slot_index = score.slot.0 as usize;
            let access_count = f64::from(score.access_count);
            if access_count > 0.0 {
                benefit[region_id][slot_index] += weight * access_count;
            }
        }
        survivable_call_weight[region_id] +=
            weight * f64::from(call_counts.survivable[block_index]);
        barrier_call_weight[region_id] += weight * f64::from(call_counts.barrier[block_index]);
    }

    // When no region of a bank was raised, every selection in that bank
    // already fits every owned block's envelope, so the bank's post-solve
    // verification and per-block clamp below are provable no-ops —
    // skipping them keeps the tiniest modules' compile time flat (arm64
    // startup/coremark measured -2.45% with them unconditional).
    let envelopes = [
        BankEnvelope {
            bank: Bank::Gp,
            peaks: peak_gp,
            budget: usize::from(gp_dynamic_budget),
        },
        BankEnvelope {
            bank: Bank::Fp,
            peaks: peak_fp,
            budget: usize::from(fp_dynamic_budget),
        },
    ];
    let raised = envelopes.map(|envelope| {
        raise_starved_capacities(
            &mut regions,
            &cell_meta,
            &benefit,
            block_local_summaries,
            &block_weights,
            envelope,
            &policy_params,
        )
    });

    let preferred_preserved = nominate_preserved(
        &cell_meta,
        &benefit,
        &survivable_call_weight,
        config,
        &policy_params,
    );

    // Class-aware call tax: a barrier call (non-local direct, indirect, ref)
    // kills every resident, so everyone pays full freight there. A survivable
    // call kills only volatile-class residents; a preserved-nominated resident
    // rides it out in its callee-saved register and pays only the residual
    // safepoint-publish factor.
    let mut call_tax = collections::vec![collections::vec![0.0; local_count]; region_count];
    for region_id in 0..region_count {
        for (slot_index, meta) in cell_meta.iter().copied().enumerate() {
            let survivable_factor = if preferred_preserved[slot_index] {
                policy_params.preserved_keep_factor
            } else {
                1.0
            };
            call_tax[region_id][slot_index] = (barrier_call_weight[region_id]
                + survivable_call_weight[region_id] * survivable_factor)
                * meta.units as f64;
        }
    }
    let mut selected = collections::vec![collections::vec![false; local_count]; region_count];
    solve_bank(
        Bank::Gp,
        &regions,
        &cell_meta,
        &benefit,
        &call_tax,
        &policy_params,
        &mut selected,
    );
    solve_bank(
        Bank::Fp,
        &regions,
        &cell_meta,
        &benefit,
        &call_tax,
        &policy_params,
        &mut selected,
    );

    for (envelope, raised) in envelopes.iter().zip(raised) {
        if raised {
            verify_raised_extras(
                &regions,
                &cell_meta,
                &benefit,
                block_local_summaries,
                &block_weights,
                *envelope,
                &policy_params,
                &mut selected,
            );
        }
    }
    let region_residents = selected
        .iter()
        .map(|cells| {
            cells
                .iter()
                .enumerate()
                .filter_map(|(slot, is_selected)| is_selected.then_some(CellId(slot as u16)))
                .collect::<collections::Vec<_>>()
        })
        .collect::<collections::Vec<_>>();
    let mut resident_arena = collections::Vec::new();
    let mut block_residents = collections::Vec::with_capacity(cfg.blocks.len());
    let mut row = collections::Vec::new();
    for (block_index, &owner) in regions.owner_by_block.iter().enumerate() {
        row.clear();
        row.extend_from_slice(&region_residents[owner]);
        for (envelope, raised) in envelopes.iter().zip(raised) {
            if raised {
                clamp_block_residents(
                    &mut row,
                    envelope.peaks[block_index],
                    &benefit[owner],
                    &cell_meta,
                    *envelope,
                );
            }
        }
        block_residents.push(RowSpan {
            offset: resident_arena.len() as u32,
            len: row.len() as u32,
        });
        resident_arena.extend_from_slice(&row);
    }
    ResidencySolution {
        block_residents,
        resident_arena,
        preferred_preserved,
    }
}

/// Raise a region's residency capacity past its transient-peak blocks
/// when the extra residents pay for riding around them.
///
/// A region's capacity subtracts the WORST owned block's SSA transient
/// peak — one expression-heavy block can tax the residency of a whole
/// hot loop (LZ4_decompress_safe: one peak-4 block held a 45-block
/// loop region at capacity 3 while six locals carried near-equal
/// benefit). Whole-block demotion is usually a bad trade because peak
/// blocks are often hot and the incumbent residents earn real benefit
/// inside them; instead the capacity is raised so the solver may admit
/// more residents, and `clamp_block_residents` afterwards evicts the
/// lowest-value residents ONLY in the specific blocks whose transient
/// peak cannot host them — the rewrite layer's edge repair reconciles
/// the per-block difference. An extra resident is only worth admitting
/// when its benefit outside the blocks too tight to host it exceeds the
/// per-execution spill/reload crossings around them; the greedy accepts
/// extras individually on that account. Each further extra finds more blocks
/// too tight, so a few deep blocks do not hold back a region of shallow ones.
///
/// Both banks take the same account over their loop regions, and the FP
/// bank also over the function root (see `first_raised_region`): c-ray's
/// loop-free `ray_sphere` keeps 14 f64 locals in one root region whose
/// entry block peaks at 10 FP stack values while no other block exceeds
/// 5, which held the whole function to 4 FP residents out of x86-64's 14.
fn raise_starved_capacities(
    regions: &mut RegionTree,
    cell_meta: &[CellMeta],
    benefit: &[collections::Vec<f64>],
    block_local_summaries: &[BlockCellSummary],
    block_weights: &[f64],
    envelope: BankEnvelope<'_>,
    params: &Algorithm4Params,
) -> bool {
    let mut any_raised = false;
    for region_id in envelope.first_raised_region()..regions.nodes.len() {
        let node = &regions.nodes[region_id];
        let peak = envelope.region_peak(node);
        let capacity = envelope.budget.saturating_sub(peak);
        // Every block as deep as the worst one: any extra is tight everywhere.
        if node.owned_blocks.iter().all(|&b| envelope.peaks[b] == peak) {
            continue;
        }
        let is_candidate = |slot: usize, value: f64| {
            value > 0.0 && cell_meta[slot].bank == envelope.bank && !cell_meta[slot].is_ref
        };
        // Starvation gate before any ranking work: startup pays for this
        // pass on every compile, and most regions have fewer live
        // candidates than capacity (ffmpeg measured -4.5% ungated).
        let candidate_units: usize = benefit[region_id]
            .iter()
            .enumerate()
            .filter(|&(slot, &value)| is_candidate(slot, value))
            .map(|(slot, _)| cell_meta[slot].units)
            .sum();
        if candidate_units <= capacity {
            continue;
        }
        let mut ranked: collections::Vec<(usize, f64)> = benefit[region_id]
            .iter()
            .copied()
            .enumerate()
            .filter(|&(slot, value)| is_candidate(slot, value))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));
        // Walk candidates in benefit order past the current capacity and
        // admit each extra only if it pays for its own crossings.
        let mut units_used = 0usize;
        let mut accepted_units = 0usize;
        for &(slot, value) in &ranked {
            let units = cell_meta[slot].units;
            let need = units_used + units;
            if need <= capacity {
                units_used = need;
                continue;
            }
            if need > envelope.budget {
                continue;
            }
            let cost = envelope.tight_block_cost(
                node,
                slot,
                units,
                need,
                block_local_summaries,
                block_weights,
                params,
            );
            if value > cost {
                units_used = need;
                accepted_units += units;
            }
        }
        if accepted_units > 0 {
            regions.nodes[region_id].set_capacity(envelope.bank, capacity + accepted_units);
            any_raised = true;
        }
    }
    any_raised
}

/// Deselect raised extras that the solved plan cannot afford.
///
/// The DP prices call taxes but not the tight-block crossings a raised
/// capacity implies, so it can admit a different extra than the raise
/// account evaluated. With the final selection known, the check is
/// exact: in every region whose selected units of the bank overflow some
/// owned block's envelope, the overflow set (lowest-benefit selected
/// slots) must each pay for their tight-block crossings; those that
/// cannot are deselected region-wide (spectralnorm measured -3.2%
/// without this).
fn verify_raised_extras(
    regions: &RegionTree,
    cell_meta: &[CellMeta],
    benefit: &[collections::Vec<f64>],
    block_local_summaries: &[BlockCellSummary],
    block_weights: &[f64],
    envelope: BankEnvelope<'_>,
    params: &Algorithm4Params,
    selected: &mut [collections::Vec<bool>],
) {
    for region_id in envelope.first_raised_region()..regions.nodes.len() {
        let node = &regions.nodes[region_id];
        let peak = envelope.region_peak(node);
        let room = envelope.budget.saturating_sub(peak);
        let mut chosen: collections::Vec<(usize, f64)> = selected[region_id]
            .iter()
            .copied()
            .enumerate()
            .filter(|&(slot, is_selected)| is_selected && cell_meta[slot].bank == envelope.bank)
            .map(|(slot, _)| (slot, benefit[region_id][slot]))
            .collect();
        let total_units: usize = chosen.iter().map(|&(slot, _)| cell_meta[slot].units).sum();
        if total_units <= room {
            continue;
        }
        chosen.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal));
        let mut need = total_units;
        for &(slot, value) in &chosen {
            if need <= room {
                break;
            }
            let units = cell_meta[slot].units;
            let cost = envelope.tight_block_cost(
                node,
                slot,
                units,
                need,
                block_local_summaries,
                block_weights,
                params,
            );
            if value <= cost {
                selected[region_id][slot] = false;
            }
            need = need.saturating_sub(units);
        }
    }
}

/// Enforce the per-block correctness envelope after solving: a block can
/// host only `budget - transient_peak(block)` resident units, so blocks
/// whose peak exceeds their region's assumption shed their lowest-benefit
/// residents locally. Edge repair materializes the reload on re-entry.
fn clamp_block_residents(
    slots: &mut collections::Vec<CellId>,
    block_peak: usize,
    region_benefit: &[f64],
    cell_meta: &[CellMeta],
    envelope: BankEnvelope<'_>,
) {
    let allowed = envelope.budget.saturating_sub(block_peak);
    let in_bank = |cell: &CellId| cell_meta[cell.0 as usize].bank == envelope.bank;
    let mut units: usize = slots
        .iter()
        .filter(|cell| in_bank(cell))
        .map(|cell| cell_meta[cell.0 as usize].units)
        .sum();
    while units > allowed {
        let Some((drop_index, _)) = slots
            .iter()
            .enumerate()
            .filter(|(_, cell)| in_bank(cell))
            .min_by(|a, b| {
                let va = region_benefit[a.1 .0 as usize];
                let vb = region_benefit[b.1 .0 as usize];
                va.partial_cmp(&vb).unwrap_or(core::cmp::Ordering::Equal)
            })
        else {
            break;
        };
        units -= cell_meta[slots[drop_index].0 as usize].units;
        slots.remove(drop_index);
    }
}

/// Function-scope preserved-class nomination.
///
/// A local is nominated when the trip-weighted tax relief it would earn at
/// survivable calls (summed over the regions where it has any access benefit,
/// i.e. everywhere it could plausibly be resident) amortizes the per-lane
/// save/restore overhead a callee-saved register costs the function. Winners
/// are chosen by descending relief and clamped to the bank's preserved-lane
/// capacity in budget units, slot index as the deterministic tiebreaker.
/// Reference-typed locals are never nominated: they must be frame-visible
/// across every call boundary for GC-root visibility.
fn nominate_preserved(
    cell_meta: &[CellMeta],
    benefit: &[collections::Vec<f64>],
    survivable_call_weight: &[f64],
    config: BackendConfig,
    params: &Algorithm4Params,
) -> collections::Vec<bool> {
    let mut preferred = collections::vec![false; cell_meta.len()];
    let relief_factor = 1.0 - params.preserved_keep_factor;
    if relief_factor <= 0.0 {
        return preferred;
    }
    for bank in [Bank::Gp, Bank::Fp] {
        let capacity = usize::from(match bank {
            Bank::Gp => config.gp_preserved_dynamic,
            Bank::Fp => config.fp_preserved_dynamic,
        });
        if capacity == 0 {
            continue;
        }
        let overhead = f64::from(config.preserved_lane_save_overhead);
        let mut candidates: collections::Vec<(f64, usize)> = collections::Vec::new();
        for (slot_index, meta) in cell_meta.iter().copied().enumerate() {
            if meta.bank != bank || meta.is_ref {
                continue;
            }
            let mut relief = 0.0;
            for (region_id, weight) in survivable_call_weight.iter().copied().enumerate() {
                if weight > 0.0 && benefit[region_id][slot_index] > 0.0 {
                    relief += weight * relief_factor * meta.units as f64;
                }
            }
            if relief > overhead * meta.units as f64 {
                candidates.push((relief, slot_index));
            }
        }
        candidates.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let mut used = 0usize;
        for (_, slot_index) in candidates {
            let units = cell_meta[slot_index].units;
            if used + units > capacity {
                continue;
            }
            preferred[slot_index] = true;
            used += units;
            if used == capacity {
                break;
            }
        }
    }
    preferred
}

fn solve_bank(
    bank: Bank,
    regions: &RegionTree,
    cell_meta: &[CellMeta],
    benefit: &[collections::Vec<f64>],
    call_tax: &[collections::Vec<f64>],
    params: &Algorithm4Params,
    selected: &mut [collections::Vec<bool>],
) {
    let slots = cell_meta
        .iter()
        .enumerate()
        .filter_map(|(slot_index, meta)| (meta.bank == bank).then_some(slot_index))
        .collect::<collections::Vec<_>>();
    if slots.is_empty() {
        return;
    }

    let capacities = regions
        .nodes
        .iter()
        .map(|region| region.capacity(bank))
        .collect::<collections::Vec<_>>();
    let mut slot_dps = slots
        .iter()
        .map(|_| SlotDp::new(regions.nodes.len()))
        .collect::<collections::Vec<_>>();

    for (slot_pos, &slot_index) in slots.iter().enumerate() {
        compute_slot_dp(
            slot_index,
            cell_meta[slot_index],
            regions,
            benefit,
            call_tax,
            params,
            &mut slot_dps[slot_pos],
        );
    }

    // Regions are numbered before the ones inside them, so a region's parent is
    // done when its turn comes. This does not recurse: a guest decides how deep
    // its loops nest, and would overflow the native stack.
    let mut parents = collections::vec![0; regions.nodes.len()];
    for (region_id, region) in regions.nodes.iter().enumerate() {
        for &child in &region.children {
            parents[child] = region_id;
        }
    }
    for region_id in 0..regions.nodes.len() {
        let (done, rest) = selected.split_at_mut(region_id);
        extract_feasible_states(
            region_id,
            done.get(parents[region_id]).map(|parent| parent.as_slice()),
            &slots,
            cell_meta,
            capacities[region_id],
            &slot_dps,
            &mut rest[0],
        );
    }
}

fn compute_slot_dp(
    slot_index: usize,
    meta: CellMeta,
    regions: &RegionTree,
    benefit: &[collections::Vec<f64>],
    call_tax: &[collections::Vec<f64>],
    params: &Algorithm4Params,
    dp: &mut SlotDp,
) {
    let units = meta.units as f64;
    for region_id in (0..regions.nodes.len()).rev() {
        let region = &regions.nodes[region_id];
        let reward = benefit[region_id][slot_index] * params.benefit_scale()
            - call_tax[region_id][slot_index] * params.call_tax_scale;

        let mut child_if_absent = 0.0;
        let mut child_if_resident = 0.0;
        for &child in &region.children {
            child_if_absent += dp.best(child, 0);
            child_if_resident += dp.best(child, 1);
        }

        for parent_state in 0..=1 {
            dp.force_value[region_id][parent_state][0] =
                child_if_absent - edge_cost(regions, region_id, parent_state, 0, units, params);
            dp.force_value[region_id][parent_state][1] = reward + child_if_resident
                - edge_cost(regions, region_id, parent_state, 1, units, params);
        }
    }
}

/// Chooses the residents of one region, given those of its parent, which the
/// root does not have.
fn extract_feasible_states(
    region_id: usize,
    parent_selection: Option<&[bool]>,
    bank_slots: &[usize],
    cell_meta: &[CellMeta],
    cap: usize,
    slot_dps: &[SlotDp],
    selected: &mut [bool],
) {
    let neg_inf = f64::NEG_INFINITY;
    let row_len = cap + 1;
    // Backtracking needs every take/not-take decision, but the value DP reads
    // only the immediately preceding row. Keep the decisions dense and roll
    // two value rows instead of materializing and zeroing a full value matrix.
    let mut values = collections::vec![neg_inf; row_len];
    let mut next_values = collections::vec![neg_inf; row_len];
    let mut take = collections::vec![false; (bank_slots.len() + 1) * row_len];

    values[0] = 0.0;

    // Knapsack ties break toward the earliest item (`candidate > best` is
    // strict), and a slot whose benefit sits deep in the subtree has the same
    // resident-vs-absent gain here as a weaker sibling (the deep benefit
    // appears in both branches). Order items by descending resident-subtree
    // potential so a tie commits continuity to the slot with the most to lose
    // downstream, then by slot index for determinism.
    let parent_state_for =
        |slot_index: usize| parent_selection.map_or(0, |parent| usize::from(parent[slot_index]));
    let mut order = (0..bank_slots.len()).collect::<collections::Vec<_>>();
    order.sort_unstable_by(|&a, &b| {
        let pot_a = slot_dps[a].force_value[region_id][parent_state_for(bank_slots[a])][1];
        let pot_b = slot_dps[b].force_value[region_id][parent_state_for(bank_slots[b])][1];
        pot_b
            .partial_cmp(&pot_a)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then(bank_slots[a].cmp(&bank_slots[b]))
    });

    for (row, &item_index) in order.iter().enumerate() {
        let slot_index = bank_slots[item_index];
        let weight = cell_meta[slot_index].units;
        let parent_state = parent_state_for(slot_index);
        let absent = slot_dps[item_index].force_value[region_id][parent_state][0];
        let resident = slot_dps[item_index].force_value[region_id][parent_state][1];

        for used in 0..=cap {
            let mut best = values[used] + absent;
            let mut choose_resident = false;
            if used >= weight {
                let candidate = values[used - weight] + resident;
                if candidate > best {
                    best = candidate;
                    choose_resident = true;
                }
            }
            next_values[used] = best;
            take[(row + 1) * row_len + used] = choose_resident;
        }
        core::mem::swap(&mut values, &mut next_values);
    }

    let mut used = 0usize;
    for candidate in 1..=cap {
        if values[candidate] > values[used] {
            used = candidate;
        }
    }

    for row in (0..order.len()).rev() {
        let slot_index = bank_slots[order[row]];
        let chose_resident = take[(row + 1) * row_len + used];
        selected[slot_index] = chose_resident;
        if chose_resident {
            used = used.saturating_sub(cell_meta[slot_index].units);
        }
    }
}

fn edge_cost(
    regions: &RegionTree,
    region_id: usize,
    parent_state: usize,
    state: usize,
    units: f64,
    params: &Algorithm4Params,
) -> f64 {
    let region = &regions.nodes[region_id];
    if parent_state == state {
        return 0.0;
    }
    if region_id == 0 {
        if state == 1 {
            region.entry_freq * units * params.edge_cost_scale
        } else {
            0.0
        }
    } else {
        (region.entry_freq + region.exit_freq) * units * params.edge_cost_scale
    }
}

/// The most cells of the solver's tables, which have a row for each region and
/// a column for each local: about 50 bytes per cell. 75,000 loops and 4,000
/// locals, in a module of 1 MB, took 14 GB.
const MAX_SOLVER_CELLS: usize = 1 << 20;

/// The function's loops as a tree of regions. If they are too many for the
/// solver, the whole function is one region, as if it had none.
fn build_region_tree(
    semantic: &SemanticProgram,
    cfg: &SemanticCfg,
    params: &Algorithm4Params,
) -> RegionTree {
    let mut nodes = collections::vec![RegionNode {
        entry_freq: 1.0,
        exit_freq: 1.0,
        ..RegionNode::default()
    }];
    // The innermost open loop's region, and the region each open scope restores
    // when it ends.
    let mut current = 0usize;
    let mut outer = collections::Vec::<usize>::new();

    // Blocks are sorted by range, so one walk over the ops also reaches every
    // block's anchor in order.
    let mut owner_by_block = collections::Vec::with_capacity(cfg.blocks.len());
    let mut blocks = cfg.blocks.iter();
    let mut anchor = blocks.next().map(|block| region_anchor(semantic, block));

    let loops = (semantic.ops.iter())
        .filter(|op| matches!(op.kind, SemanticOpKind::Loop { .. }))
        .count();
    let split_loops = loops.saturating_mul(semantic.local_count.into()) <= MAX_SOLVER_CELLS;

    for (index, op) in semantic.ops.iter().enumerate() {
        match op.kind {
            SemanticOpKind::Loop { .. } if !split_loops => outer.push(current),
            SemanticOpKind::Loop { .. } => {
                let region_id = nodes.len();
                nodes.push(RegionNode {
                    depth: nodes[current].depth + 1,
                    ..RegionNode::default()
                });
                nodes[current].children.push(region_id);
                outer.push(current);
                current = region_id;
            }
            SemanticOpKind::Block { .. }
            | SemanticOpKind::If { .. }
            | SemanticOpKind::TryTable { .. } => outer.push(current),
            SemanticOpKind::End => current = outer.pop().unwrap_or(current),
            // These open and close no scope.
            SemanticOpKind::Primitive(_)
            | SemanticOpKind::LocalGet { .. }
            | SemanticOpKind::LocalSet { .. }
            | SemanticOpKind::LocalTee { .. }
            | SemanticOpKind::Else { .. }
            | SemanticOpKind::Br { .. }
            | SemanticOpKind::BrIf { .. }
            | SemanticOpKind::BrOnNull { .. }
            | SemanticOpKind::BrOnNonNull { .. }
            | SemanticOpKind::BrOnCast { .. }
            | SemanticOpKind::BrOnCastFail { .. }
            | SemanticOpKind::BrTable { .. }
            | SemanticOpKind::CallDirect { .. }
            | SemanticOpKind::CallIndirect { .. }
            | SemanticOpKind::CallRef { .. }
            | SemanticOpKind::ReturnCallDirect { .. }
            | SemanticOpKind::ReturnCallIndirect { .. }
            | SemanticOpKind::ReturnCallRef { .. }
            | SemanticOpKind::ReturnVoid
            | SemanticOpKind::ReturnOne
            | SemanticOpKind::Return { .. }
            | SemanticOpKind::Throw { .. }
            | SemanticOpKind::ThrowRef
            | SemanticOpKind::AllocExnRef { .. }
            | SemanticOpKind::RaiseRef
            | SemanticOpKind::OnThrow { .. }
            | SemanticOpKind::StackInFrame { .. }
            | SemanticOpKind::Catch { .. } => {}
        }
        if anchor == Some(index) {
            nodes[current].owned_blocks.push(owner_by_block.len());
            owner_by_block.push(current);
            anchor = blocks.next().map(|block| region_anchor(semantic, block));
        }
    }

    for region_id in 1..nodes.len() {
        let header_weight = block_weight(nodes[region_id].depth, params);
        let entry_freq = header_weight / params.assumed_trip_count;
        nodes[region_id].entry_freq = entry_freq;
        nodes[region_id].exit_freq = entry_freq;
    }

    RegionTree {
        nodes,
        owner_by_block,
    }
}

/// The op whose region owns `block`: the first one that does not open a scope,
/// so a block that enters a loop belongs to that loop.
fn region_anchor(semantic: &SemanticProgram, block: &CfgBlock) -> usize {
    block
        .range
        .clone()
        .find(|&semantic_index| {
            !matches!(
                semantic.ops[semantic_index].kind,
                SemanticOpKind::Block { .. }
                    | SemanticOpKind::Loop { .. }
                    | SemanticOpKind::TryTable { .. }
            )
        })
        .unwrap_or(block.range.start)
}

fn build_cell_meta(
    local_types: &[ValueType],
    local_count: usize,
    gp_unit_bytes: u8,
) -> collections::Vec<CellMeta> {
    (0..local_count)
        .map(|slot_index| {
            let ty = local_types
                .get(slot_index)
                .copied()
                .unwrap_or(ValueType::I64);
            if ty.is_fp() {
                CellMeta {
                    bank: Bank::Fp,
                    units: 1,
                    is_ref: false,
                }
            } else {
                CellMeta {
                    bank: Bank::Gp,
                    units: gp_value_budget_units(ty, gp_unit_bytes),
                    is_ref: ty.is_ref(),
                }
            }
        })
        .collect()
}

fn compute_block_weights(regions: &RegionTree, params: &Algorithm4Params) -> collections::Vec<f64> {
    regions
        .owner_by_block
        .iter()
        .copied()
        .map(|owner| block_weight(regions.nodes[owner].depth, params))
        .collect()
}

fn block_weight(depth: usize, params: &Algorithm4Params) -> f64 {
    let mut weight = 1.0;
    for _ in 0..depth {
        weight *= params.assumed_trip_count;
    }
    weight
}

/// Per-block call counts split by cache-survival class: `survivable` counts
/// direct calls to local JIT functions (the only calls the machine can carry a
/// preserved-lane cache across), `barrier` counts everything else (non-local
/// direct, indirect, ref) — those still kill every cached resident.
struct BlockCallCounts {
    survivable: collections::Vec<u32>,
    barrier: collections::Vec<u32>,
}

fn compute_block_call_counts(
    semantic: &SemanticProgram,
    cfg: &SemanticCfg,
    is_local_func: &[bool],
) -> BlockCallCounts {
    let mut survivable = collections::vec![0u32; cfg.blocks.len()];
    let mut barrier = collections::vec![0u32; cfg.blocks.len()];
    for (block_index, block) in cfg.blocks.iter().enumerate() {
        // Calls on a statically trapping path never cross a live cache
        // boundary: execution cannot return to a successor that consumes the
        // resident locals. Pricing these panic/bounds-check slow paths as if
        // every loop iteration crossed the call systematically evicts the hot
        // loop locals they guard.
        if block_traps(semantic, block) {
            continue;
        }
        // Likewise once a returning block has read its last local, as in
        // `return error(x)`: no resident is needed after such a call.
        let mut counted = block.range.clone();
        if block_returns(semantic, block) {
            let last_read = counted
                .clone()
                .rev()
                .find(|&index| matches!(semantic.ops[index].kind, SemanticOpKind::LocalGet { .. }));
            counted.end = last_read.unwrap_or(counted.start);
        }
        for semantic_index in counted {
            match semantic.ops[semantic_index].kind {
                SemanticOpKind::CallDirect { callee, .. }
                    if is_local_func.get(callee as usize).copied().unwrap_or(false) =>
                {
                    survivable[block_index] += 1;
                }
                SemanticOpKind::CallDirect { .. }
                | SemanticOpKind::CallIndirect { .. }
                | SemanticOpKind::CallRef { .. } => {
                    barrier[block_index] += 1;
                }
                // No resident is needed after a tail call, and the others
                // call nothing.
                SemanticOpKind::ReturnCallDirect { .. }
                | SemanticOpKind::ReturnCallIndirect { .. }
                | SemanticOpKind::ReturnCallRef { .. }
                | SemanticOpKind::Primitive(_)
                | SemanticOpKind::LocalGet { .. }
                | SemanticOpKind::LocalSet { .. }
                | SemanticOpKind::LocalTee { .. }
                | SemanticOpKind::Block { .. }
                | SemanticOpKind::Loop { .. }
                | SemanticOpKind::If { .. }
                | SemanticOpKind::Else { .. }
                | SemanticOpKind::End
                | SemanticOpKind::TryTable { .. }
                | SemanticOpKind::Br { .. }
                | SemanticOpKind::BrIf { .. }
                | SemanticOpKind::BrOnNull { .. }
                | SemanticOpKind::BrOnNonNull { .. }
                | SemanticOpKind::BrOnCast { .. }
                | SemanticOpKind::BrOnCastFail { .. }
                | SemanticOpKind::BrTable { .. }
                | SemanticOpKind::ReturnVoid
                | SemanticOpKind::ReturnOne
                | SemanticOpKind::Return { .. }
                | SemanticOpKind::Throw { .. }
                | SemanticOpKind::ThrowRef
                | SemanticOpKind::AllocExnRef { .. }
                | SemanticOpKind::RaiseRef
                | SemanticOpKind::OnThrow { .. }
                | SemanticOpKind::StackInFrame { .. }
                | SemanticOpKind::Catch { .. } => {}
            }
        }
    }
    BlockCallCounts {
        survivable,
        barrier,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::middle::joint_plan::facts::CellScore;

    #[test]
    fn feasible_extraction_backtracks_the_best_capacity_choice() {
        let regions = RegionTree {
            nodes: collections::vec![
                RegionNode {
                    children: collections::vec![1, 2],
                    entry_freq: 1.0,
                    exit_freq: 1.0,
                    gp_capacity: 1,
                    ..RegionNode::default()
                },
                RegionNode {
                    entry_freq: 1.0,
                    exit_freq: 1.0,
                    gp_capacity: 1,
                    ..RegionNode::default()
                },
                RegionNode {
                    entry_freq: 1.0,
                    exit_freq: 1.0,
                    gp_capacity: 1,
                    ..RegionNode::default()
                },
            ],
            owner_by_block: collections::Vec::new(),
        };
        let cell_meta = collections::vec![
            CellMeta {
                bank: Bank::Gp,
                units: 1,
                is_ref: false,
            },
            CellMeta {
                bank: Bank::Gp,
                units: 1,
                is_ref: false,
            },
            CellMeta {
                bank: Bank::Gp,
                units: 1,
                is_ref: false,
            },
        ];
        let benefit = collections::vec![
            collections::vec![0.0, 0.0, 0.0],
            collections::vec![0.0, 0.0, 0.0],
            collections::vec![0.0, 2.0, 3.0],
        ];
        let call_tax = collections::vec![
            collections::vec![0.0, 0.0, 0.0],
            collections::vec![0.0, 0.0, 0.0],
            collections::vec![0.0, 0.0, 0.0],
        ];
        let mut selected = collections::vec![collections::vec![false; 3]; 3];

        solve_bank(
            Bank::Gp,
            &regions,
            &cell_meta,
            &benefit,
            &call_tax,
            &Algorithm4Params::default(),
            &mut selected,
        );

        assert!(
            selected.iter().all(|region| region[2] && !region[1]),
            "the one-slot plan should carry the higher-value local2, not reconstruct the weaker local1; selected={selected:?}"
        );
    }

    #[test]
    fn raise_looks_past_every_deep_block_that_pays() {
        // Twenty shallow blocks, and one block at each of two deeper levels.
        let mut peaks = collections::vec![1usize; 22];
        peaks[20] = 5;
        peaks[21] = 6;
        let mut regions = RegionTree {
            nodes: collections::vec![
                RegionNode::default(),
                RegionNode {
                    owned_blocks: (0..22).collect(),
                    gp_capacity: 2,
                    ..RegionNode::default()
                },
            ],
            owner_by_block: collections::vec![1; 22],
        };
        let meta = collections::vec![
            CellMeta {
                bank: Bank::Gp,
                units: 1,
                is_ref: false,
            };
            5
        ];
        // Four cells read in each shallow block, and one read only once.
        let summary = |cells: core::ops::Range<u16>| BlockCellSummary {
            slot_scores: cells
                .map(|cell| CellScore {
                    slot: CellId(cell),
                    access_count: 1,
                })
                .collect(),
        };
        let mut summaries = collections::vec![summary(0..4); 20];
        summaries[0] = summary(0..5);
        summaries.resize(22, BlockCellSummary::default());
        let benefit = collections::vec![
            collections::vec![0.0; 5],
            collections::vec![20.0, 20.0, 20.0, 20.0, 1.0],
        ];
        let envelope = BankEnvelope {
            bank: Bank::Gp,
            peaks: &peaks,
            budget: 8,
        };

        assert!(raise_starved_capacities(
            &mut regions,
            &meta,
            &benefit,
            &summaries,
            &[1.0; 22],
            envelope,
            &Algorithm4Params::default(),
        ));
        assert_eq!(
            regions.nodes[1].gp_capacity, 4,
            "both deep blocks are passed for cells that pay, not for the fifth"
        );
    }

    fn nomination_config(gp_preserved: u8, overhead: u8) -> BackendConfig {
        BackendConfig::with_volatility(8, 8, gp_preserved, 1, 8, 0, 4, 4, false, 3)
            .with_preserved_lane_save_overhead(overhead)
    }

    #[test]
    fn nomination_requires_relief_to_amortize_the_lane_overhead() {
        let meta = collections::vec![
            CellMeta {
                bank: Bank::Gp,
                units: 1,
                is_ref: false,
            };
            2
        ];
        // One region; slot0 has benefit there, slot1 does not.
        let benefit = collections::vec![collections::vec![10.0, 0.0]];
        let params = Algorithm4Params::default();
        // Relief = weight * (1 - pkeep) = 8 * 0.5 = 4 > overhead 3: nominated.
        let nominated =
            nominate_preserved(&meta, &benefit, &[8.0], nomination_config(6, 3), &params);
        assert_eq!(nominated, collections::vec![true, false]);
        // Relief 4 <= overhead 4: not nominated.
        let nominated =
            nominate_preserved(&meta, &benefit, &[8.0], nomination_config(6, 4), &params);
        assert_eq!(nominated, collections::vec![false, false]);
        // No preserved capacity: the class is inert.
        let nominated =
            nominate_preserved(&meta, &benefit, &[8.0], nomination_config(0, 0), &params);
        assert_eq!(nominated, collections::vec![false, false]);
    }

    #[test]
    fn nomination_clamps_to_preserved_capacity_by_descending_relief() {
        let meta = collections::vec![
            CellMeta {
                bank: Bank::Gp,
                units: 1,
                is_ref: false,
            };
            3
        ];
        // Two regions with survivable calls; slot1 benefits in both (double
        // relief), slot0 and slot2 in one each.
        let benefit = collections::vec![
            collections::vec![10.0, 10.0, 0.0],
            collections::vec![0.0, 10.0, 10.0],
        ];
        let params = Algorithm4Params::default();
        let nominated = nominate_preserved(
            &meta,
            &benefit,
            &[8.0, 8.0],
            nomination_config(2, 3),
            &params,
        );
        // slot1 (relief 8) wins first; the remaining lane goes to slot0 by the
        // slot-index tiebreak against slot2 (both relief 4).
        assert_eq!(nominated, collections::vec![true, true, false]);
    }

    #[test]
    fn nomination_never_selects_ref_locals() {
        let meta = collections::vec![CellMeta {
            bank: Bank::Gp,
            units: 1,
            is_ref: true,
        }];
        let benefit = collections::vec![collections::vec![100.0]];
        let params = Algorithm4Params::default();
        let nominated =
            nominate_preserved(&meta, &benefit, &[64.0], nomination_config(6, 0), &params);
        assert_eq!(nominated, collections::vec![false]);
    }

    #[test]
    fn too_many_loops_for_the_tables_become_one_region() {
        use crate::vm::{jit::middle::cfg::build_semantic_cfg, jit::wasm::semantic_ir::SemanticOp};

        let regions = |loops: usize, locals: u16| {
            let empty_loop = [
                SemanticOpKind::Loop {
                    params: 0,
                    results: 0,
                },
                SemanticOpKind::End,
            ];
            let semantic = SemanticProgram {
                local_count: locals,
                local_types: collections::vec![ValueType::I32; locals.into()],
                ops: core::iter::repeat_n(empty_loop, loops)
                    .flatten()
                    .chain([SemanticOpKind::ReturnVoid])
                    .map(|kind| SemanticOp { kind })
                    .collect(),
                ..SemanticProgram::default()
            };
            let cfg = build_semantic_cfg(&semantic);
            build_region_tree(&semantic, &cfg, &Algorithm4Params::default())
                .nodes
                .len()
        };
        assert_eq!(regions(256, 4096), 257);
        assert_eq!(regions(257, 4096), 1);
    }

    #[test]
    fn try_table_scope_does_not_end_the_loop_around_it() {
        use crate::vm::{
            jit::middle::cfg::build_semantic_cfg,
            jit::wasm::{common::SemanticTarget, semantic_ir::SemanticOp},
        };

        let semantic = SemanticProgram {
            local_count: 1,
            local_types: collections::vec![ValueType::I32],
            ops: [
                SemanticOpKind::Loop {
                    params: 0,
                    results: 0,
                },
                SemanticOpKind::TryTable {
                    params: 0,
                    results: 0,
                    catches: collections::Vec::new(),
                },
                SemanticOpKind::End,
                SemanticOpKind::LocalGet { idx: 0 },
                SemanticOpKind::BrIf {
                    stack_drop: 0,
                    arity: 0,
                    target: SemanticTarget::new(3),
                },
                SemanticOpKind::End,
                SemanticOpKind::ReturnVoid,
            ]
            .into_iter()
            .map(|kind| SemanticOp { kind })
            .collect(),
            ..SemanticProgram::default()
        };
        let cfg = build_semantic_cfg(&semantic);
        let regions = build_region_tree(&semantic, &cfg, &Algorithm4Params::default());
        let owner =
            |op| regions.owner_by_block[cfg.block_for_semantic_index(op).unwrap().as_usize()];

        assert_eq!(owner(3), 1, "after the try_table, still in the loop");
        assert_eq!(owner(6), 0, "after the loop");
    }

    /// Survivable and barrier calls counted in one block holding `ops`, where
    /// function 0 is local and function 1 is imported.
    fn block_calls(ops: &[SemanticOpKind]) -> (u32, u32) {
        use crate::vm::jit::{middle::cfg::CfgBlockId, wasm::semantic_ir::SemanticOp};

        let semantic = SemanticProgram {
            ops: ops
                .iter()
                .cloned()
                .map(|kind| SemanticOp { kind })
                .collect(),
            ..SemanticProgram::default()
        };
        let cfg = SemanticCfg {
            entry: CfgBlockId(0),
            blocks: collections::vec![CfgBlock {
                id: CfgBlockId(0),
                range: 0..ops.len(),
            }],
        };
        let counts = compute_block_call_counts(&semantic, &cfg, &[true, false]);
        (counts.survivable[0], counts.barrier[0])
    }

    const fn call(callee: u32) -> SemanticOpKind {
        SemanticOpKind::CallDirect {
            callee,
            params: 1,
            results: 1,
        }
    }

    const READ: SemanticOpKind = SemanticOpKind::LocalGet { idx: 0 };
    const TAIL_CALL: SemanticOpKind = SemanticOpKind::ReturnCallDirect {
        callee: 0,
        params: 1,
        results: 1,
    };

    #[test]
    fn calls_on_statically_trapping_paths_do_not_tax_cache_residency() {
        use crate::vm::jit::wasm::primitive_op::PrimitiveOpKind;

        assert_eq!(
            block_calls(&[call(0), PrimitiveOpKind::Unreachable.into()]),
            (0, 0)
        );
    }

    #[test]
    fn calls_after_the_last_local_read_of_a_returning_block_are_free() {
        for exit in [
            SemanticOpKind::ReturnVoid,
            SemanticOpKind::ReturnOne,
            SemanticOpKind::Return { arity: 2 },
            TAIL_CALL,
        ] {
            assert_eq!(block_calls(&[READ, call(0), exit.clone()]), (0, 0));
            assert_eq!(block_calls(&[READ, call(1), exit.clone()]), (0, 0));
            assert_eq!(block_calls(&[call(0), call(1), exit.clone()]), (0, 0));
            // A local read after the call still needs its resident.
            assert_eq!(block_calls(&[call(0), READ, exit.clone()]), (1, 0));
            // Only the calls after the last read are free.
            assert_eq!(
                block_calls(&[READ, call(0), call(1), READ, call(0), exit]),
                (1, 1)
            );
        }
    }

    #[test]
    fn calls_in_blocks_that_continue_are_counted() {
        let branch = SemanticOpKind::Br {
            stack_drop: 0,
            arity: 0,
            target: crate::vm::jit::wasm::common::SemanticTarget::new(0),
        };
        assert_eq!(block_calls(&[READ, call(0), branch]), (1, 0));
        assert_eq!(block_calls(&[READ, call(0), call(1)]), (1, 1));
    }
}
