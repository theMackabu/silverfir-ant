//! MachineIR peephole optimization passes.
//!
//! `optimize_block` runs the block-local passes on one block:
//!
//! - `deduplicate_constants`: replaces duplicate constant materializations
//!   with register copies from the first.
//! - `forward_stored_values`: replaces a load after a matching store with a
//!   register move.
//! - `reuse_loaded_values`: replaces a second identical load with a register
//!   copy from the first.
//! - `fuse_indexed_memory`: fuses address computation and access into
//!   `IndexedLoad`/`IndexedStore`.
//! - `copy_propagate`: rewrites uses of `move rTmp <- rSrc` to read `rSrc`.
//! - `fuse_isel`: fuses instruction pairs into bitfield extracts, shifted
//!   operands, bit tests and single constant adds.
//! - `eliminate_overwritten_frame_stores`: removes a frame store overwritten
//!   before anything can observe it.
//! - `simplify_demanded_bits`: removes constant bits and masks no reader
//!   demands.
//! - `fuse_smull_sign_ext`: replaces a pair multiply of two sign-extended i32
//!   values with `Int64MulFromSignExt32`. Only on 32-bit GP backends, where the
//!   pair form exists; a follow-up does the same across CFG edges.
//!
//! `optimize` runs those on every block, then the whole-program passes:
//!
//! - `hoist_loop_address_bases`: computes a loop's invariant address base once
//!   at its entry.
//! - `reuse_loop_frame_values`: carries an unchanged frame value through a loop
//!   to the exits that reload it.
//! - `reuse_loop_context_loads`: keeps a runtime-context field in its register
//!   across a self loop.
//! - `promote_self_loop_globals`: keeps an updated global in a register across
//!   a self loop.
//! - `eliminate_dead_params`: removes block parameters nothing consumes.
//! - `cache_loop_frame_words`: keeps a repeatedly read frame word in a GP lane
//!   the loop leaves free.
//! - `fuse_compare_branch`: fuses `IntCompare + Branch` into
//!   `Branch { IntCompare { ... } }`.
//! - `fold_induction_offsets`: folds constant index adds of bounded induction
//!   variables into the access displacement.
//! - `hoist_loop_fp_constants`: keeps a loop's FP constants in lanes it leaves
//!   free.
//! - `recognize_memmove`: turns overlap-safe byte-copy loops into bulk memory
//!   operations.
//! - `forward_edge_stored_values`: forwards stores across the edge from a
//!   block's only predecessor.
//! - `relax_index_extends`: drops the `ZeroExtend32` obligation of an index
//!   whose definition already zero-extends, on backends where 32-bit
//!   instructions do (`gp32_defs_zero_extend`), and can narrow a frame reload
//!   to make it so (`narrow_i32_index_reloads`).
//! - `rotate_loops`: lets a latch take its header's branch directly.
//! - `bound_jump_table_index`: drops a jump table's clamp when the guarding
//!   branch already bounds the index.

mod bound_jump_table_index;
mod cache_loop_frame_words;
mod copy_propagate;
mod deduplicate_constants;
mod eliminate_dead_params;
mod eliminate_overwritten_frame_stores;
mod fold_induction_offsets;
mod forward_edge_stored_values;
mod forward_stored_values;
mod fuse_compare_branch;
mod fuse_indexed_memory;
mod fuse_isel;
mod fuse_smull_sign_ext;
pub(crate) mod helpers;
mod hoist_loop_address_bases;
mod hoist_loop_fp_constants;
mod loop_graph;
mod promote_self_loop_globals;
mod recognize_memmove;
mod relax_index_extends;
mod reuse_loaded_values;
mod reuse_loop_context_loads;
mod reuse_loop_frame_values;
mod rotate_loops;
mod simplify_demanded_bits;
mod unroll_memory_recurrences;

use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::machine::machine_ir::{
    MachineAddr, MachineBlock, MachineInstKind, MachineIntBinaryOp, MachineLoadExtension,
    MachineMemWidth, MachineParamLoc, MachineProgram, MachineReg, MachineStorageType, MachineValue,
};

#[derive(Clone, Copy, Default)]
struct BlockFeatures {
    // Conservative precursor facts only: a pass may run unnecessarily, but
    // must never be skipped when it could rewrite the block. The debug/test
    // oracle at the end of `optimize_block` guards this contract as passes
    // gain new patterns.
    load_count: usize,
    store_count: usize,
    has_move: bool,
    has_address_add: bool,
    may_fuse_isel: bool,
    i32_const_add_count: usize,
    has_bitwise: bool,
}

impl BlockFeatures {
    fn observe(&mut self, kind: &MachineInstKind) {
        match kind {
            MachineInstKind::Load { .. } => self.load_count += 1,
            MachineInstKind::Store { .. } => self.store_count += 1,
            MachineInstKind::Move { .. } => self.has_move = true,
            MachineInstKind::IntBinary { op, .. } => {
                self.has_bitwise |= matches!(
                    op,
                    MachineIntBinaryOp::And | MachineIntBinaryOp::Or | MachineIntBinaryOp::Xor
                );
                self.has_address_add |= *op == MachineIntBinaryOp::Add;
                self.i32_const_add_count += usize::from(fuse_isel::i32_const_add(kind).is_some());
                self.may_fuse_isel |= matches!(
                    op,
                    MachineIntBinaryOp::And
                        | MachineIntBinaryOp::Shl
                        | MachineIntBinaryOp::ShrS
                        | MachineIntBinaryOp::ShrU
                        | MachineIntBinaryOp::Rotl
                        | MachineIntBinaryOp::Rotr
                );
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
struct TrackedStore {
    addr: MachineAddr,
    ty: MachineStorageType,
    src: MachineValue,
    width: MachineMemWidth,
}

#[derive(Clone, Copy)]
struct TrackedLoad {
    addr: MachineAddr,
    ty: MachineStorageType,
    width: MachineMemWidth,
    extension: MachineLoadExtension,
    reg: MachineReg,
}

/// Reusable context for running the block-local peepholes. Holds the immutable
/// config plus the copy-propagation scratch buffer, which is sized by register
/// count and amortised across blocks. Construct once per function (or once per
/// streamed block sequence) and reuse with `optimize_block`.
pub(crate) struct BlockOptCtx {
    pub config: BackendConfig,
    defer_index_extend_relaxation: bool,
    first_fp_reg: u16,
    total_reg_count: usize,
    cp_scratch: copy_propagate::CopyPropagateScratch,
    const_scratch: deduplicate_constants::ConstantScratch,
    tracked_stores: crate::collections::Vec<TrackedStore>,
    tracked_loads: crate::collections::Vec<TrackedLoad>,
    bit_scratch: crate::collections::Vec<u64>,
}

impl BlockOptCtx {
    pub(crate) fn new(config: BackendConfig) -> Self {
        let total_reg_count = config.total_reg_count() as usize;
        Self {
            config,
            defer_index_extend_relaxation: false,
            first_fp_reg: config.first_fp_reg(),
            total_reg_count,
            cp_scratch: copy_propagate::CopyPropagateScratch::new(total_reg_count),
            const_scratch: deduplicate_constants::ConstantScratch::default(),
            tracked_stores: crate::collections::Vec::new(),
            tracked_loads: crate::collections::Vec::new(),
            bit_scratch: crate::collections::Vec::new(),
        }
    }
}

/// Run all block-local peepholes on a single block.
///
/// This is the unit that the streaming-mode pipeline can invoke per block as
/// the producer streams blocks out, without materializing a full
/// `MachineProgram`. Whole-program passes (`fuse_compare_branch`, the 32-bit
/// `fuse_smull_sign_ext_across_edges`) are not run here; they live in
/// `optimize` and execute after the per-block pass loop.
pub(crate) fn optimize_block(ctx: &mut BlockOptCtx, block: &mut MachineBlock) {
    #[cfg(any(debug_assertions, test))]
    let mut unconditional_oracle = block.clone();

    let features = deduplicate_constants::deduplicate_constants(
        block,
        ctx.first_fp_reg,
        &mut ctx.const_scratch,
    );
    let may_forward_store = features.store_count != 0 && features.load_count != 0;
    let may_reuse_load = features.load_count > 1;
    let may_fuse_indexed =
        features.has_address_add && (features.store_count != 0 || features.load_count != 0);

    if may_forward_store {
        forward_stored_values::forward_stored_values(block, ctx.config, &mut ctx.tracked_stores);
    }
    if may_reuse_load {
        reuse_loaded_values::reuse_loaded_values(block, ctx.config, &mut ctx.tracked_loads);
    }
    if may_fuse_indexed {
        fuse_indexed_memory::fuse_indexed_memory(block);
    }
    if may_reuse_load {
        reuse_loaded_values::reuse_loaded_values(block, ctx.config, &mut ctx.tracked_loads);
    }
    if features.has_move || may_forward_store || may_reuse_load {
        copy_propagate::copy_propagate(block, ctx.config, &mut ctx.cp_scratch);
    }
    // Copy propagation can make previously distinct address bases or stored
    // values identical. Re-run forwarding so those newly exposed store/load
    // pairs do not survive into code emission.
    if may_forward_store {
        forward_stored_values::forward_stored_values(block, ctx.config, &mut ctx.tracked_stores);
    }
    if features.may_fuse_isel || features.i32_const_add_count > 1 {
        fuse_isel::fuse_isel(block, ctx.config);
    }
    // Earlier local passes can remove stores or rewrite their addresses,
    // but cannot introduce a store. One store can only die at a register return.
    if features.store_count > 1
        || (features.store_count != 0
            && eliminate_overwritten_frame_stores::has_gp_register_return(block))
    {
        eliminate_overwritten_frame_stores::eliminate_overwritten_frame_stores(
            block,
            ctx.config.gp_unit_bytes,
        );
    }
    if features.has_bitwise {
        simplify_demanded_bits::simplify_demanded_bits(block, ctx.config, &mut ctx.bit_scratch);
    }
    if ctx.config.is_32bit_gp_target() {
        fuse_smull_sign_ext::fuse_smull_sign_ext(block, ctx.total_reg_count);
    }
    if ctx.config.gp32_defs_zero_extend && !ctx.defer_index_extend_relaxation {
        relax_index_extends::relax_index_extends_in_block(block, ctx.config);
    }

    // Keep pass scheduling honest as transformation patterns evolve. Release
    // builds pay nothing; debug builds and tests compare against the original
    // unconditional sequence after every block.
    #[cfg(any(debug_assertions, test))]
    {
        let _ = deduplicate_constants::deduplicate_constants(
            &mut unconditional_oracle,
            ctx.first_fp_reg,
            &mut ctx.const_scratch,
        );
        forward_stored_values::forward_stored_values(
            &mut unconditional_oracle,
            ctx.config,
            &mut ctx.tracked_stores,
        );
        reuse_loaded_values::reuse_loaded_values(
            &mut unconditional_oracle,
            ctx.config,
            &mut ctx.tracked_loads,
        );
        fuse_indexed_memory::fuse_indexed_memory(&mut unconditional_oracle);
        reuse_loaded_values::reuse_loaded_values(
            &mut unconditional_oracle,
            ctx.config,
            &mut ctx.tracked_loads,
        );
        copy_propagate::copy_propagate(&mut unconditional_oracle, ctx.config, &mut ctx.cp_scratch);
        forward_stored_values::forward_stored_values(
            &mut unconditional_oracle,
            ctx.config,
            &mut ctx.tracked_stores,
        );
        fuse_isel::fuse_isel(&mut unconditional_oracle, ctx.config);
        eliminate_overwritten_frame_stores::eliminate_overwritten_frame_stores(
            &mut unconditional_oracle,
            ctx.config.gp_unit_bytes,
        );
        simplify_demanded_bits::simplify_demanded_bits(
            &mut unconditional_oracle,
            ctx.config,
            &mut ctx.bit_scratch,
        );
        if ctx.config.is_32bit_gp_target() {
            fuse_smull_sign_ext::fuse_smull_sign_ext(
                &mut unconditional_oracle,
                ctx.total_reg_count,
            );
        }
        if ctx.config.gp32_defs_zero_extend && !ctx.defer_index_extend_relaxation {
            relax_index_extends::relax_index_extends_in_block(
                &mut unconditional_oracle,
                ctx.config,
            );
        }
        assert_eq!(
            block, &unconditional_oracle,
            "feature-gated peephole schedule diverged from unconditional passes"
        );
    }
}

/// Run peephole optimizations on all blocks in a program.
///
/// `config` still defines physical register banks and bank compatibility, but
/// semantic linear-value versus cached-local ownership now comes from explicit
/// MachineIR metadata, not from register-number layout.
pub(crate) fn optimize(
    program: &mut MachineProgram,
    args: &[MachineParamLoc],
    config: BackendConfig,
) {
    let mut ctx = BlockOptCtx::new(config);
    // The materialized pipeline performs whole-program rewrites after its
    // block-local phase. Defer this irreversible relaxation until those
    // rewrites have finished: a later pass can replace a proven-clean index
    // definition or edge argument, and `None` carries no obligation that the
    // final analysis could restore. Standalone streaming block optimization
    // has no later MachineIR rewrites and retains its local relaxation.
    ctx.defer_index_extend_relaxation = true;
    for block in &mut program.blocks {
        optimize_block(&mut ctx, block);
    }
    if config.is_32bit_gp_target() {
        fuse_smull_sign_ext::fuse_smull_sign_ext_across_edges(program, ctx.total_reg_count);
    }
    // Address hoisting changes instructions, block parameters, and edge
    // arguments, but not CFG targets, so frame-value reuse can consume the
    // same predecessor/dominance analysis.
    let entry = program.entry;
    let loop_graph = loop_graph::analyze_loop_graph(&program.blocks, entry);
    hoist_loop_address_bases::hoist_loop_address_bases(program, config, &loop_graph);
    reuse_loop_frame_values::reuse_loop_frame_values(&mut program.blocks, &loop_graph, entry);
    reuse_loop_context_loads::reuse_loop_context_loads(&mut program.blocks, entry);
    promote_self_loop_globals::promote_self_loop_globals(
        &mut program.blocks,
        &loop_graph,
        entry,
        config,
    );
    eliminate_dead_params::eliminate_dead_params(&mut program.blocks);
    // Dead cached-local parameters can hide otherwise unused physical lanes.
    // Reuse frame words only after those parameters and edge arguments vanish.
    cache_loop_frame_words::cache_loop_frame_words(&mut program.blocks, &loop_graph, &mut ctx);
    fuse_compare_branch::fuse_compare_branch(&mut program.blocks, config.gp_unit_bytes, config);
    // After compare-branch fusion: the fold reads loop bounds from
    // `Branch { IntCompare }` latch terminators. The passes since
    // `analyze_loop_graph` rewrite instructions and conditions but never
    // CFG targets, so the loop graph is still valid.
    fold_induction_offsets::fold_induction_offsets(program, &loop_graph);
    // After the passes that match loop shapes by their parameters, and while
    // the loop graph still describes the program: memmove recognition below
    // can add blocks.
    hoist_loop_fp_constants::hoist_loop_fp_constants(&mut program.blocks, &loop_graph, config);
    // Memmove recognition deliberately matches the still-explicit
    // ZeroExtend32 memory sequence, so it must precede the irreversible
    // relaxation below.
    recognize_memmove::recognize_memmove(program, config);
    // After compare-branch fusion, so a compare folded into the terminator no
    // longer redefines the stored register at the end of the predecessor; and
    // after the passes that match block-parameter shapes (loop caching,
    // induction folding, memmove recognition), which an extra carried
    // parameter would otherwise disturb. Memmove recognition can add blocks,
    // so this pass derives predecessors from the current terminators.
    forward_edge_stored_values::forward_stored_values_across_edges(&mut program.blocks, entry);
    // Run this exactly once after every materialized MachineIR rewrite. The
    // fold may have emitted new ZeroExtend32 forms, and clean block parameters
    // (including loop-carried values) can now use the direct indexed form.
    // The passes below may copy code, but must not change what an index register
    // holds: see the soundness section of `relax_index_extends`.
    if config.gp32_defs_zero_extend {
        relax_index_extends::relax_index_extends_in_program(program, args, config);
    }
    // After every pass that reads loop shape: a rotated latch no longer jumps
    // to its header. 32-bit targets keep the jump, since their 64-bit values
    // occupy register pairs that the move-only parameter binding would split.
    if !config.is_32bit_gp_target() {
        rotate_loops::rotate_loops(&mut program.blocks, entry);
        // After every pass that improves a loop body, so the copies need none.
        // Store forwarding of this kind is a large-core effect; small 32-bit
        // targets keep the smaller code.
        unroll_memory_recurrences::unroll_memory_recurrences(&mut program.blocks, entry);
    }
    // Last, so no later rewrite can change the guarding branch or the
    // edge that carries the bounded index.
    bound_jump_table_index::bound_jump_table_indexes(&mut program.blocks);
    debug_assert!(
        relax_index_extends::proven_indexes_are_clean(program, args, config),
        "a pass after relax_index_extends changed what an index register holds"
    );
}
