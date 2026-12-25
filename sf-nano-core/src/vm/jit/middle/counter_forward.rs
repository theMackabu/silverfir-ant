//! Bounded-counter store-to-load forwarding over the final SSA.
//!
//! Compilers commonly keep a loop counter in linear memory (clang's
//! `ctx->len` idiom): every iteration stores `counter+1`, writes one byte at
//! `buffer[counter]`, then reloads the counter from memory to compare against
//! a bound `B`. The reload is redundant — the store dominates it in the same
//! block — but eliminating it requires proving the intervening byte store
//! cannot alias the counter memloc, which needs the loop-invariant bound
//! `counter < B`. On Apple M4 the redundant same-address store→load chain is
//! also a measured pipeline hazard: the eagerly-issued reload waits on store
//! data every iteration and the exit branch resolves from it (sha256: −16%
//! throughput, recovered in full by forwarding the stored value).
//!
//! This pass proves the bound with a closed induction and forwards the stored
//! value to the reload:
//!
//! - A *memloc* is `(root local R, constant offset, 4 bytes)`, addressed as
//!   `i32.load/store {offset} (local.get R)`. `R` must not be reassigned
//!   inside the window; the counter protocol allows it a single assignment, in
//!   the entry block.
//! - The candidate window is `store memloc, v` … `load memloc` within one block
//!   with no call and no unclassifiable memory write in between.
//! - An intervening store is admissible when its address resolves to a
//!   constant offset from `R` whose byte range is disjoint from the memloc, or
//!   when it is the counter byte-store `i32.store8 (base + local.get C)`
//!   where `base` resolves to `R + delta` and the *counter protocol* proves
//!   `C < B` with `delta + B <= memloc offset`.
//! - Counter protocol (all checked structurally, bail on any mismatch): the
//!   window stores exactly `C + 1`, and every assignment to `C` the byte store
//!   can observe is either a constant `< B` (or the zero a declared local
//!   starts with; an argument can be anything), or the window's own reload,
//!   which is immediately followed by `set C` and a block terminator branching
//!   on `C != B`, whose `== B` successor reassigns `C` to a constant `< B`
//!   before any read of it. Induction: `C` starts `< B`, each iteration stores
//!   `C+1 <= B` to the memloc, the in-window byte store stays below the memloc,
//!   the reload therefore returns the stored value, and the `!= B` guard
//!   filters `B` before the value can reach the next byte store.
//!   Values of `C` are locals, so calls cannot alter them; the `== B` path
//!   resets `C` regardless of what a callee writes to memory.
//!
//! The rewrite deletes the load and repoints its uses (including terminator
//! edge bindings) at the stored value, which dominates them from the same
//! block.

use crate::collections;
use tracked_alloc::collections::BTreeMap;

use crate::vm::jit::middle::{
    cell::CellId,
    ssa_ir::ir::{DecodedOperand, SsaInst, SsaOp, SsaOperand, SsaProgram, SsaTerminator, SsaValue},
};
use crate::vm::jit::wasm::primitive_op::{stack_effect, PrimitiveOpKind};

pub(crate) fn forward_bounded_counters(program: &mut SsaProgram) {
    let mut rewrites: collections::Vec<Rewrite> = collections::Vec::new();
    for block_index in 0..program.blocks.len() {
        collect_block_rewrites(program, block_index, &mut rewrites);
    }
    if rewrites.is_empty() {
        return;
    }

    // Protocol-free rewrites pass unconditionally.
    rewrites.retain(|rewrite| {
        rewrite
            .protocol
            .is_none_or(|protocol| counter_protocol_holds(program, rewrite, protocol))
    });

    // Apply bottom-up so removing an op never shifts a pending index.
    let mut rewrites = rewrites;
    rewrites.sort_by(|a, b| (b.block, b.load_index).cmp(&(a.block, a.load_index)));
    for rewrite in rewrites {
        apply_rewrite(program, &rewrite);
    }
}

struct Rewrite {
    block: usize,
    /// Op index of the redundant load within the block.
    load_index: usize,
    /// The load's result value; its single consumer (a `local.set`) is
    /// located at apply time because earlier rewrites in the same block can
    /// shift op indices.
    loaded: SsaValue,
    /// The stored value's recipe: `local.get inc_slot` (via `inc_get_op`,
    /// preserving the cache/slot access kind) + `inc_const`. The rewrite
    /// recomputes it instead of forwarding, keeping every value single-use.
    inc_slot: CellId,
    inc_get_op: SsaOp,
    inc_add_op: SsaOp,
    inc_const: SsaOperand,
    /// `None`: every intervening store was provably disjoint — forwarding is
    /// unconditional. `Some`: a counter byte-store was admitted under the
    /// bound; the counter protocol must verify.
    protocol: Option<CounterProtocol>,
}

#[derive(Clone, Copy)]
struct CounterProtocol {
    counter: CellId,
    bound: u64,
    /// Op index of the counter byte-store in the window.
    store8_index: usize,
}

/// Full-width memory-memloc store kinds eligible as window openers:
/// (class, offset, width). Class pairs a store with its same-kind load.
fn memloc_store(kind: &PrimitiveOpKind) -> Option<(u8, u32, u64)> {
    match kind {
        PrimitiveOpKind::I32Store { offset, memidx: 0 } => Some((0, *offset, 4)),
        PrimitiveOpKind::I64Store { offset, memidx: 0 } => Some((1, *offset, 8)),
        PrimitiveOpKind::F32Store { offset, memidx: 0 } => Some((2, *offset, 4)),
        PrimitiveOpKind::F64Store { offset, memidx: 0 } => Some((3, *offset, 8)),
        _ => None,
    }
}

fn memloc_load(kind: &PrimitiveOpKind) -> Option<(u8, u32, u64)> {
    match kind {
        PrimitiveOpKind::I32Load { offset, memidx: 0 } => Some((0, *offset, 4)),
        PrimitiveOpKind::I64Load { offset, memidx: 0 } => Some((1, *offset, 8)),
        PrimitiveOpKind::F32Load { offset, memidx: 0 } => Some((2, *offset, 4)),
        PrimitiveOpKind::F64Load { offset, memidx: 0 } => Some((3, *offset, 8)),
        _ => None,
    }
}

/// Byte range of any store whose address resolves to `root + const`:
/// (start, width). Sub-width stores count too — they close windows they
/// overlap but can be admitted as disjoint.
fn const_store_range(kind: &PrimitiveOpKind) -> Option<(u32, u64)> {
    match kind {
        PrimitiveOpKind::I32Store { offset, memidx: 0 } => Some((*offset, 4)),
        PrimitiveOpKind::I64Store { offset, memidx: 0 } => Some((*offset, 8)),
        PrimitiveOpKind::F32Store { offset, memidx: 0 } => Some((*offset, 4)),
        PrimitiveOpKind::F64Store { offset, memidx: 0 } => Some((*offset, 8)),
        PrimitiveOpKind::I32Store8 { offset, memidx: 0 } => Some((*offset, 1)),
        PrimitiveOpKind::I32Store16 { offset, memidx: 0 } => Some((*offset, 2)),
        PrimitiveOpKind::I64Store8 { offset, memidx: 0 } => Some((*offset, 1)),
        PrimitiveOpKind::I64Store16 { offset, memidx: 0 } => Some((*offset, 2)),
        PrimitiveOpKind::I64Store32 { offset, memidx: 0 } => Some((*offset, 4)),
        _ => None,
    }
}

fn ranges_disjoint(a_start: u64, a_width: u64, b_start: u64, b_width: u64) -> bool {
    a_start + a_width <= b_start || b_start + b_width <= a_start
}

/// Per-block value facts the matcher needs: which local a value was read
/// from, and constant folds of `local.get +` chains.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueFact {
    /// `local.get slot`, still valid (no later `local.set slot` seen).
    GetLocal(CellId),
    /// `local.get slot` + constant.
    LocalPlusConst(CellId, u64),
    /// `local.get a` + `local.get b` (either order).
    LocalPlusLocal(CellId, CellId),
    /// Constant.
    Const(u64),
    Opaque,
}

/// Sorted flat value-fact table for one SSA block.
///
/// A block only tracks the handful of address-relevant values it has seen.
/// Keeping them inline avoids allocating a B-tree node per fact and lets local
/// reassignment invalidate dependent facts in place.
#[derive(Default)]
struct ValueFacts {
    entries: collections::Vec<(SsaValue, ValueFact)>,
}

impl ValueFacts {
    fn insert(&mut self, value: SsaValue, fact: ValueFact) {
        match self
            .entries
            .binary_search_by_key(&value, |(candidate, _)| *candidate)
        {
            Ok(index) => self.entries[index].1 = fact,
            Err(index) => self.entries.insert(index, (value, fact)),
        }
    }

    fn get(&self, value: &SsaValue) -> Option<&ValueFact> {
        self.entries
            .binary_search_by_key(value, |(candidate, _)| *candidate)
            .ok()
            .map(|index| &self.entries[index].1)
    }

    fn remove_facts_mentioning(&mut self, slot: CellId) {
        self.entries.retain(|(_, fact)| !fact_mentions(fact, slot));
    }
}

fn collect_block_rewrites(
    program: &SsaProgram,
    block_index: usize,
    rewrites: &mut collections::Vec<Rewrite>,
) {
    let block = &program.blocks[block_index];
    let mut facts = ValueFacts::default();

    // Open store windows: (root, offset, kind class) -> (op index, stored
    // operand, width).
    let mut open_stores: BTreeMap<(u16, u32, u8), (usize, SsaOperand, u64)> = BTreeMap::new();

    for (op_index, inst) in block.ops.iter().enumerate() {
        match inst.op {
            SsaOp::CELL_GET_SLOT | SsaOp::CELL_GET_CACHE => {
                facts.insert(inst.result, ValueFact::GetLocal(CellId(inst.meta)));
            }
            SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE => {
                let slot = CellId(inst.meta);
                // A reassigned root/base invalidates address facts derived
                // from it and any open window rooted at it.
                facts.remove_facts_mentioning(slot);
                open_stores = open_stores
                    .into_iter()
                    .filter(|&((root, _, _), _)| root != slot.0)
                    .collect();
            }
            SsaOp::CALL => {
                open_stores.clear();
            }
            _ => {
                let Some(pool_idx) = inst.op.as_primitive_idx() else {
                    // Fill/Spill/other structural ops: fills read the frame,
                    // spills write frame slots (not linear memory); neither
                    // touches wasm memory. Keep windows open.
                    continue;
                };
                let kind = program.primitive_pool[pool_idx as usize].clone();
                match kind {
                    PrimitiveOpKind::I32Add => {
                        facts.insert(inst.result, add_fact(&program.const_pool, &facts, inst));
                    }
                    PrimitiveOpKind::I32Const { value } => {
                        facts.insert(inst.result, ValueFact::Const(value as u32 as u64));
                    }
                    ref kind if memloc_store(kind).is_some() => {
                        let (class, offset, width) = memloc_store(kind).expect("checked by guard");
                        if let Some(root) = operand_root(&program.const_pool, &facts, inst.args[0])
                        {
                            // Close every window this store may alias: keep
                            // only same-root windows with provably disjoint
                            // byte ranges (the store's own memloc re-opens).
                            let store_root = root.0;
                            open_stores = open_stores
                                .into_iter()
                                .filter(|&((win_root, win_off, _), (_, _, win_width))| {
                                    win_root == store_root
                                        && ranges_disjoint(
                                            u64::from(offset),
                                            width,
                                            u64::from(win_off),
                                            win_width,
                                        )
                                })
                                .collect();
                            open_stores
                                .insert((root.0, offset, class), (op_index, inst.args[1], width));
                        } else {
                            open_stores.clear();
                        }
                    }
                    ref kind if memloc_load(kind).is_some() => {
                        let (class, offset, width) = memloc_load(kind).expect("checked by guard");
                        if let Some(root) = operand_root(&program.const_pool, &facts, inst.args[0])
                        {
                            if let Some(&(store_index, stored, _)) =
                                open_stores.get(&(root.0, offset, class))
                            {
                                let recipe = increment_recipe(
                                    program,
                                    block,
                                    &facts,
                                    store_index,
                                    op_index,
                                    stored,
                                );
                                let set_index =
                                    single_local_set_use(program, block, op_index, inst.result);
                                if let (
                                    Some((inc_slot, inc_get_op, inc_add_op, inc_const)),
                                    Some(set_index),
                                ) = (recipe, set_index)
                                {
                                    if let Some(protocol) = window_admissible(
                                        program,
                                        block,
                                        block_index,
                                        &facts,
                                        store_index,
                                        op_index,
                                        root,
                                        offset,
                                        width,
                                    ) {
                                        let _ = set_index;
                                        rewrites.push(Rewrite {
                                            block: block_index,
                                            load_index: op_index,
                                            loaded: inst.result,
                                            inc_slot,
                                            inc_get_op,
                                            inc_add_op,
                                            inc_const,
                                            protocol,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        if primitive_may_write_memory(&kind) {
                            // Classification happens lazily in
                            // `window_admissible`; here we only have to keep
                            // the conservative default for kinds the window
                            // check cannot admit. Windows stay open — the
                            // admissibility walk re-examines every op in the
                            // window and bails on anything unclassified.
                        }
                    }
                }
            }
        }
    }
}

fn fact_mentions(fact: &ValueFact, slot: CellId) -> bool {
    match *fact {
        ValueFact::GetLocal(s) => s == slot,
        ValueFact::LocalPlusConst(s, _) => s == slot,
        ValueFact::LocalPlusLocal(a, b) => a == slot || b == slot,
        _ => false,
    }
}

fn add_fact(const_pool: &[u64], facts: &ValueFacts, inst: &SsaInst) -> ValueFact {
    let a = operand_fact(const_pool, facts, inst.args[0]);
    let b = operand_fact(const_pool, facts, inst.args[1]);
    match (a, b) {
        (ValueFact::GetLocal(s), ValueFact::Const(c))
        | (ValueFact::Const(c), ValueFact::GetLocal(s)) => ValueFact::LocalPlusConst(s, c),
        (ValueFact::GetLocal(a), ValueFact::GetLocal(b)) => ValueFact::LocalPlusLocal(a, b),
        (ValueFact::LocalPlusConst(s, c), ValueFact::Const(c2))
        | (ValueFact::Const(c2), ValueFact::LocalPlusConst(s, c)) => {
            ValueFact::LocalPlusConst(s, c.wrapping_add(c2))
        }
        (ValueFact::Const(a), ValueFact::Const(b)) => ValueFact::Const(a.wrapping_add(b)),
        _ => ValueFact::Opaque,
    }
}

fn operand_fact(const_pool: &[u64], facts: &ValueFacts, operand: SsaOperand) -> ValueFact {
    match operand.decode() {
        DecodedOperand::Value(value) => facts.get(&value).copied().unwrap_or(ValueFact::Opaque),
        DecodedOperand::Const(index) => const_pool
            .get(index as usize)
            .copied()
            .map(ValueFact::Const)
            .unwrap_or(ValueFact::Opaque),
        DecodedOperand::None => ValueFact::Opaque,
    }
}

fn operand_root(const_pool: &[u64], facts: &ValueFacts, operand: SsaOperand) -> Option<CellId> {
    match operand_fact(const_pool, facts, operand) {
        ValueFact::GetLocal(slot) => Some(slot),
        _ => None,
    }
}

/// Whether `kind` may write linear memory.
///
/// An op that only computes or reads leaves a result, so one that leaves none
/// counts as a write unless it is known to write somewhere else.
fn primitive_may_write_memory(kind: &PrimitiveOpKind) -> bool {
    match kind {
        PrimitiveOpKind::GlobalSet { .. } | PrimitiveOpKind::Drop | PrimitiveOpKind::Nop => false,
        PrimitiveOpKind::MemoryGrow { .. } => true,
        _ => stack_effect(kind).1 == 0,
    }
}

/// Check every op strictly between the store and the load.
///
/// Returns `Some(None)` when every intervening store is provably disjoint
/// (unconditional forwarding), `Some(Some(protocol))` when exactly one
/// counter byte-store was admitted under the bounded-counter argument, and
/// `None` when the window is inadmissible.
#[allow(clippy::too_many_arguments)]
fn window_admissible(
    program: &SsaProgram,
    block: &crate::vm::jit::middle::ssa_ir::ir::SsaBlock,
    block_index: usize,
    facts: &ValueFacts,
    store_index: usize,
    load_index: usize,
    root: CellId,
    memloc_offset: u32,
    memloc_width: u64,
) -> Option<Option<CounterProtocol>> {
    let mut protocol: Option<CounterProtocol> = None;

    for (window_offset, inst) in block.ops[store_index + 1..load_index].iter().enumerate() {
        let abs_index = store_index + 1 + window_offset;
        if inst.op == SsaOp::CALL {
            return None;
        }
        let Some(pool_idx) = inst.op.as_primitive_idx() else {
            continue;
        };
        let kind = &program.primitive_pool[pool_idx as usize];
        if !primitive_may_write_memory(kind) {
            continue;
        }
        // Constant-addressed store from the same root: admissible iff the
        // byte ranges are disjoint.
        if let Some((offset, width)) = const_store_range(kind) {
            match operand_fact(&program.const_pool, facts, inst.args[0]) {
                ValueFact::GetLocal(slot) if slot == root => {
                    if !ranges_disjoint(
                        u64::from(offset),
                        width,
                        u64::from(memloc_offset),
                        memloc_width,
                    ) {
                        return None;
                    }
                    continue;
                }
                ValueFact::LocalPlusLocal(a, b)
                    if matches!(kind, PrimitiveOpKind::I32Store8 { .. }) =>
                {
                    // The counter byte-store: address = base + counter where
                    // base is a stable alias of root + delta. At most one per
                    // window, i32 memlocs only.
                    if protocol.is_some() || memloc_width != 4 {
                        return None;
                    }
                    let guard = load_guard(program, block, load_index)?;
                    let mut admitted = false;
                    for (base, counter) in [(a, b), (b, a)] {
                        if counter != guard.counter {
                            continue;
                        }
                        let Some(delta) =
                            local_root_delta(program, base, root, block_index, abs_index)
                        else {
                            continue;
                        };
                        if delta + guard.bound + u64::from(offset) <= u64::from(memloc_offset) {
                            protocol = Some(CounterProtocol {
                                counter,
                                bound: guard.bound,
                                store8_index: abs_index,
                            });
                            admitted = true;
                            break;
                        }
                    }
                    if !admitted {
                        return None;
                    }
                    continue;
                }
                _ => return None,
            }
        }
        // Memory fill/copy/grow or unclassifiable store forms.
        return None;
    }
    Some(protocol)
}

#[derive(Clone, Copy)]
struct LoadGuard {
    counter: CellId,
    bound: u64,
}

/// The structure immediately after the load that yields the bound:
/// `set C <- loaded; get C -> v; I32Ne(v, #B) -> cond; branch cond`.
/// (Constant folding has already inlined `#B` into the Ne operand.)
fn load_guard(
    program: &SsaProgram,
    block: &crate::vm::jit::middle::ssa_ir::ir::SsaBlock,
    load_index: usize,
) -> Option<LoadGuard> {
    let loaded = block.ops[load_index].result;
    let set = block.ops.get(load_index + 1)?;
    if !matches!(set.op, SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE) {
        return None;
    }
    if set.args[0].as_value() != Some(loaded) {
        return None;
    }
    let counter = CellId(set.meta);

    // Find the Ne against a constant whose input is a fresh get of `counter`
    // (or the loaded value directly), and require the block terminator to
    // branch on its result.
    let mut ne_bound: Option<(SsaValue, u64)> = None;
    let mut counter_reads: collections::Vec<SsaValue> = collections::vec![loaded];
    for inst in &block.ops[load_index + 2..] {
        match inst.op {
            SsaOp::CELL_GET_SLOT | SsaOp::CELL_GET_CACHE => {
                if CellId(inst.meta) == counter {
                    counter_reads.push(inst.result);
                }
            }
            SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE => {
                if CellId(inst.meta) == counter {
                    return None;
                }
            }
            _ => {
                let Some(pool_idx) = inst.op.as_primitive_idx() else {
                    continue;
                };
                if let PrimitiveOpKind::I32Ne = &program.primitive_pool[pool_idx as usize] {
                    let input = inst.args[0].as_value();
                    let bound = const_operand(program, inst.args[1]);
                    if let (Some(input), Some(bound)) = (input, bound) {
                        if counter_reads.contains(&input) {
                            ne_bound = Some((inst.result, bound));
                        }
                    }
                }
            }
        }
    }
    let (cond, bound) = ne_bound?;
    if bound == 0 {
        return None;
    }
    match &block.terminator {
        SsaTerminator::Branch { cond: c, .. } if *c == cond => Some(LoadGuard { counter, bound }),
        _ => None,
    }
}

fn const_operand(program: &SsaProgram, operand: SsaOperand) -> Option<u64> {
    match operand.decode() {
        DecodedOperand::Const(index) => program.const_pool.get(index as usize).copied(),
        _ => None,
    }
}

/// `slot` is a stable alias of `root + delta` at `block_index`: the root is
/// assigned at most once (entry block only), and exactly one def of `slot`
/// reaches the block — a `root + const` def (in-block defs before
/// `before_op` take precedence over entry-reaching defs).
fn local_root_delta(
    program: &SsaProgram,
    slot: CellId,
    root: CellId,
    block_index: usize,
    before_op: usize,
) -> Option<u64> {
    // The root may be assigned at most once, and only in the entry block.
    // That block runs once, so every read past the assignment agrees; a
    // `root + const` taken before it is relative to another value.
    let entry = program.entry.as_usize();
    let mut root_set: Option<usize> = None;
    for (bi, block) in program.blocks.iter().enumerate() {
        for (op_index, inst) in block.ops.iter().enumerate() {
            if matches!(inst.op, SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE)
                && CellId(inst.meta) == root
            {
                if root_set.is_some() || bi != entry {
                    return None;
                }
                root_set = Some(op_index);
            }
        }
    }

    if root_set.is_some() && enters_again(program, entry) {
        return None;
    }
    let delta_of = |(block, op, fact): (usize, usize, DefFact)| match fact {
        DefFact::RootPlusConst(base, delta)
            if base == root && !(block == entry && root_set.is_some_and(|set| op < set)) =>
        {
            Some(delta)
        }
        _ => None,
    };

    let defs = slot_reaching_defs(program, slot)?;
    // In-block defs before the use win over entry-reaching defs.
    let in_block_def = defs
        .sites
        .iter()
        .filter(|&&(b, op, _)| b == block_index && op < before_op)
        .last();
    if let Some(&site) = in_block_def {
        return delta_of(site);
    }
    let reaching = defs.reach_in.get(block_index).copied()?;
    let mut delta: Option<u64> = None;
    for (site_index, &site) in defs.sites.iter().enumerate() {
        if reaching & (1u64 << site_index) == 0 {
            continue;
        }
        let site_delta = delta_of(site)?;
        if delta.is_some_and(|existing| existing != site_delta) {
            return None;
        }
        delta = Some(site_delta);
    }
    delta
}

/// Whether some edge leads back to the entry block.
fn enters_again(program: &SsaProgram, entry: usize) -> bool {
    program
        .blocks
        .iter()
        .any(|block| successors(&block.terminator).contains(&entry))
}

/// The counter protocol: the window stores exactly `counter + 1`, and every
/// assignment to `counter` its byte store can observe is a constant `< bound`
/// or the window's own reload. That reload returns the stored value, so at
/// most `bound`; `load_guard` found it compared `!= bound` by the terminator,
/// and the `== bound` successor has to reset the counter.
fn counter_protocol_holds(
    program: &SsaProgram,
    rewrite: &Rewrite,
    protocol: CounterProtocol,
) -> bool {
    let CounterProtocol {
        counter,
        bound,
        store8_index,
    } = protocol;
    if rewrite.inc_slot != counter || const_operand(program, rewrite.inc_const) != Some(1) {
        return false;
    }
    let Some(defs) = slot_reaching_defs(program, counter) else {
        return false;
    };
    let Some(&reaching) = defs.reach_in.get(rewrite.block) else {
        return false;
    };
    // The byte store observes everything reaching the block entry, plus
    // in-block defs before it. An in-block def shadows the entry-reaching
    // ones; conservatively require every one of them to conform.
    let conforms = defs
        .sites
        .iter()
        .enumerate()
        .all(|(site_index, &(block, op, fact))| {
            let observable = reaching & (1u64 << site_index) != 0
                || (block == rewrite.block && op < store8_index);
            !observable
                || matches!(fact, DefFact::Const(value) if value < bound)
                || (block == rewrite.block && op == rewrite.load_index + 1)
        });
    conforms && exit_resets_counter(program, rewrite.block, counter, bound)
}

/// Resolve `src` at `op_index` to a constant defined earlier in the block
/// (either an inline const operand or an `I32Const` producer).
fn same_block_const(
    program: &SsaProgram,
    block: &crate::vm::jit::middle::ssa_ir::ir::SsaBlock,
    op_index: usize,
    src: SsaOperand,
) -> Option<u64> {
    match src.decode() {
        DecodedOperand::Const(index) => program.const_pool.get(index as usize).copied(),
        DecodedOperand::Value(value) => {
            for inst in block.ops[..op_index].iter().rev() {
                if inst.result == value {
                    let pool_idx = inst.op.as_primitive_idx()?;
                    return match program.primitive_pool[pool_idx as usize] {
                        PrimitiveOpKind::I32Const { value } => Some(value as u32 as u64),
                        _ => None,
                    };
                }
            }
            None
        }
        DecodedOperand::None => None,
    }
}

/// The `== bound` successor (branch else edge: Ne false) must reassign the
/// counter to a constant `< bound` before any read of the counter.
fn exit_resets_counter(program: &SsaProgram, block: usize, counter: CellId, bound: u64) -> bool {
    let SsaTerminator::Branch { else_edge, .. } = &program.blocks[block].terminator else {
        return false;
    };
    let Some(else_block) = program.blocks.get(else_edge.target.as_usize()) else {
        return false;
    };
    for (op_index, inst) in else_block.ops.iter().enumerate() {
        match inst.op {
            SsaOp::CELL_GET_SLOT | SsaOp::CELL_GET_CACHE => {
                if CellId(inst.meta) == counter {
                    return false;
                }
            }
            SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE => {
                if CellId(inst.meta) == counter {
                    return same_block_const(program, else_block, op_index, inst.args[0])
                        .is_some_and(|value| value < bound);
                }
            }
            _ => {}
        }
    }
    false
}

/// The load result must have exactly one consumer, a `local.set` in the same
/// block, and must not escape into calls, extra args, or the terminator.
/// Returns the set's op index.
fn single_local_set_use(
    program: &SsaProgram,
    block: &crate::vm::jit::middle::ssa_ir::ir::SsaBlock,
    load_index: usize,
    loaded: SsaValue,
) -> Option<usize> {
    let mut set_index: Option<usize> = None;
    for (offset, inst) in block.ops[load_index + 1..].iter().enumerate() {
        let abs_index = load_index + 1 + offset;
        let is_local_set = matches!(inst.op, SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE);
        for arg in inst.args.iter() {
            if arg.as_value() == Some(loaded) {
                if !is_local_set || set_index.is_some() {
                    return None;
                }
                set_index = Some(abs_index);
            }
        }
        if inst.op == SsaOp::CALL {
            if let Some(call) = program.call_ops.get(inst.meta as usize) {
                if call_op_uses_value(call, loaded) {
                    return None;
                }
            }
        }
    }
    if block
        .extra_args
        .iter()
        .any(|extra| extra.as_value() == Some(loaded))
    {
        return None;
    }
    if terminator_uses_value(&block.terminator, loaded) {
        return None;
    }
    if nonbranch_terminator_uses_value(&block.terminator, loaded) {
        return None;
    }
    set_index
}

/// The stored operand's recompute recipe: the stored value must be defined in
/// this block before the store as `I32Add(local.get S, const)`, with no
/// reassignment of `S` between that get and the load (the facts map already
/// guarantees the fact was not invalidated when the store opened the window;
/// re-check the window range explicitly).
fn increment_recipe(
    program: &SsaProgram,
    block: &crate::vm::jit::middle::ssa_ir::ir::SsaBlock,
    facts: &ValueFacts,
    store_index: usize,
    load_index: usize,
    stored: SsaOperand,
) -> Option<(CellId, SsaOp, SsaOp, SsaOperand)> {
    let stored_value = stored.as_value()?;
    // Find the defining Add before the store.
    let (add_index, add_inst) = block.ops[..store_index]
        .iter()
        .enumerate()
        .rev()
        .find(|(_, inst)| inst.result == stored_value)?;
    let pool_idx = add_inst.op.as_primitive_idx()?;
    if !matches!(
        program.primitive_pool[pool_idx as usize],
        PrimitiveOpKind::I32Add
    ) {
        return None;
    }
    // One operand is a local.get result, the other a constant.
    let mut slot_read: Option<(usize, CellId, SsaOp)> = None;
    let mut const_operand: Option<SsaOperand> = None;
    for arg in add_inst.args.iter() {
        match arg.decode() {
            DecodedOperand::Value(value) => {
                let (get_index, get) = block.ops[..add_index]
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, inst)| inst.result == value)?;
                if !matches!(get.op, SsaOp::CELL_GET_SLOT | SsaOp::CELL_GET_CACHE) {
                    return None;
                }
                if slot_read.is_some() {
                    return None;
                }
                slot_read = Some((get_index, CellId(get.meta), get.op));
            }
            DecodedOperand::Const(_) => {
                if const_operand.is_some() {
                    return None;
                }
                const_operand = Some(*arg);
            }
            DecodedOperand::None => {}
        }
    }
    let (get_index, slot, get_op) = slot_read?;
    let inc_const = const_operand?;
    let add_op = add_inst.op;
    // `slot` must not be reassigned between the get and the load.
    let _ = facts;
    for inst in &block.ops[get_index..load_index] {
        if matches!(inst.op, SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE)
            && CellId(inst.meta) == slot
        {
            return None;
        }
    }
    Some((slot, get_op, add_op, inc_const))
}

/// Block successors of a terminator (edge targets only)./// Block successors of a terminator (edge targets only).
fn successors(terminator: &SsaTerminator) -> collections::Vec<usize> {
    match terminator {
        SsaTerminator::Goto(edge) => collections::vec![edge.target.as_usize()],
        SsaTerminator::Branch {
            then_edge,
            else_edge,
            ..
        } => collections::vec![then_edge.target.as_usize(), else_edge.target.as_usize()],
        SsaTerminator::BrTable { entries, .. } => {
            entries.iter().map(|e| e.target.as_usize()).collect()
        }
        _ => collections::Vec::new(),
    }
}

/// How a def site assigns the slot, as far as the matcher can classify it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DefFact {
    Const(u64),
    RootPlusConst(CellId, u64),
    /// Anything else; poisons whichever property is being checked.
    Other,
}

struct SlotDefs {
    /// Def sites of the slot, in (block, op) order. Site 0 is its value at
    /// function entry: the argument, or wasm's zero for a declared local.
    sites: collections::Vec<(usize, usize, DefFact)>,
    /// Per block: bitmask (by site index) of defs reaching BLOCK ENTRY.
    reach_in: collections::Vec<u64>,
}

/// Compute reaching definitions of `slot` (classified per site). Returns
/// `None` when the slot has more than 63 def sites (bitmask limit) — callers
/// bail conservatively.
fn slot_reaching_defs(program: &SsaProgram, slot: CellId) -> Option<SlotDefs> {
    let mut sites: collections::Vec<(usize, usize, DefFact)> = collections::Vec::new();
    let is_param = program
        .cell_info
        .get(slot.0 as usize)
        .is_none_or(|info| info.is_param);
    let initial = if is_param {
        DefFact::Other
    } else {
        DefFact::Const(0)
    };
    sites.push((usize::MAX, 0, initial));
    for (block_index, block) in program.blocks.iter().enumerate() {
        let mut facts = ValueFacts::default();
        for (op_index, inst) in block.ops.iter().enumerate() {
            match inst.op {
                SsaOp::CELL_GET_SLOT | SsaOp::CELL_GET_CACHE => {
                    facts.insert(inst.result, ValueFact::GetLocal(CellId(inst.meta)));
                }
                SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE => {
                    let set_slot = CellId(inst.meta);
                    if set_slot == slot {
                        let fact = match operand_fact(&program.const_pool, &facts, inst.args[0]) {
                            ValueFact::Const(value) => DefFact::Const(value),
                            ValueFact::LocalPlusConst(base, delta) => {
                                DefFact::RootPlusConst(base, delta)
                            }
                            _ => match same_block_const(program, block, op_index, inst.args[0]) {
                                Some(value) => DefFact::Const(value),
                                None => DefFact::Other,
                            },
                        };
                        sites.push((block_index, op_index, fact));
                    }
                    facts.remove_facts_mentioning(set_slot);
                }
                _ => {
                    if let Some(pool_idx) = inst.op.as_primitive_idx() {
                        match program.primitive_pool[pool_idx as usize].clone() {
                            PrimitiveOpKind::I32Add => {
                                facts.insert(
                                    inst.result,
                                    add_fact(&program.const_pool, &facts, inst),
                                );
                            }
                            PrimitiveOpKind::I32Const { value } => {
                                facts.insert(inst.result, ValueFact::Const(value as u32 as u64));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    if sites.len() > 63 {
        return None;
    }

    // Per-block gen/kill: the LAST def in a block generates; any def kills.
    let block_count = program.blocks.len();
    let mut gen: collections::Vec<u64> = collections::vec![0; block_count];
    let mut kills: collections::Vec<bool> = collections::vec![false; block_count];
    for (site_index, &(block_index, _, _)) in sites.iter().enumerate() {
        if block_index == usize::MAX {
            continue;
        }
        kills[block_index] = true;
        gen[block_index] = 1u64 << site_index; // later sites overwrite: sites are in op order per block
    }

    let entry = program.entry.as_usize();
    let mut reach_in: collections::Vec<u64> = collections::vec![0; block_count];
    if entry < block_count {
        reach_in[entry] = 1; // value at function entry (site 0)
    }
    // Fixpoint.
    let mut changed = true;
    while changed {
        changed = false;
        for (block_index, block) in program.blocks.iter().enumerate() {
            let out = if kills[block_index] {
                gen[block_index]
            } else {
                reach_in[block_index]
            };
            for succ in successors(&block.terminator) {
                if succ < block_count && (reach_in[succ] | out) != reach_in[succ] {
                    reach_in[succ] |= out;
                    changed = true;
                }
            }
        }
    }
    Some(SlotDefs { sites, reach_in })
}

fn apply_rewrite(program: &mut SsaProgram, rewrite: &Rewrite) {
    // Allocate two fresh values: the re-read of the increment slot and the
    // recomputed sum. The counter is i32 by construction.
    let get_value = SsaValue(program.value_types.len() as u32);
    program.value_types.push(crate::value_type::ValueType::I32);
    program.value_sink_cell.push(None);
    let add_value = SsaValue(program.value_types.len() as u32);
    program.value_types.push(crate::value_type::ValueType::I32);
    program.value_sink_cell.push(None);

    let block = &mut program.blocks[rewrite.block];
    // Replace the load with the fresh get, insert the Add after it, and
    // repoint the consuming set at the recomputed value.
    block.ops[rewrite.load_index] = SsaInst {
        op: rewrite.inc_get_op,
        meta: rewrite.inc_slot.0,
        result: get_value,
        args: [SsaOperand::NONE, SsaOperand::NONE],
    };
    block.ops.insert(
        rewrite.load_index + 1,
        SsaInst {
            op: rewrite.inc_add_op,
            meta: 0,
            result: add_value,
            args: [SsaOperand::value(get_value), rewrite.inc_const],
        },
    );
    let set = block.ops[rewrite.load_index + 2..]
        .iter_mut()
        .find(|inst| inst.args[0].as_value() == Some(rewrite.loaded))
        .expect("collection guaranteed a single local.set consumer");
    debug_assert!(matches!(
        set.op,
        SsaOp::CELL_SET_SLOT | SsaOp::CELL_SET_CACHE
    ));
    set.args[0] = SsaOperand::value(add_value);
}

fn call_op_uses_value(
    call: &crate::vm::jit::middle::ssa_ir::ir::SsaCallOp,
    value: SsaValue,
) -> bool {
    use crate::vm::jit::middle::ssa_ir::ir::{SsaCallOp, SsaCallOperandLoc};
    let args_use = |args: &crate::vm::jit::middle::ssa_ir::ir::SsaCallArgs| {
        args.live_suffix.iter().any(|arg| arg.value == value)
    };
    let loc_uses = |loc: &SsaCallOperandLoc| matches!(loc, SsaCallOperandLoc::Live { value: v, .. } if *v == value);
    match call {
        SsaCallOp::CallDirect { args, .. } => args_use(args),
        SsaCallOp::CallIndirect { args, index, .. } => args_use(args) || loc_uses(index),
        SsaCallOp::CallRef {
            args, callee_ref, ..
        } => args_use(args) || loc_uses(callee_ref),
    }
}

fn nonbranch_terminator_uses_value(terminator: &SsaTerminator, value: SsaValue) -> bool {
    use crate::vm::jit::middle::ssa_ir::ir::{SsaCallOperandLoc, SsaScalarResultLoc};
    let loc_uses = |loc: &SsaCallOperandLoc| matches!(loc, SsaCallOperandLoc::Live { value: v, .. } if *v == value);
    let args_use = |args: &crate::vm::jit::middle::ssa_ir::ir::SsaCallArgs| {
        args.live_suffix.iter().any(|arg| arg.value == value)
    };
    match terminator {
        SsaTerminator::ReturnScalar { result, .. } => {
            matches!(result, SsaScalarResultLoc::Live { value: v, .. } if *v == value)
        }
        SsaTerminator::TailCallDirect { args, .. } => args_use(args),
        SsaTerminator::TailCallIndirect { args, index, .. } => args_use(args) || loc_uses(index),
        SsaTerminator::TailCallRef {
            args, callee_ref, ..
        } => args_use(args) || loc_uses(callee_ref),
        _ => false,
    }
}

fn terminator_uses_value(terminator: &SsaTerminator, value: SsaValue) -> bool {
    let edge_uses = |edge: &crate::vm::jit::middle::ssa_ir::ir::SsaEdge| {
        edge.bindings.iter().any(|binding| binding.value == value)
    };
    match terminator {
        SsaTerminator::Goto(edge) => edge_uses(edge),
        SsaTerminator::Branch {
            cond,
            then_edge,
            else_edge,
        } => *cond == value || edge_uses(then_edge) || edge_uses(else_edge),
        SsaTerminator::BrTable { index, entries } => {
            *index == value || entries.iter().any(edge_uses)
        }
        _ => false,
    }
}
