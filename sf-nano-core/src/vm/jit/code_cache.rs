//! A relocatable image of one instance's compiled code.
//!
//! Compiling a large module dominates its start-up. The image holds the
//! emitted text, the constant pool it points into, and the position of every
//! absolute address baked into either, so a later process can map the text
//! at a new base and patch those addresses instead of compiling again.
//!
//! Generated code depends on more than the module's bytes: the backend
//! configuration, the runtime context layout, how each table dispatches and
//! the handle range the instance's functions occupy all shape it. A
//! fingerprint over every such input is stored with the image and an image
//! whose fingerprint differs is ignored, never adapted.
//!
//! The image is trusted input. It is executable code by design; an embedder
//! must store it where only parties already able to run code as the process
//! can write.

use crate::collections;
use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::entities::ModuleInst;
use crate::vm::jit::instance::JitInstance;
use crate::vm::jit::runtime::host_stack::HostStackRatio;

const MAGIC: u32 = 0x4343_4653;
const FORMAT: u32 = 4;
const HEADER_BYTES: usize = 88;
const FUNCTION_BYTES: usize = 40;
const RELOC_BYTES: usize = 24;
const ABSENT: u64 = u64::MAX;

pub(crate) const SITE_MOV64: u8 = 0;
pub(crate) const SITE_LIT64: u8 = 1;

const TARGET_CODE: u8 = 0;
const TARGET_CONST: u8 = 1;
const TARGET_HOST: u8 = 2;

/// Whether this build can produce and consume images. Rebasing needs a
/// fixed-width form for every baked address, which only this backend emits.
pub(crate) const SUPPORTED: bool = cfg!(all(sf_backend_arm64, target_endian = "little"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachedFunction {
    pub base: usize,
    pub internal_entry: usize,
    pub text_len: usize,
    pub error_offset: usize,
    pub total_frame_slots: u16,
    pub frame_prefix_slots: u16,
    pub host_stack: HostStackRatio,
}

/// What one compilation records so its code can be exported later.
#[derive(Debug)]
pub(crate) struct CacheImage {
    pub fingerprint: Fingerprint,
    pub text_len: usize,
    pub info_table_offset: usize,
    pub functions: collections::Vec<Option<CachedFunction>>,
    pub sites: collections::Vec<(usize, u8)>,
}

/// A SHA-256 digest of every input the compiler reads. Whether stored code
/// may run rests on it, so it must resist deliberate collisions: a module is
/// untrusted input, and two that shared a fingerprint would share code.
pub(crate) type Fingerprint = [u8; 32];

struct Hasher(crate::vm::jit::sha256::Sha256);

impl Hasher {
    fn new() -> Self {
        Self(crate::vm::jit::sha256::Sha256::new())
    }

    #[inline]
    fn word(&mut self, value: u64) {
        self.0.update(&value.to_le_bytes());
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.word(bytes.len() as u64);
        self.0.update(bytes);
    }

    fn debug(&mut self, value: &dyn core::fmt::Debug) {
        self.bytes(alloc::format!("{value:?}").as_bytes());
    }
}

/// Detects a truncated or damaged image. Storage is trusted, so this guards
/// against accidents only and need not be collision resistant.
fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0x9e37_79b9_7f4a_7c15u64 ^ bytes.len() as u64;
    let mut mix = |value: u64| {
        hash = (hash ^ value).wrapping_mul(0xff51_afd7_ed55_8ccd);
        hash ^= hash >> 32;
    };
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        mix(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    let mut tail = [0u8; 8];
    let rest = chunks.remainder();
    tail[..rest.len()].copy_from_slice(rest);
    mix(u64::from_le_bytes(tail));
    hash
}

/// A digest of every input the compiler reads for this instance.
pub(crate) fn fingerprint(
    module: &ModuleInst,
    store: &JitInstance,
    backend: BackendConfig,
) -> Fingerprint {
    let mut hasher = Hasher::new();
    hasher.word(u64::from(FORMAT));
    hasher.bytes(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.word(module.config().get_code_cache_stamp());
    hasher.word(u64::from(module.config().get_compiler_ram_budget_bytes()));
    hasher.debug(&backend);
    hasher.debug(&crate::vm::jit::runtime::layout::native_runtime_abi_layout(
        backend.gp_unit_bytes,
    ));
    hasher.word(host_symbols().len() as u64);
    hasher.debug(&store.self_absolute_range());
    hasher.debug(&module.table_dispatch_modes());
    hasher.debug(&module.table_reachable);
    hasher.debug(&module.global_reachable);
    for memory in &module.memories {
        hasher.debug(&memory.limits);
        hasher.word(u64::from(memory_has_guard(memory)));
    }
    for table in &module.tables {
        hasher.debug(&table.limits);
        hasher.debug(&table.value_type);
    }
    for global in &module.globals {
        hasher.debug(&global.value_type);
        hasher.word(u64::from(global.mutable));
    }
    hasher.word(module.tags.len() as u64);
    hasher.word(module.elements.len() as u64);
    hasher.word(module.data.len() as u64);
    for def in module.types.as_slice() {
        hasher.debug(def);
    }
    hasher.word(module.functions.len() as u64);
    for function in &module.functions {
        hasher.word(u64::from(function.type_index()));
        hasher.debug(function.func_type());
        match function.spec() {
            Some(spec) => {
                hasher.word(1);
                hasher.debug(&spec.locals());
                hasher.bytes(spec.code());
            }
            None => hasher.word(0),
        }
    }
    hasher.0.finish()
}

#[cfg(sf_has_guard_pages)]
fn memory_has_guard(memory: &crate::vm::entities::MemInst) -> bool {
    memory.has_guard_pages()
}

#[cfg(not(sf_has_guard_pages))]
fn memory_has_guard(_memory: &crate::vm::entities::MemInst) -> bool {
    false
}

#[cfg(sf_backend_arm64)]
fn host_symbols() -> [usize; 7] {
    use crate::vm::jit::runtime::preserved::{
        memory_copy_entry, memory_fill_entry, preserved_entry,
    };
    use crate::vm::jit::runtime::runtime_call::call_runtime_entry_ptr;
    use crate::vm::jit::runtime::trap::raise_trap;

    unsafe extern "C" {
        fn memset(dest: *mut core::ffi::c_void, value: i32, len: usize) -> *mut core::ffi::c_void;
        fn memmove(
            dest: *mut core::ffi::c_void,
            src: *const core::ffi::c_void,
            len: usize,
        ) -> *mut core::ffi::c_void;
    }

    [
        call_runtime_entry_ptr() as usize,
        raise_trap as *const () as usize,
        preserved_entry as *const () as usize,
        memset as *const () as usize,
        memmove as *const () as usize,
        memory_fill_entry as *const () as usize,
        memory_copy_entry as *const () as usize,
    ]
}

#[cfg(not(sf_backend_arm64))]
fn host_symbols() -> [usize; 0] {
    []
}

const MOV_IMM16_SHIFT: u32 = 5;
const MOV_IMM16_MASK: u32 = 0xffff << MOV_IMM16_SHIFT;

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?,
    ))
}

/// The address a site currently holds.
fn read_site(text: &[u8], offset: usize, kind: u8) -> Option<u64> {
    match kind {
        SITE_LIT64 => read_u64(text, offset),
        SITE_MOV64 => {
            let mut value = 0u64;
            for chunk in 0..4 {
                let inst = read_u32(text, offset + chunk * 4)?;
                value |= u64::from((inst & MOV_IMM16_MASK) >> MOV_IMM16_SHIFT) << (chunk * 16);
            }
            Some(value)
        }
        _ => None,
    }
}

/// The bytes a site holds once it names `value`, given what it holds now.
pub(crate) fn encode_site(text: &[u8], offset: usize, kind: u8, value: u64) -> Option<[u8; 16]> {
    let mut out = [0u8; 16];
    match kind {
        SITE_LIT64 => out[..8].copy_from_slice(&value.to_le_bytes()),
        SITE_MOV64 => {
            for chunk in 0..4 {
                let inst = read_u32(text, offset + chunk * 4)?;
                let imm = ((value >> (chunk * 16)) & 0xffff) as u32;
                let patched = (inst & !MOV_IMM16_MASK) | (imm << MOV_IMM16_SHIFT);
                out[chunk * 4..chunk * 4 + 4].copy_from_slice(&patched.to_le_bytes());
            }
        }
        _ => return None,
    }
    Some(out)
}

pub(crate) const fn site_len(kind: u8) -> usize {
    if kind == SITE_MOV64 {
        16
    } else {
        8
    }
}

/// Serialize an image. `text` is the live code at `base`; `consts` lists each
/// constant allocation the code may point into. Returns `None` when a baked
/// address names something an image cannot describe.
pub(crate) fn export(
    image: &CacheImage,
    text: &[u8],
    base: usize,
    consts: &[&[u64]],
) -> Option<alloc::vec::Vec<u8>> {
    if !SUPPORTED || text.len() != image.text_len {
        return None;
    }
    let hosts = host_symbols();
    let mut const_ranges: alloc::vec::Vec<(usize, usize, usize)> = consts
        .iter()
        .enumerate()
        .map(|(index, words)| {
            let start = words.as_ptr() as usize;
            (start, start + words.len() * 8, index)
        })
        .collect();
    const_ranges.sort_unstable();

    let mut canonical = text.to_vec();
    let mut relocs = alloc::vec::Vec::with_capacity(image.sites.len() * RELOC_BYTES);
    let mut const_order: alloc::vec::Vec<Option<u32>> = alloc::vec![None; consts.len()];
    let mut ordered: alloc::vec::Vec<usize> = alloc::vec::Vec::new();
    let mut sites = image.sites.to_vec();
    sites.sort_unstable();
    sites.dedup();
    for (offset, kind) in sites {
        let value = read_site(text, offset, kind)? as usize;
        let (target_kind, target) = if let Some(index) = hosts.iter().position(|&h| h == value) {
            (TARGET_HOST, index as u64)
        } else if value >= base && value < base + text.len() {
            (TARGET_CODE, (value - base) as u64)
        } else {
            let slot = const_ranges.partition_point(|&(start, _, _)| start <= value);
            let (start, end, index) = *const_ranges.get(slot.checked_sub(1)?)?;
            if value >= end {
                return None;
            }
            let position = match const_order[index] {
                Some(position) => position,
                None => {
                    let position = ordered.len() as u32;
                    const_order[index] = Some(position);
                    ordered.push(index);
                    position
                }
            };
            (
                TARGET_CONST,
                (u64::from(position) << 32) | (value - start) as u64,
            )
        };
        let cleared = encode_site(&canonical, offset, kind, 0)?;
        canonical[offset..offset + site_len(kind)].copy_from_slice(&cleared[..site_len(kind)]);
        relocs.extend_from_slice(&(offset as u64).to_le_bytes());
        relocs.extend_from_slice(&[kind, target_kind, 0, 0, 0, 0, 0, 0]);
        relocs.extend_from_slice(&target.to_le_bytes());
    }

    let table_end = image.info_table_offset.checked_add(
        image.functions.len()
            * core::mem::size_of::<crate::vm::jit::runtime::dispatch_view::NativeLocalCallInfo64>(),
    )?;
    canonical
        .get_mut(image.info_table_offset..table_end)?
        .fill(0);

    let mut body = alloc::vec::Vec::new();
    for function in &image.functions {
        match function {
            Some(function) => {
                body.extend_from_slice(&(function.base as u64).to_le_bytes());
                body.extend_from_slice(&(function.internal_entry as u64).to_le_bytes());
                body.extend_from_slice(&(function.text_len as u64).to_le_bytes());
                body.extend_from_slice(&(function.error_offset as u64).to_le_bytes());
                body.extend_from_slice(&function.total_frame_slots.to_le_bytes());
                body.extend_from_slice(&function.frame_prefix_slots.to_le_bytes());
                body.extend_from_slice(&function.host_stack.to_bits().to_le_bytes());
            }
            None => {
                body.extend_from_slice(&ABSENT.to_le_bytes());
                body.extend_from_slice(&[0u8; FUNCTION_BYTES - 8]);
            }
        }
    }
    for &index in &ordered {
        let words = consts[index];
        body.extend_from_slice(&(words.len() as u64).to_le_bytes());
        for word in words {
            body.extend_from_slice(&word.to_le_bytes());
        }
    }
    let reloc_count = relocs.len() / RELOC_BYTES;
    body.extend_from_slice(&relocs);
    body.extend_from_slice(&canonical);

    let mut blob = alloc::vec::Vec::with_capacity(HEADER_BYTES + body.len());
    blob.extend_from_slice(&MAGIC.to_le_bytes());
    blob.extend_from_slice(&FORMAT.to_le_bytes());
    blob.extend_from_slice(&image.fingerprint);
    blob.extend_from_slice(&checksum(&body).to_le_bytes());
    blob.extend_from_slice(&(image.text_len as u64).to_le_bytes());
    blob.extend_from_slice(&(image.info_table_offset as u64).to_le_bytes());
    blob.extend_from_slice(&(image.functions.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(ordered.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(reloc_count as u64).to_le_bytes());
    debug_assert_eq!(blob.len(), HEADER_BYTES);
    blob.extend_from_slice(&body);
    Some(blob)
}

/// A validated view of a serialized image.
pub(crate) struct ParsedImage<'a> {
    pub info_table_offset: usize,
    pub functions: collections::Vec<Option<CachedFunction>>,
    pub consts: collections::Vec<&'a [u8]>,
    relocs: &'a [u8],
    pub text: &'a [u8],
}

/// Where a baked address should point after loading.
pub(crate) enum RelocTarget {
    Code(usize),
    Const { index: usize, offset: usize },
    Host(usize),
}

impl<'a> ParsedImage<'a> {
    /// Check the header, checksum and every offset. An image that fails any
    /// check is rejected whole.
    pub(crate) fn parse(blob: &'a [u8], fingerprint: &Fingerprint) -> Option<Self> {
        if !SUPPORTED
            || read_u32(blob, 0)? != MAGIC
            || read_u32(blob, 4)? != FORMAT
            || blob.get(8..40)? != fingerprint
        {
            return None;
        }
        let body = blob.get(HEADER_BYTES..)?;
        if read_u64(blob, 40)? != checksum(body) {
            return None;
        }
        let text_len = usize::try_from(read_u64(blob, 48)?).ok()?;
        let info_table_offset = usize::try_from(read_u64(blob, 56)?).ok()?;
        let function_count = usize::try_from(read_u64(blob, 64)?).ok()?;
        let const_count = usize::try_from(read_u64(blob, 72)?).ok()?;
        let reloc_count = usize::try_from(read_u64(blob, 80)?).ok()?;

        let mut cursor = 0usize;
        let function_bytes = function_count.checked_mul(FUNCTION_BYTES)?;
        let table = body.get(cursor..cursor.checked_add(function_bytes)?)?;
        cursor += function_bytes;
        let mut functions = collections::Vec::with_capacity(function_count);
        for record in table.chunks_exact(FUNCTION_BYTES) {
            let base = read_u64(record, 0)?;
            if base == ABSENT {
                functions.push(None);
                continue;
            }
            let function = CachedFunction {
                base: usize::try_from(base).ok()?,
                internal_entry: usize::try_from(read_u64(record, 8)?).ok()?,
                text_len: usize::try_from(read_u64(record, 16)?).ok()?,
                error_offset: usize::try_from(read_u64(record, 24)?).ok()?,
                total_frame_slots: u16::from_le_bytes(record[32..34].try_into().ok()?),
                frame_prefix_slots: u16::from_le_bytes(record[34..36].try_into().ok()?),
                host_stack: HostStackRatio::from_bits(read_u32(record, 36)?),
            };
            let end = function.base.checked_add(function.text_len)?;
            if end > text_len
                || function.base % 4 != 0
                || function.internal_entry < function.base
                || function.internal_entry >= end.max(function.base + 1)
                || function.error_offset < function.base
                || function.error_offset > end
            {
                return None;
            }
            functions.push(Some(function));
        }

        let mut consts = collections::Vec::with_capacity(const_count);
        for _ in 0..const_count {
            let words = usize::try_from(read_u64(body, cursor)?).ok()?;
            cursor = cursor.checked_add(8)?;
            let bytes = words.checked_mul(8)?;
            consts.push(body.get(cursor..cursor.checked_add(bytes)?)?);
            cursor += bytes;
        }

        let reloc_bytes = reloc_count.checked_mul(RELOC_BYTES)?;
        let relocs = body.get(cursor..cursor.checked_add(reloc_bytes)?)?;
        cursor += reloc_bytes;
        let text = body.get(cursor..cursor.checked_add(text_len)?)?;
        if cursor + text_len != body.len() {
            return None;
        }
        let table_end =
            info_table_offset.checked_add(function_count.checked_mul(core::mem::size_of::<
                crate::vm::jit::runtime::dispatch_view::NativeLocalCallInfo64,
            >())?)?;
        if table_end > text_len {
            return None;
        }

        let parsed = Self {
            info_table_offset,
            functions,
            consts,
            relocs,
            text,
        };
        let hosts = host_symbols().len();
        for (offset, kind, target) in parsed.relocs() {
            if kind == u8::MAX || offset.checked_add(site_len(kind))? > text_len {
                return None;
            }
            match target? {
                RelocTarget::Code(target) if target < text_len => {}
                RelocTarget::Const { index, offset }
                    if parsed
                        .consts
                        .get(index)
                        .is_some_and(|data| offset < data.len()) => {}
                RelocTarget::Host(index) if index < hosts => {}
                _ => return None,
            }
        }
        Some(parsed)
    }

    pub(crate) fn relocs(&self) -> impl Iterator<Item = (usize, u8, Option<RelocTarget>)> + '_ {
        self.relocs.chunks_exact(RELOC_BYTES).map(|record| {
            let offset = u64::from_le_bytes(record[0..8].try_into().unwrap()) as usize;
            let kind = record[8];
            let payload = u64::from_le_bytes(record[16..24].try_into().unwrap());
            let target = match record[9] {
                TARGET_CODE => usize::try_from(payload).ok().map(RelocTarget::Code),
                TARGET_CONST => Some(RelocTarget::Const {
                    index: (payload >> 32) as usize,
                    offset: (payload & 0xffff_ffff) as usize,
                }),
                TARGET_HOST => usize::try_from(payload).ok().map(RelocTarget::Host),
                _ => None,
            };
            let kind = if kind == SITE_MOV64 || kind == SITE_LIT64 {
                kind
            } else {
                u8::MAX
            };
            (offset, kind, target)
        })
    }

    pub(crate) fn host_address(index: usize) -> Option<usize> {
        host_symbols().get(index).copied()
    }
}
