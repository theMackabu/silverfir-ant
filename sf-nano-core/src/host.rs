use crate::constants::MAX_TABLE_ELEMENTS;
use crate::value_type::ValueType;
use crate::vm::entities::{GlobalInst, MemInst, TableInst};
use crate::vm::imports::{ImportValue, ImportedGlobal, ImportedGlobalState, ImportedTableState};
use crate::vm::value::RefValue as RawRef;
use crate::{Config, FunctionType, Import, Limits, Module, RefValue, WasmError};

impl Module {
    pub fn host_functions(&self) -> impl Iterator<Item = &FunctionType> {
        self.functions.iter().map(|f| f.func_type())
    }

    pub fn host_global(&self, index: usize) -> (ValueType, bool) {
        let g = &self.globals[index];
        (g.value_type(), g.mutable())
    }
}

impl RefValue {
    pub fn host_slot(self) -> usize {
        self.raw.encoded()
    }
}

impl Import {
    pub fn host_memory(limits: Limits) -> Result<Self, WasmError> {
        #[cfg(sf_has_guard_pages)]
        let mem = MemInst::new_guarded(&Config::new(), limits)?;
        #[cfg(not(sf_has_guard_pages))]
        let mem = MemInst::with_heap_pages(&Config::new(), limits, limits.min())?;
        Ok(Self::memory_with_state("", "", limits, Some(mem)))
    }

    pub fn host_buffer(&self) -> Option<(*mut u8, usize)> {
        let ImportValue::Memory(_, Some(mem)) = &self.value else {
            return None;
        };
        Some((mem.memory_ptr(), mem.memory_len()))
    }

    pub fn host_memory_grow(&self, delta: usize) -> Option<usize> {
        let ImportValue::Memory(_, Some(mem)) = &self.value else {
            return None;
        };
        let old = mem.current_pages();
        if mem.host_callback_borrowed()
            || old.checked_add(delta)? > mem.limits.effective_max().min(65536)
        {
            return None;
        }
        mem.grow(delta).then_some(old)
    }

    pub unsafe fn host_global(ty: ValueType, mutable: bool, raw: u64) -> Self {
        let state = ImportedGlobalState {
            global: GlobalInst::new_raw(raw, mutable, ty),
            type_ctx: None,
        };
        Self {
            module: Default::default(),
            name: Default::default(),
            source: None,
            value: ImportValue::Global(ImportedGlobal::State(state), mutable),
        }
    }

    /// The type, mutability and raw value of a global. `None` for a vector,
    /// which does not fit in 64 bits.
    pub fn host_global_get(&self) -> Option<(ValueType, bool, u64)> {
        let ImportValue::Global(ImportedGlobal::State(g), mutable) = &self.value else {
            return None;
        };
        if g.global.value_type == ValueType::V128 {
            return None;
        }
        Some((g.global.value_type, *mutable, g.global.raw()))
    }

    pub unsafe fn host_global_set(&self, ty: ValueType, raw: u64) -> bool {
        let ImportValue::Global(ImportedGlobal::State(g), true) = &self.value else {
            return false;
        };
        if g.global.value_type != ty || ty == ValueType::V128 {
            return false;
        }
        g.global.clone().set_raw(raw);
        true
    }

    pub fn host_tag_type(&self) -> Option<&FunctionType> {
        let ImportValue::Tag(t) = &self.value else {
            return None;
        };
        Some(&t.func_type)
    }

    pub fn host_table(limits: Limits, ty: ValueType) -> Result<Self, WasmError> {
        let state = ImportedTableState {
            table: TableInst::new(limits, ty)?,
            type_ctx: None,
        };
        Ok(Self::table_with_state("", "", limits, Some(state)))
    }

    fn table_state(&self) -> Option<&TableInst> {
        let ImportValue::Table(_, Some(t)) = &self.value else {
            return None;
        };
        Some(&t.table)
    }

    pub fn host_table_info(&self) -> Option<(ValueType, usize)> {
        let t = self.table_state()?;
        Some((t.value_type, t.size()))
    }

    pub fn host_table_get(&self, index: usize) -> Option<usize> {
        Some(self.table_state()?.elements().get(index)?.encoded())
    }

    pub unsafe fn host_table_write(
        &self,
        index: Option<usize>,
        count: usize,
        slot: usize,
    ) -> Option<()> {
        let t = self.table_state()?;
        let mut entries = t.elements_mut();
        if let Some(i) = index {
            *entries.get_mut(i)? = RawRef::new(slot);
        } else {
            let size = entries.len().checked_add(count)?;
            if size > t.limits.effective_max().min(MAX_TABLE_ELEMENTS) {
                return None;
            }
            entries.try_reserve(count).ok()?;
            entries.resize(size, RawRef::new(slot));
        }
        Some(())
    }
}

pub(crate) fn visit_ref(r: RawRef, visit: &mut impl FnMut(usize)) {
    if r.is_host() {
        visit(r.payload());
    }
}

pub(crate) fn visit_values(values: &[crate::vm::value::Value], visit: &mut impl FnMut(usize)) {
    for value in values {
        if let crate::vm::value::Value::Ref(r, _) = value {
            visit_ref(*r, visit);
        }
    }
}

/// The table is not borrowed during `visit`, which may change it: a table of
/// the host can be in use by several worlds. What it stores there meanwhile may
/// be left out.
pub(crate) fn visit_table(table: &TableInst, visit: &mut impl FnMut(usize)) {
    if table.value_type.is_funcref() {
        return;
    }
    let mut chunk = [RawRef::null(); 64];
    let size = table.size();
    let mut start = 0;
    while start < size {
        let count = {
            let elements = table.elements();
            let end = size.min(elements.len()).min(start + chunk.len());
            let next = elements.get(start..end).unwrap_or_default();
            chunk[..next.len()].copy_from_slice(next);
            next.len()
        };
        if count == 0 {
            return;
        }
        for &r in &chunk[..count] {
            visit_ref(r, visit);
        }
        start += count;
    }
}

pub(crate) fn visit_global(global: &GlobalInst, visit: &mut impl FnMut(usize)) {
    if global.value_type.is_ref() {
        visit_ref(RawRef::new(global.raw() as usize), visit);
    }
}

impl Import {
    pub fn visit_host_refs(&self, mut visit: impl FnMut(usize)) {
        match &self.value {
            ImportValue::Table(_, Some(t)) => visit_table(&t.table, &mut visit),
            ImportValue::Global(ImportedGlobal::State(g), _) => visit_global(&g.global, &mut visit),
            _ => {}
        }
    }
}

impl RefValue {
    pub fn host_label(slot: usize) -> Option<usize> {
        let r = RawRef::new(slot);
        r.is_host().then(|| r.payload())
    }
}

/// A counter that advances whenever a memory's backing, a table's elements
/// or an instance's entity records may have changed. An embedder that caches
/// a memory's base and length can skip re-reading them while it is unchanged.
pub fn view_epoch() -> usize {
    crate::vm::entities::view_epoch()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_access_to_a_global_leaves_out_vectors() {
        // Safety: neither global holds a reference.
        let [scalar, vector] =
            [ValueType::I64, ValueType::V128].map(|ty| unsafe { Import::host_global(ty, true, 7) });
        assert_eq!(scalar.host_global_get(), Some((ValueType::I64, true, 7)));
        assert!(unsafe { scalar.host_global_set(ValueType::I64, 8) });
        assert_eq!(scalar.host_global_get(), Some((ValueType::I64, true, 8)));
        assert_eq!(vector.host_global_get(), None);
        assert!(!unsafe { vector.host_global_set(ValueType::V128, 8) });
    }
}
