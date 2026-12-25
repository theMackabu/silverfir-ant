//! Canonical type indices: one number per group of equivalent types, so that
//! generated code can compare types without walking their definitions.

use crate::collections;
use crate::module::type_context::TypeContext;
use crate::module::type_defs::{CompositeType, PackedType, StorageType};
use crate::value_type::{HeapType, ValueType};
use tracked_alloc::rc::Rc;

struct ShapeHasher(u64);

impl ShapeHasher {
    #[inline]
    fn push(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn value_type(&mut self, ty: &ValueType) {
        match ty {
            ValueType::I32 => self.push(1),
            ValueType::I64 => self.push(2),
            ValueType::F32 => self.push(3),
            ValueType::F64 => self.push(4),
            ValueType::V128 => self.push(5),
            ValueType::Unknown => self.push(6),
            ValueType::Ref(ref_type) => {
                self.push(7 + u64::from(ref_type.nullable));
                self.push(match ref_type.heap_type {
                    HeapType::Abstract(_) => 1,
                    HeapType::Concrete(_) => 2,
                });
            }
        }
    }

    fn storage_type(&mut self, storage: &StorageType) {
        match storage {
            StorageType::Val(ty) => {
                self.push(1);
                self.value_type(ty);
            }
            StorageType::Packed(PackedType::I8) => self.push(2),
            StorageType::Packed(PackedType::I16) => self.push(3),
        }
    }
}

fn shape_key(types: &TypeContext, idx: u32) -> u64 {
    let mut hasher = ShapeHasher(0xcbf2_9ce4_8422_2325);
    let Some(def) = types.get(idx) else {
        return hasher.0;
    };
    if let Some(group) = types.group_info(idx) {
        hasher.push(u64::from(group.len));
        hasher.push(u64::from(group.offset));
    }
    hasher.push(u64::from(def.is_final));
    hasher.push(def.supertypes.len() as u64);
    match &def.composite {
        CompositeType::Func(func) => {
            hasher.push(1);
            hasher.push(func.params().len() as u64);
            hasher.push(func.results().len() as u64);
            for ty in func.params().iter().chain(func.results()) {
                hasher.value_type(ty);
            }
        }
        CompositeType::Struct(struct_type) => {
            hasher.push(2);
            hasher.push(struct_type.fields.len() as u64);
            for field in &struct_type.fields {
                hasher.push(u64::from(field.mutable));
                hasher.storage_type(&field.storage);
            }
        }
        CompositeType::Array(array_type) => {
            hasher.push(3);
            hasher.push(u64::from(array_type.element.mutable));
            hasher.storage_type(&array_type.element.storage);
        }
    }
    hasher.0
}

/// For each type, the lowest index of a type equivalent to it. Generated code
/// compares these instead of walking type definitions.
pub(crate) fn canonical_type_indices(types: &TypeContext) -> Rc<[u32]> {
    let len = types.len();
    let mut order: collections::Vec<(u64, u32)> = (0..len as u32)
        .map(|idx| (shape_key(types, idx), idx))
        .collect();
    order.sort_unstable();

    let mut canonical: collections::Vec<u32> = (0..len as u32).collect();
    let mut representatives: collections::Vec<u32> = collections::Vec::new();
    let mut bucket_key = None;
    for &(key, idx) in order.iter() {
        if bucket_key != Some(key) {
            bucket_key = Some(key);
            representatives.clear();
        }
        match representatives
            .iter()
            .copied()
            .find(|&representative| types.types_equivalent(representative, idx))
        {
            Some(representative) => canonical[idx as usize] = representative,
            None => representatives.push(idx),
        }
    }
    collections::into_alloc_vec(canonical).into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::type_defs::{DefType, FunctionType};
    use crate::value_type::RefType;

    fn func_type(
        params: collections::Vec<ValueType>,
        results: collections::Vec<ValueType>,
    ) -> Rc<DefType> {
        Rc::new(DefType {
            composite: CompositeType::Func(Rc::new(FunctionType::new(params, results))),
            supertypes: collections::vec![],
            is_final: true,
            rec_group: None,
        })
    }

    fn rec_func_type(
        rec_group: u32,
        params: collections::Vec<ValueType>,
        results: collections::Vec<ValueType>,
    ) -> Rc<DefType> {
        Rc::new(DefType {
            composite: CompositeType::Func(Rc::new(FunctionType::new(params, results))),
            supertypes: collections::vec![],
            is_final: true,
            rec_group: Some(rec_group),
        })
    }

    #[test]
    fn canonical_indices_name_the_first_equivalent_type() {
        let concrete = |idx| ValueType::Ref(RefType::new(true, HeapType::Concrete(idx)));
        let ctx = TypeContext::new(collections::vec![
            func_type(collections::vec![ValueType::I32], collections::vec![]),
            func_type(collections::vec![ValueType::I64], collections::vec![]),
            func_type(collections::vec![ValueType::I32], collections::vec![]),
            rec_func_type(0, collections::vec![concrete(4)], collections::vec![]),
            rec_func_type(0, collections::vec![concrete(3)], collections::vec![]),
            func_type(collections::vec![concrete(0)], collections::vec![]),
            rec_func_type(1, collections::vec![concrete(7)], collections::vec![]),
            rec_func_type(1, collections::vec![concrete(6)], collections::vec![]),
            func_type(collections::vec![concrete(2)], collections::vec![]),
            func_type(collections::vec![concrete(1)], collections::vec![]),
            func_type(collections::vec![ValueType::I64], collections::vec![]),
        ]);

        let mut expected = collections::Vec::new();
        for idx in 0..ctx.len() as u32 {
            let first = (0..idx)
                .find(|&prior| ctx.types_equivalent(prior, idx))
                .unwrap_or(idx);
            expected.push(first);
        }

        assert_eq!(&canonical_type_indices(&ctx)[..], &expected[..]);
        assert_eq!(&expected[..], &[0, 1, 0, 3, 4, 5, 3, 4, 5, 9, 1]);
    }
}
