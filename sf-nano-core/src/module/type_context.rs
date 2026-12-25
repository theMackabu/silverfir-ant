//! Type context for type resolution and subtyping.
//!
//! The module keeps the unified WebAssembly 3.0 type table but still lets most
//! of nano work with resolved `FunctionType`s on functions.

use crate::collections;
use crate::module::type_defs::{CompositeType, DefType, FieldType, FunctionType, StorageType};
use crate::value_type::{HeapType, ValueType};
use tracked_alloc::{collections::BTreeSet, rc::Rc};

#[derive(Clone, Copy)]
pub(crate) struct TypeGroupInfo {
    start: u32,
    pub(crate) len: u32,
    pub(crate) offset: u32,
}

#[derive(Clone)]
pub(crate) struct TypeContext {
    types: Rc<[Rc<DefType>]>,
}

impl TypeContext {
    pub(crate) fn new(types: collections::Vec<Rc<DefType>>) -> Self {
        Self {
            types: collections::into_alloc_vec(types).into(),
        }
    }

    pub(crate) fn get(&self, idx: u32) -> Option<&Rc<DefType>> {
        self.types.get(idx as usize)
    }

    pub(crate) fn as_slice(&self) -> &[Rc<DefType>] {
        &self.types
    }

    pub(crate) fn len(&self) -> usize {
        self.types.len()
    }

    pub(crate) fn get_function_type(&self, idx: u32) -> Option<&Rc<FunctionType>> {
        self.get(idx)
            .and_then(|def_type| match &def_type.composite {
                CompositeType::Func(func_type) => Some(func_type),
                _ => None,
            })
    }

    pub(crate) fn types_equivalent(&self, idx1: u32, idx2: u32) -> bool {
        idx1 == idx2 || Comparison::new(self, self).holds(idx1, idx2)
    }

    pub(crate) fn group_info(&self, idx: u32) -> Option<TypeGroupInfo> {
        let def = self.get(idx)?;
        let Some(rec_group) = def.rec_group else {
            return Some(TypeGroupInfo {
                start: idx,
                len: 1,
                offset: 0,
            });
        };

        let mut start = idx;
        while start > 0
            && self
                .get(start - 1)
                .is_some_and(|prev| prev.rec_group == Some(rec_group))
        {
            start -= 1;
        }

        let mut end = idx + 1;
        while self
            .get(end)
            .is_some_and(|next| next.rec_group == Some(rec_group))
        {
            end += 1;
        }

        Some(TypeGroupInfo {
            start,
            len: end - start,
            offset: idx - start,
        })
    }
}

impl core::ops::Deref for TypeContext {
    type Target = [Rc<DefType>];

    fn deref(&self) -> &Self::Target {
        &self.types
    }
}

impl AsRef<[Rc<DefType>]> for TypeContext {
    fn as_ref(&self) -> &[Rc<DefType>] {
        &self.types
    }
}

impl core::fmt::Debug for TypeContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TypeContext")
            .field("num_types", &self.types.len())
            .finish()
    }
}

pub(crate) fn check_function_types_equivalent(
    export_type: &FunctionType,
    import_type: &FunctionType,
    export_type_ctx: &TypeContext,
) -> bool {
    if export_type.params().len() != import_type.params().len()
        || export_type.results().len() != import_type.results().len()
    {
        return false;
    }

    for (exp_param, imp_param) in export_type.params().iter().zip(import_type.params().iter()) {
        if !value_types_equivalent_cross_module(exp_param, imp_param, export_type_ctx) {
            return false;
        }
    }

    for (exp_result, imp_result) in export_type
        .results()
        .iter()
        .zip(import_type.results().iter())
    {
        if !value_types_equivalent_cross_module(exp_result, imp_result, export_type_ctx) {
            return false;
        }
    }

    true
}

pub(crate) fn concrete_type_matches_cross_context(
    actual_type_ctx: &TypeContext,
    actual_type_idx: u32,
    expected_type_ctx: &TypeContext,
    expected_type_idx: u32,
) -> bool {
    let mut stack = collections::vec![actual_type_idx];
    let mut visited = collections::Vec::new();

    while let Some(current_idx) = stack.pop() {
        if visited.contains(&current_idx) {
            continue;
        }
        visited.push(current_idx);

        if Comparison::new(actual_type_ctx, expected_type_ctx).holds(current_idx, expected_type_idx)
        {
            return true;
        }

        let Some(def_type) = actual_type_ctx.get(current_idx) else {
            continue;
        };
        for &super_idx in &def_type.supertypes {
            stack.push(super_idx);
        }
    }

    false
}

pub(crate) fn value_types_equivalent_cross_module(
    exp_type: &ValueType,
    imp_type: &ValueType,
    export_type_ctx: &TypeContext,
) -> bool {
    match (exp_type, imp_type) {
        (ValueType::I32, ValueType::I32) => true,
        (ValueType::I64, ValueType::I64) => true,
        (ValueType::F32, ValueType::F32) => true,
        (ValueType::F64, ValueType::F64) => true,
        (ValueType::V128, ValueType::V128) => true,
        (ValueType::Ref(exp_ref), ValueType::Ref(imp_ref)) => {
            if exp_ref.nullable != imp_ref.nullable {
                return false;
            }

            match (&exp_ref.heap_type, &imp_ref.heap_type) {
                (HeapType::Abstract(a1), HeapType::Abstract(a2)) => a1 == a2,
                (HeapType::Concrete(exp_idx), HeapType::Concrete(imp_idx)) => {
                    if exp_idx == imp_idx {
                        true
                    } else {
                        export_type_ctx.types_equivalent(*exp_idx, *imp_idx)
                    }
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Compares types of two contexts, or of one with itself.
///
/// Two types are equal if their recursion groups are, member by member, where
/// a reference into the own group counts by its position there. A reference to
/// an earlier group makes the two groups it leads to another pair to compare.
/// Each pair is compared once and assumed equal from then on. A recursive
/// comparison instead overflows the native stack on a long chain of types, and
/// takes 2^n steps for n types that each refer to the one before twice.
struct Comparison<'a> {
    lhs: &'a TypeContext,
    rhs: &'a TypeContext,
    seen: BTreeSet<(u32, u32)>,
    pending: collections::Vec<GroupPair>,
}

/// Two recursion groups of the same length.
#[derive(Clone, Copy)]
struct GroupPair {
    lhs_start: u32,
    rhs_start: u32,
    len: u32,
}

impl<'a> Comparison<'a> {
    fn new(lhs: &'a TypeContext, rhs: &'a TypeContext) -> Self {
        Self {
            lhs,
            rhs,
            seen: BTreeSet::new(),
            pending: collections::Vec::new(),
        }
    }

    fn holds(mut self, lhs_idx: u32, rhs_idx: u32) -> bool {
        if !self.require(lhs_idx, rhs_idx) {
            return false;
        }
        while let Some(group) = self.pending.pop() {
            if !(0..group.len).all(|offset| self.members(group, offset)) {
                return false;
            }
        }
        true
    }

    /// Notes that these types have to be equal. False if they cannot be.
    fn require(&mut self, lhs_idx: u32, rhs_idx: u32) -> bool {
        let (Some(lhs), Some(rhs)) = (self.lhs.group_info(lhs_idx), self.rhs.group_info(rhs_idx))
        else {
            return false;
        };
        if lhs.len != rhs.len || lhs.offset != rhs.offset {
            return false;
        }
        let same_context = core::ptr::eq(self.lhs.as_ref(), self.rhs.as_ref());
        if !(same_context && lhs.start == rhs.start) && self.seen.insert((lhs.start, rhs.start)) {
            self.pending.push(GroupPair {
                lhs_start: lhs.start,
                rhs_start: rhs.start,
                len: lhs.len,
            });
        }
        true
    }

    fn members(&mut self, group: GroupPair, offset: u32) -> bool {
        let (Some(lhs), Some(rhs)) = (
            self.lhs.get(group.lhs_start + offset),
            self.rhs.get(group.rhs_start + offset),
        ) else {
            return false;
        };
        lhs.is_final == rhs.is_final
            && lhs.supertypes.len() == rhs.supertypes.len()
            && (lhs.supertypes.iter().zip(&rhs.supertypes))
                .all(|(&lhs, &rhs)| self.indices(group, lhs, rhs))
            && match (&lhs.composite, &rhs.composite) {
                (CompositeType::Func(lhs), CompositeType::Func(rhs)) => {
                    self.value_types(group, lhs.params(), rhs.params())
                        && self.value_types(group, lhs.results(), rhs.results())
                }
                (CompositeType::Struct(lhs), CompositeType::Struct(rhs)) => {
                    lhs.fields.len() == rhs.fields.len()
                        && (lhs.fields.iter().zip(&rhs.fields))
                            .all(|(lhs, rhs)| self.fields(group, lhs, rhs))
                }
                (CompositeType::Array(lhs), CompositeType::Array(rhs)) => {
                    self.fields(group, &lhs.element, &rhs.element)
                }
                _ => false,
            }
    }

    fn fields(&mut self, group: GroupPair, lhs: &FieldType, rhs: &FieldType) -> bool {
        lhs.mutable == rhs.mutable
            && match (&lhs.storage, &rhs.storage) {
                (StorageType::Val(lhs), StorageType::Val(rhs)) => self.value_type(group, lhs, rhs),
                (StorageType::Packed(lhs), StorageType::Packed(rhs)) => lhs == rhs,
                _ => false,
            }
    }

    fn value_types(&mut self, group: GroupPair, lhs: &[ValueType], rhs: &[ValueType]) -> bool {
        lhs.len() == rhs.len()
            && (lhs.iter().zip(rhs)).all(|(lhs, rhs)| self.value_type(group, lhs, rhs))
    }

    fn value_type(&mut self, group: GroupPair, lhs: &ValueType, rhs: &ValueType) -> bool {
        if let (ValueType::Ref(lhs), ValueType::Ref(rhs)) = (lhs, rhs) {
            if let (HeapType::Concrete(lhs_idx), HeapType::Concrete(rhs_idx)) =
                (lhs.heap_type, rhs.heap_type)
            {
                return lhs.nullable == rhs.nullable && self.indices(group, lhs_idx, rhs_idx);
            }
        }
        lhs == rhs
    }

    fn indices(&mut self, group: GroupPair, lhs_idx: u32, rhs_idx: u32) -> bool {
        let inside = |idx: u32, start: u32| {
            idx.checked_sub(start)
                .filter(|&position| position < group.len)
        };
        match (
            inside(lhs_idx, group.lhs_start),
            inside(rhs_idx, group.rhs_start),
        ) {
            (Some(lhs), Some(rhs)) => lhs == rhs,
            (None, None) => self.require(lhs_idx, rhs_idx),
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TypeContext;
    use crate::{
        collections,
        module::type_defs::{CompositeType, DefType, FunctionType},
        value_type::{HeapType, RefType, ValueType},
    };
    use tracked_alloc::rc::Rc;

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
    fn singleton_function_types_remain_structurally_equivalent() {
        let ctx = TypeContext::new(collections::vec![
            func_type(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64]
            ),
            func_type(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64]
            ),
        ]);

        assert!(ctx.types_equivalent(0, 1));
    }

    #[test]
    fn larger_recursive_group_is_not_equivalent_to_standalone_function() {
        let ctx = TypeContext::new(collections::vec![
            rec_func_type(0, collections::vec![], collections::vec![]),
            rec_func_type(0, collections::vec![], collections::vec![]),
            func_type(collections::vec![], collections::vec![]),
        ]);

        assert!(!ctx.types_equivalent(0, 2));
        assert!(!ctx.types_equivalent(1, 2));
    }

    #[test]
    fn isorecursive_groups_match_only_at_corresponding_offsets() {
        let ctx = TypeContext::new(collections::vec![
            rec_func_type(
                0,
                collections::vec![ValueType::Ref(RefType::non_nullable_concrete(1))],
                collections::vec![],
            ),
            rec_func_type(
                0,
                collections::vec![ValueType::Ref(RefType::non_nullable_concrete(0))],
                collections::vec![],
            ),
            rec_func_type(
                1,
                collections::vec![ValueType::Ref(RefType::non_nullable_concrete(3))],
                collections::vec![],
            ),
            rec_func_type(
                1,
                collections::vec![ValueType::Ref(RefType::non_nullable_concrete(2))],
                collections::vec![],
            ),
        ]);

        assert!(ctx.types_equivalent(0, 2));
        assert!(ctx.types_equivalent(1, 3));
        assert!(!ctx.types_equivalent(0, 3));
    }

    #[test]
    fn recursive_group_members_must_keep_internal_reference_shape() {
        let ctx = TypeContext::new(collections::vec![
            rec_func_type(
                0,
                collections::vec![ValueType::Ref(RefType::new(false, HeapType::Concrete(0),))],
                collections::vec![],
            ),
            rec_func_type(
                1,
                collections::vec![ValueType::Ref(RefType::new(false, HeapType::Concrete(1),))],
                collections::vec![],
            ),
            rec_func_type(
                2,
                collections::vec![ValueType::Ref(RefType::new(false, HeapType::Concrete(0),))],
                collections::vec![],
            ),
        ]);

        assert!(ctx.types_equivalent(0, 1));
        assert!(!ctx.types_equivalent(0, 2));
    }

    #[test]
    fn cross_context_recursive_types_require_matching_group_shape() {
        let actual = TypeContext::new(collections::vec![
            rec_func_type(0, collections::vec![], collections::vec![]),
            Rc::new(DefType {
                composite: CompositeType::Struct(crate::module::type_defs::StructType::new(
                    collections::vec![],
                )),
                supertypes: collections::vec![],
                is_final: true,
                rec_group: Some(0),
            }),
        ]);
        let expected = TypeContext::new(collections::vec![
            Rc::new(DefType {
                composite: CompositeType::Struct(crate::module::type_defs::StructType::new(
                    collections::vec![],
                )),
                supertypes: collections::vec![],
                is_final: true,
                rec_group: Some(1),
            }),
            rec_func_type(1, collections::vec![], collections::vec![]),
        ]);

        assert!(!super::concrete_type_matches_cross_context(
            &actual, 0, &expected, 1
        ));
    }
}
