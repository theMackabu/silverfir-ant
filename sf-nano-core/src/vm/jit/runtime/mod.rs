//! What the emitted code runs inside.
//!
//! Executable memory, the native context and frame layout, traps, and the
//! runtime-call boundary back into Rust. The whole subtree is reached only
//! through the JIT, so the per-module `sf_jit` attributes this file used to
//! carry are now stated once by its position under [`super`].

use crate::error::WasmError;
use crate::vm::jit::instance::JitInstance;
use crate::vm::link::{InstanceId, InstanceLease, InstanceToken};
use crate::vm::value::Value;
use core::marker::PhantomData;
use core::ptr::NonNull;

pub(crate) mod code;
pub(crate) mod code_buf;
pub(crate) mod common;
pub(crate) mod context;
pub(crate) mod dispatch_view;
pub(crate) mod frame_values;
#[cfg(sf_has_guard_pages)]
pub(crate) mod guard_pages;
pub(crate) mod host_stack;
pub(crate) mod layout;
pub(crate) mod os;
pub(crate) mod preserved;
pub(crate) mod runtime_call;
pub(crate) mod trap;
#[cfg(sf_has_guard_pages)]
pub(crate) mod trap_signal;

mod native_eval;

/// Scoped access to the store whose function is currently being evaluated.
///
/// It either owns a checkout token of an occupied instance, or somebody else
/// keeps the store where it is for `'a`: a lease, the evaluation that a runtime
/// call belongs to, or the instantiation that has not published it yet.
/// Neither variant exposes a store reference beyond a `with_store` closure, so
/// several capabilities for one store may exist while calls nest.
pub(crate) enum StoreAccess<'a> {
    CheckedOut(InstanceToken),
    Held {
        pointer: NonNull<JitInstance>,
        id: InstanceId,
        lifetime: PhantomData<&'a JitInstance>,
    },
}

impl StoreAccess<'static> {
    #[inline]
    pub(crate) fn checked_out(token: InstanceToken) -> Self {
        Self::CheckedOut(token)
    }
}

impl<'a> StoreAccess<'a> {
    /// Access through a lease, whose checkout keeps the store in its slot for
    /// as long as it is borrowed. This saves counting another checkout. `None`
    /// if the instance is not a JIT store.
    #[inline]
    pub(crate) fn leased(lease: &'a InstanceLease) -> Option<Self> {
        let token = lease.token();
        let store = token.jit_pointer()?;
        // Safety: `token` is a checkout, and it cannot go before `'a` ends.
        Some(unsafe { Self::held_raw(store, token.id()) })
    }

    /// Access to a store that the caller knows to stay.
    ///
    /// # Safety
    ///
    /// `pointer` must identify a live store that is neither moved nor dropped
    /// during `'a`. Whenever the capability is used, no reference to the store
    /// may be live outside of it.
    #[inline]
    pub(crate) unsafe fn held_raw(pointer: *mut JitInstance, id: InstanceId) -> Self {
        Self::Held {
            pointer: NonNull::new(pointer).expect("store pointer must be non-null"),
            id,
            lifetime: PhantomData,
        }
    }

    #[inline]
    pub(crate) const fn id(&self) -> InstanceId {
        match self {
            Self::CheckedOut(token) => token.id(),
            Self::Held { id, .. } => *id,
        }
    }

    /// Return the capability's stable pointer without materializing a store.
    #[inline]
    pub(crate) fn store_pointer(&self) -> Result<*mut JitInstance, WasmError> {
        match self {
            Self::CheckedOut(token) => token
                .jit_pointer()
                .ok_or_else(|| WasmError::internal("instance is not a JIT store")),
            Self::Held { pointer, .. } => Ok(pointer.as_ptr()),
        }
    }

    /// Materialize for one non-reentrant read scope.
    ///
    /// The closure must not invoke guest code, call a host callback, or
    /// return a pointer derived from the store for later dereference.
    #[inline]
    pub(crate) fn with_store<R>(
        &self,
        use_store: impl for<'store> FnOnce(&'store JitInstance) -> R,
    ) -> Result<R, WasmError> {
        let store = match self {
            Self::CheckedOut(token) => token
                .jit()
                .ok_or_else(|| WasmError::internal("instance is not a JIT store"))?,
            Self::Held { pointer, .. } => unsafe { pointer.as_ref() },
        };
        Ok(use_store(store))
    }

    /// Materialize for one non-reentrant mutation scope.
    ///
    /// The closure must not invoke guest code, call a host callback, or
    /// return a pointer derived from the store for later dereference.
    #[inline]
    pub(crate) fn with_store_mut<R>(
        &mut self,
        use_store: impl for<'store> FnOnce(&'store mut JitInstance) -> R,
    ) -> Result<R, WasmError> {
        let store = match self {
            Self::CheckedOut(token) => token
                .jit_mut()
                .ok_or_else(|| WasmError::internal("instance is not a JIT store"))?,
            Self::Held { pointer, .. } => unsafe { pointer.as_mut() },
        };
        Ok(use_store(store))
    }
}

/// Recover the capability for the store named by a live native context.
///
/// A native context is only live inside an evaluation of its store. An
/// occupied store is held by that evaluation's checkout token, and a start
/// function runs against the unpublished boxed store. Either way the store stays
/// for as long as the context is borrowed, and so may the capability, without a
/// second checkout.
pub(crate) fn current_store_access(
    ctx: &context::NativeContext,
) -> Result<StoreAccess<'_>, WasmError> {
    let id = ctx
        .store()
        .ok_or_else(|| WasmError::internal("native context is missing its store"))?
        .instance_backref()
        .self_id();
    // Safety: the evaluation that `ctx` is borrowed from keeps the store.
    Ok(unsafe { StoreAccess::held_raw(ctx.store, id) })
}

/// Run one function in an occupied instance through the native engine.
///
/// `results` must hold exactly one slot per function result.
#[inline]
pub(crate) fn eval(
    token: InstanceToken,
    local_index: u32,
    args: &[Value],
    results: &mut [Value],
) -> Result<(), WasmError> {
    let mut access = StoreAccess::checked_out(token);
    eval_access(&mut access, local_index, args, results)
}

/// Run one numeric-only function in an occupied instance over plain slots.
#[inline]
pub(crate) fn eval_slots(
    token: InstanceToken,
    local_index: u32,
    args: &[u64],
    results: &mut [u64],
) -> Result<(), WasmError> {
    let mut access = StoreAccess::checked_out(token);
    eval_slots_access(&mut access, local_index, args, results)
}

#[inline]
pub(crate) fn eval_slots_access(
    access: &mut StoreAccess<'_>,
    local_index: u32,
    args: &[u64],
    results: &mut [u64],
) -> Result<(), WasmError> {
    native_eval::eval_slots(access, local_index, args, results)
}

/// Run a start function while its store remains unpublished in a vacant slot.
///
/// # Safety
///
/// `store` must point to the live boxed store reserved as `id`, and no store
/// materialization may be live when this function is called. The box must not
/// move or be dropped until evaluation returns.
#[inline]
pub(crate) unsafe fn eval_initializing(
    store: *mut JitInstance,
    id: InstanceId,
    local_index: u32,
    args: &[Value],
    results: &mut [Value],
) -> Result<(), WasmError> {
    let mut access = unsafe { StoreAccess::held_raw(store, id) };
    eval_access(&mut access, local_index, args, results)
}

#[inline]
pub(crate) fn eval_access(
    access: &mut StoreAccess<'_>,
    local_index: u32,
    args: &[Value],
    results: &mut [Value],
) -> Result<(), WasmError> {
    native_eval::eval(access, local_index, args, results)
}

impl crate::vm::entities::HostValueContext for StoreAccess<'_> {
    fn world(&self) -> usize {
        self.id().world()
    }
    fn import_value(
        &self,
        value: crate::Value,
    ) -> Result<crate::vm::value::Value, crate::WasmError> {
        self.with_store(|store| crate::vm::link::RefTypeOwner::Jit(store).import_value(value))?
    }
    fn validate_results(
        &self,
        values: &[crate::vm::value::Value],
        types: &[crate::value_type::ValueType],
    ) -> Result<(), crate::WasmError> {
        self.with_store(|store| {
            crate::vm::link::validate_host_results(
                values,
                types,
                crate::vm::link::RefTypeOwner::Jit(store),
            )
        })?
    }
}
