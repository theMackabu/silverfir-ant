//! Checking a module's function bodies on several threads.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::Validator;
use crate::{
    collections,
    module::{parser::parse_module, Module},
};

/// Bytecode that takes about as long to validate as two thread starts. Below
/// this much per thread, another thread costs more than it saves.
const MIN_BYTES_PER_THREAD: usize = 16 * 1024;
const MAX_THREADS: usize = 16;

/// Every thread parses the whole module. For a body that is cheap next to
/// validating it, but imports and data only cost time and memory. So a thread
/// has to validate this much more for each of them to be worth it.
const BYTES_PER_IMPORT: usize = 4;
const DATA_PER_BYTE: usize = 256;

/// Whether several threads found every body valid. `false` also when one
/// thread alone is the better choice, so it says nothing about the module:
/// only validating in order tells which error comes first.
///
/// `module` is what `bin` parses to, and its other parts are already valid. A
/// module cannot be shared, but parsing is cheap next to validating, so each
/// thread parses `bin` for itself.
pub(super) fn all_bodies_valid(module: &Module, bin: &[u8]) -> bool {
    let count = module.functions().len();
    let bodies = module.functions().iter().filter_map(|f| f.spec());
    let (locals, body_bytes) = bodies.fold((0, 0), |(locals, bytes), spec| {
        (locals + 1, bytes + spec.code().len())
    });
    let data_bytes: usize = module.data().iter().map(|data| data.get_init().len()).sum();
    let bytes_per_thread =
        MIN_BYTES_PER_THREAD + (count - locals) * BYTES_PER_IMPORT + data_bytes / DATA_PER_BYTE;
    let useful = (body_bytes / bytes_per_thread).min(locals).min(MAX_THREADS);
    if cfg!(target_pointer_width = "32") || useful < 2 {
        return false;
    }
    // Asking the host reads cgroup files, so ask only when it matters.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(useful));
    if threads < 2 {
        return false;
    }
    let name = module.name();
    let next = AtomicUsize::new(0);
    let check = |module: &Module| {
        let indices = core::iter::repeat_with(|| next.fetch_add(1, Ordering::Relaxed));
        Validator::new(module)
            .validate_bodies(indices.take_while(|&index| index < count))
            .is_ok()
    };
    std::thread::scope(|scope| {
        // This thread works too, so one that fails to start is only slower.
        let others: collections::Vec<_> = (1..threads)
            .filter_map(|_| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        parse_module(name, bin).is_ok_and(|module| check(&module))
                    })
                    .ok()
            })
            .collect();
        let mut valid = check(module);
        for other in others {
            valid &= other.join().unwrap_or(false);
        }
        valid
    })
}
