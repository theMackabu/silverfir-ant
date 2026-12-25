//! The JIT compiles real programs. They have shapes that hand-written tests
//! lack, and a debug build checks the compiler's own invariants on the way.
#![cfg(sf_jit)]

use sf_nano_core::{Config, Engine, Import, Instance, Tier};

fn compile(path: &str) {
    let path = format!("{}/../benchmarks/wasi/{path}", env!("CARGO_MANIFEST_DIR"));
    let wasm = std::fs::read(&path).unwrap();
    // Nothing runs, so the host functions need no body.
    let imports = [
        "args_get",
        "args_sizes_get",
        "clock_res_get",
        "clock_time_get",
        "environ_get",
        "environ_sizes_get",
        "fd_close",
        "fd_fdstat_get",
        "fd_fdstat_set_flags",
        "fd_filestat_get",
        "fd_filestat_set_size",
        "fd_prestat_dir_name",
        "fd_prestat_get",
        "fd_read",
        "fd_renumber",
        "fd_seek",
        "fd_sync",
        "fd_write",
        "path_create_directory",
        "path_filestat_get",
        "path_filestat_set_times",
        "path_open",
        "path_readlink",
        "path_remove_directory",
        "path_rename",
        "path_unlink_file",
        "poll_oneoff",
        "proc_exit",
    ]
    .map(|name| Import::func("wasi_snapshot_preview1", name, |_, _, _| unreachable!()));
    for parallel in [false, true] {
        let config = Config::new().tier(Tier::Jit).parallel_compilation(parallel);
        Instance::new(&Engine::new(config).unwrap(), &wasm, &imports)
            .unwrap_or_else(|err| panic!("{path}, parallel {parallel}: {err:?}"));
    }
}

#[test]
fn compiles_coremark() {
    compile("coremark/coremark.wasm");
}

#[test]
fn compiles_c_ray() {
    compile("c-ray/c-ray.wasm");
}

#[test]
fn compiles_lz4() {
    compile("lz4/lz4.wasm");
}

#[test]
fn compiles_bzip2() {
    compile("bzip2/bzip2.wasm");
}

#[test]
fn compiles_lua() {
    compile("lua/lua.wasm");
}

#[test]
fn compiles_sqlite() {
    compile("sqlite/sqlite_bench.wasm");
}
