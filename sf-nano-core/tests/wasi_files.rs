//! What a WASI program is told when the host cannot read or write a file.
#![cfg(all(feature = "wasi", target_os = "linux"))]

use sf_nano_core::wasi::{wasi_imports, WasiContextBuilder};
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const SUCCESS: i32 = 0;
const INVAL: i32 = 28;
const IO: i32 = 29;

/// Descriptor 3 is `dir`. Buffer lists: at 0 one of 8 bytes at 100, at 16 the
/// same followed by one outside the memory.
struct Guest(Instance);

impl Guest {
    fn new(tier: Tier, dir: &str) -> Self {
        let wasm = wat::parse_str(
            r#"(module
            (import "wasi_snapshot_preview1" "path_open" (func $open (param i32 i32 i32 i32 i32 i64 i64 i32 i32) (result i32)))
            (import "wasi_snapshot_preview1" "fd_pread" (func $pread (param i32 i32 i32 i64 i32) (result i32)))
            (import "wasi_snapshot_preview1" "fd_pwrite" (func $pwrite (param i32 i32 i32 i64 i32) (result i32)))
            (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
            (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
            (import "wasi_snapshot_preview1" "fd_tell" (func $tell (param i32 i32) (result i32)))
            (memory (export "memory") 1)
            (data (i32.const 0) "\64\00\00\00\08\00\00\00")
            (data (i32.const 16) "\64\00\00\00\08\00\00\00\00\00\ff\ff\08\00\00\00")
            (data (i32.const 100) "abcdefgh")
            (data (i32.const 200) "data")
            (data (i32.const 220) "mem")
            (func (export "open") (param $name i32) (param $len i32) (param $rights i64) (result i32)
                (local $error i32)
                (local.set $error (call $open (i32.const 3) (i32.const 1) (local.get $name) (local.get $len) (i32.const 0)
                        (local.get $rights) (i64.const 0) (i32.const 0) (i32.const 300)))
                (if (local.get $error) (then (return (i32.sub (i32.const 0) (local.get $error)))))
                (i32.load (i32.const 300)))
            (func (export "pread") (param i32 i32 i32 i64) (result i32)
                (call $pread (local.get 0) (local.get 1) (local.get 2) (local.get 3) (i32.const 300)))
            (func (export "pwrite") (param i32 i32 i32 i64) (result i32)
                (call $pwrite (local.get 0) (local.get 1) (local.get 2) (local.get 3) (i32.const 300)))
            (func (export "read") (param i32) (result i32)
                (call $read (local.get 0) (i32.const 0) (i32.const 1) (i32.const 300)))
            (func (export "write") (param i32) (result i32)
                (call $write (local.get 0) (i32.const 0) (i32.const 1) (i32.const 300)))
            (func (export "tell") (param i32) (result i64)
                (if (call $tell (local.get 0) (i32.const 304)) (then (return (i64.const -1))))
                (i64.load (i32.const 304)))
            (func (export "count") (result i32) (i32.load (i32.const 300))))"#,
        )
        .unwrap();
        let context = WasiContextBuilder::new().preopen_dir("/", dir).build();
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        Guest(Instance::new(&engine, &wasm, &wasi_imports(context)).unwrap())
    }

    fn call(&mut self, name: &str, args: &[Value]) -> i64 {
        match self.0.invoke(name, args).unwrap().as_slice() {
            [Value::I32(value)] => i64::from(*value),
            [Value::I64(value)] => *value,
            other => panic!("unexpected result of {name}: {other:?}"),
        }
    }

    fn open(&mut self, name: i32, len: i32) -> i32 {
        // fd_read, fd_seek, fd_tell, fd_write
        let rights = 1 << 1 | 1 << 2 | 1 << 5 | 1 << 6;
        let fd = self.call(
            "open",
            &[Value::I32(name), Value::I32(len), Value::I64(rights)],
        );
        assert!(fd > 3, "path_open failed: errno {}", -fd);
        fd as i32
    }

    fn at(&mut self, name: &str, fd: i32, list: i32, buffers: i32, offset: i64) -> i32 {
        let args = [
            Value::I32(fd),
            Value::I32(list),
            Value::I32(buffers),
            Value::I64(offset),
        ];
        self.call(name, &args) as i32
    }
}

#[test]
fn positioned_io_never_moves_the_file_position() {
    let dir = std::env::temp_dir().join(format!("sf-nano-wasi-files-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for &tier in Tier::ALL {
        std::fs::write(dir.join("data"), "0123456789012345678901234567890123456789").unwrap();
        let mut guest = Guest::new(tier, dir.to_str().unwrap());
        let fd = guest.open(200, 4);
        assert_eq!(guest.call("read", &[Value::I32(fd)]), 0);
        for op in ["pread", "pwrite"] {
            assert_eq!(guest.at(op, fd, 0, 1, 20), SUCCESS, "{tier:?} {op}");
            assert_eq!(guest.call("tell", &[Value::I32(fd)]), 8, "{tier:?} {op}");
            assert_eq!(guest.at(op, fd, 16, 2, 20), INVAL, "{tier:?} {op}");
            assert_eq!(
                guest.call("tell", &[Value::I32(fd)]),
                8,
                "{tier:?} {op}, bad buffer"
            );
        }
    }
    std::fs::remove_file(dir.join("data")).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

#[test]
fn a_failed_transfer_is_not_reported_as_an_empty_one() {
    for &tier in Tier::ALL {
        // Page 0 is never mapped, so nothing can be read or written there.
        let mut guest = Guest::new(tier, &format!("/proc/{}", std::process::id()));
        let mem = guest.open(220, 3);
        assert_eq!(guest.at("pread", mem, 0, 1, 0), IO, "{tier:?} pread");
        assert_eq!(guest.at("pwrite", mem, 0, 1, 0), IO, "{tier:?} pwrite");
        for op in ["read", "write"] {
            let errno = guest.call(op, &[Value::I32(mem)]);
            assert_eq!(errno, i64::from(IO), "{tier:?} {op}");
        }
    }
}

#[test]
fn setting_one_file_time_leaves_the_other() {
    use std::time::{Duration, SystemTime, UNIX_EPOCH};
    const ATIM: i32 = 1;
    const ATIM_NOW: i32 = 2;
    const MTIM: i32 = 4;
    const MTIM_NOW: i32 = 8;
    let wasm = wat::parse_str(
        r#"(module
        (import "wasi_snapshot_preview1" "path_open" (func $open (param i32 i32 i32 i32 i32 i64 i64 i32 i32) (result i32)))
        (import "wasi_snapshot_preview1" "path_filestat_set_times" (func $path (param i32 i32 i32 i32 i64 i64 i32) (result i32)))
        (import "wasi_snapshot_preview1" "fd_filestat_set_times" (func $fd (param i32 i64 i64 i32) (result i32)))
        (memory (export "memory") 1)
        (data (i32.const 200) "data")
        (func (export "path") (param i64 i64 i32) (result i32)
            (call $path (i32.const 3) (i32.const 1) (i32.const 200) (i32.const 4) (local.get 0) (local.get 1) (local.get 2)))
        (func (export "fd") (param i64 i64 i32) (result i32)
            (if (call $open (i32.const 3) (i32.const 1) (i32.const 200) (i32.const 4) (i32.const 0)
                    (i64.const 0x800042) (i64.const 0) (i32.const 0) (i32.const 300))
                (then (return (i32.const -1))))
            (call $fd (i32.load (i32.const 300)) (local.get 0) (local.get 1) (local.get 2))))"#,
    )
    .unwrap();
    let dir = std::env::temp_dir().join(format!("sf-nano-wasi-times-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("data");
    let at = |seconds| UNIX_EPOCH + Duration::from_secs(seconds);
    for func in ["path", "fd"] {
        for flags in [0, ATIM, MTIM, ATIM | MTIM, ATIM_NOW, MTIM_NOW] {
            std::fs::write(&file, "x").unwrap();
            let old = std::fs::FileTimes::new()
                .set_accessed(at(1000))
                .set_modified(at(2000));
            let handle = std::fs::File::options().write(true).open(&file).unwrap();
            handle.set_times(old).unwrap();
            let start = SystemTime::now() - Duration::from_secs(5);
            let context = WasiContextBuilder::new().preopen_dir("/", &dir).build();
            let engine = Engine::new(Config::new()).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &wasi_imports(context)).unwrap();
            let args = [
                Value::I64(3_000_000_000_000),
                Value::I64(4_000_000_000_000),
                Value::I32(flags),
            ];
            let errno = instance.invoke(func, &args).unwrap();
            assert_eq!(errno.as_slice(), &[Value::I32(SUCCESS)], "{func} {flags}");
            let meta = std::fs::metadata(&file).unwrap();
            for (time, set, now, old, new) in [
                (meta.accessed().unwrap(), ATIM, ATIM_NOW, at(1000), at(3000)),
                (meta.modified().unwrap(), MTIM, MTIM_NOW, at(2000), at(4000)),
            ] {
                if flags & now != 0 {
                    assert!(time > start, "{func} {flags}: {time:?}");
                } else {
                    let expected = if flags & set != 0 { new } else { old };
                    assert_eq!(time, expected, "{func} {flags}");
                }
            }
        }
    }
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

/// Run a test of this file again in a process of its own, whose standard
/// descriptor `to` is replaced by `path`. True in that process.
fn with_descriptor(test: &str, to: i32, path: &str) -> bool {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn dup2(from: i32, to: i32) -> i32;
    }
    const CHILD: &str = "SF_NANO_WASI_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let file = std::fs::OpenOptions::new()
            .read(to == 0)
            .write(to != 0)
            .open(path)
            .unwrap();
        assert_eq!(unsafe { dup2(file.as_raw_fd(), to) }, to);
        return true;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .output();
    // An emulator for one process does not run what that process starts, unless
    // the system hands it programs of the other architecture (binfmt_misc).
    const ENOEXEC: i32 = 8;
    if output
        .as_ref()
        .is_err_and(|error| error.raw_os_error() == Some(ENOEXEC))
    {
        println!("{test} not checked: this system cannot start the test program again");
        return false;
    }
    let output = output.unwrap();
    assert_eq!(output.status.code(), Some(CHECKED), "{output:?}");
    false
}

/// How the process that lost a descriptor says that its checks passed.
const CHECKED: i32 = 77;

#[test]
fn a_failed_write_to_standard_output_is_reported() {
    let test = "a_failed_write_to_standard_output_is_reported";
    if with_descriptor(test, 1, "/dev/full") {
        for &tier in Tier::ALL {
            let errno = Guest::new(tier, "/").call("write", &[Value::I32(1)]);
            assert_eq!(errno, i64::from(IO), "{tier:?}");
        }
        std::process::exit(CHECKED);
    }
}

#[test]
fn a_failed_read_of_standard_input_is_not_its_end() {
    // A directory can be opened, but not read.
    let test = "a_failed_read_of_standard_input_is_not_its_end";
    if with_descriptor(test, 0, "/") {
        for &tier in Tier::ALL {
            let errno = Guest::new(tier, "/").call("read", &[Value::I32(0)]);
            assert_eq!(errno, i64::from(IO), "{tier:?}");
        }
        std::process::exit(CHECKED);
    }
}

#[test]
fn standard_input_ends_without_an_error() {
    let test = "standard_input_ends_without_an_error";
    if with_descriptor(test, 0, "/proc/sys/kernel/ostype") {
        // "Linux\n", then the end.
        let mut guest = Guest::new(Tier::ALL[0], "/");
        for count in [6, 0, 0] {
            assert_eq!(guest.call("read", &[Value::I32(0)]), 0);
            assert_eq!(guest.call("count", &[]), count);
        }
        std::process::exit(CHECKED);
    }
}
