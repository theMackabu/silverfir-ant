//! A WASI program stays in the folder it was given, whatever links are in there.
#![cfg(all(feature = "wasi", unix))]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use sf_nano_core::wasi::{wasi_imports, WasiContextBuilder};
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const SUCCESS: i32 = 0;
const BUSY: i32 = 10;
const EXIST: i32 = 20;
const INVAL: i32 = 28;
const ISDIR: i32 = 31;
const LOOP: i32 = 32;
const NOENT: i32 = 44;
const NOTCAPABLE: i32 = 76;

const CREATE: i32 = 1;
const DIRECTORY: i32 = 2;
const EXCLUSIVE: i32 = 4;

/// The preopened folder.
const TOP: i32 = 3;

/// `inside` is what the guest gets, `outside` is next to it.
struct Folders(PathBuf);

impl Folders {
    fn new(name: &str) -> Self {
        let top = std::env::temp_dir().join(format!("sf-nano-{name}-{}", std::process::id()));
        let folders = Folders(top);
        fs::create_dir_all(folders.inside().join("folder/deep")).unwrap();
        fs::create_dir_all(folders.outside().join("empty")).unwrap();
        fs::write(folders.outside().join("file"), "outside").unwrap();
        symlink("file", folders.outside().join("link")).unwrap();
        fs::write(folders.inside().join("folder/file"), "inside").unwrap();
        folders
    }

    fn inside(&self) -> PathBuf {
        self.0.join("inside")
    }

    fn outside(&self) -> PathBuf {
        self.0.join("outside")
    }
}

impl Drop for Folders {
    fn drop(&mut self) {
        // Best effort: a failure here must not hide the one of the test.
        fs::remove_dir_all(&self.0).ok();
    }
}

struct Guest(Instance);

impl Guest {
    fn new(tier: Tier, dir: &Path) -> Self {
        Self::with_context(tier, WasiContextBuilder::new().preopen_dir("/", dir))
    }

    fn with_context(tier: Tier, context: WasiContextBuilder) -> Self {
        let imports = [
            ("path_open", "i32 i32 i32 i32 i32 i64 i64 i32 i32"),
            ("path_create_directory", "i32 i32 i32"),
            ("path_filestat_get", "i32 i32 i32 i32 i32"),
            ("path_filestat_set_times", "i32 i32 i32 i32 i64 i64 i32"),
            ("path_readlink", "i32 i32 i32 i32 i32 i32"),
            ("path_remove_directory", "i32 i32 i32"),
            ("path_unlink_file", "i32 i32 i32"),
            ("path_rename", "i32 i32 i32 i32 i32 i32"),
            ("path_link", "i32 i32 i32 i32 i32 i32 i32"),
            ("path_symlink", "i32 i32 i32 i32 i32"),
            ("fd_readdir", "i32 i32 i32 i64 i32"),
            ("fd_filestat_get", "i32 i32"),
        ];
        let mut wat = String::from("(module\n");
        for (name, params) in imports {
            wat += &format!(
                "(import \"wasi_snapshot_preview1\" \"{name}\" (func ${name} (param {params}) (result i32)))\n"
            );
        }
        for (name, _) in imports {
            wat += &format!("(export \"{name}\" (func ${name}))\n");
        }
        wat += r#"(memory (export "memory") 1)
            (func (export "poke") (param i32 i32) (i32.store8 (local.get 0) (local.get 1)))
            (func (export "opened") (result i32) (i32.load (i32.const 0))))"#;
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let wasm = wat::parse_str(wat).unwrap();
        Guest(Instance::new(&engine, &wasm, &wasi_imports(context.build())).unwrap())
    }

    fn call(&mut self, name: &str, args: &[Value]) -> i32 {
        match self.0.invoke(name, args).unwrap().as_slice() {
            [Value::I32(value)] => *value,
            [] => SUCCESS,
            other => panic!("unexpected result of {name}: {other:?}"),
        }
    }

    /// Puts `text` into the memory and gives its address and length.
    fn text(&mut self, at: i32, text: &str) -> [Value; 2] {
        for (address, byte) in (at..).zip(text.bytes()) {
            self.call("poke", &[Value::I32(address), Value::I32(byte.into())]);
        }
        [Value::I32(at), Value::I32(text.len() as i32)]
    }

    /// Calls a function that takes one path, with the arguments around it.
    fn with_path(&mut self, name: &str, path: &str, before: &[i32], after: &[Value]) -> i32 {
        let mut args: Vec<Value> = before.iter().copied().map(Value::I32).collect();
        args.extend(self.text(1000, path));
        args.extend(after.iter().cloned());
        self.call(name, &args)
    }

    fn open_in(&mut self, dir: i32, path: &str, follow: bool, flags: i32, rights: i64) -> i32 {
        let after = [
            Value::I32(flags),
            Value::I64(rights),
            Value::I64(0),
            Value::I32(0),
            Value::I32(0),
        ];
        self.with_path("path_open", path, &[dir, i32::from(follow)], &after)
    }

    fn open(&mut self, path: &str, flags: i32) -> i32 {
        // fd_read, fd_write
        self.open_in(TOP, path, true, flags, 1 << 1 | 1 << 6)
    }

    fn open_folder(&mut self, path: &str) -> i32 {
        self.open_in(TOP, path, true, DIRECTORY, 0)
    }

    fn with_two(&mut self, name: &str, old: &str, new: &str) -> i32 {
        let old = self.text(1000, old);
        let new = self.text(3000, new);
        let mut args = vec![Value::I32(TOP)];
        if name == "path_link" {
            args.push(Value::I32(0));
        }
        args.extend(old);
        args.push(Value::I32(TOP));
        args.extend(new);
        self.call(name, &args)
    }

    fn symlink(&mut self, target: &str, path: &str) -> i32 {
        let mut args = self.text(1000, target).to_vec();
        args.push(Value::I32(TOP));
        args.extend(self.text(3000, path));
        self.call("path_symlink", &args)
    }

    fn stat(&mut self, path: &str, follow: bool) -> i32 {
        let before = [TOP, i32::from(follow)];
        self.with_path("path_filestat_get", path, &before, &[Value::I32(100)])
    }

    fn set_times(&mut self, path: &str, follow: bool) -> i32 {
        // Both times, one second after 1970.
        let after = [
            Value::I64(1_000_000_000),
            Value::I64(1_000_000_000),
            Value::I32(1 | 4),
        ];
        let before = [TOP, i32::from(follow)];
        self.with_path("path_filestat_set_times", path, &before, &after)
    }

    fn read_link(&mut self, path: &str) -> i32 {
        let after = [Value::I32(5000), Value::I32(100), Value::I32(4)];
        self.with_path("path_readlink", path, &[TOP], &after)
    }

    fn read_folder(&mut self, fd: i32) -> i32 {
        let args = [fd, 5000, 1000].map(Value::I32);
        let rest = [Value::I64(0), Value::I32(4)];
        self.call("fd_readdir", &[args.as_slice(), &rest].concat())
    }
}

/// Everything in a folder: names, contents, link targets and times of change.
fn snapshot(dir: &Path) -> Vec<String> {
    let mut all = Vec::new();
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let meta = fs::symlink_metadata(&path).unwrap();
        let content = match meta.file_type() {
            kind if kind.is_dir() => snapshot(&path).join("\n"),
            kind if kind.is_symlink() => format!("{:?}", fs::read_link(&path).unwrap()),
            _ => fs::read_to_string(&path).unwrap(),
        };
        all.push(format!("{path:?} {:?} {content}", meta.modified().unwrap()));
    }
    all.sort();
    all
}

#[test]
fn no_operation_leaves_the_folder_through_a_link() {
    let folders = Folders::new("links-out");
    let inside = folders.inside();
    symlink("../outside", inside.join("made_by_host")).unwrap();
    symlink(folders.outside(), inside.join("absolute")).unwrap();
    symlink("../../outside", inside.join("folder/below")).unwrap();
    for &tier in Tier::ALL {
        let mut guest = Guest::new(tier, &inside);
        assert_eq!(guest.symlink("../outside", "made_by_guest"), SUCCESS);
        assert_eq!(guest.symlink("folder/below", "chain"), SUCCESS);
        assert_eq!(guest.symlink("folder/../../outside", "detour"), SUCCESS);
        let before = snapshot(&folders.outside());

        let links = [
            "made_by_host",
            "absolute",
            "folder/below",
            "folder/deep/../below",
            "made_by_guest",
            "chain",
            "detour",
        ];
        for link in links {
            let file = &format!("{link}/file");
            let new = &format!("{link}/new");
            let empty = &format!("{link}/empty");
            let results = [
                ("open a file", guest.open(file, 0)),
                ("create a file", guest.open(new, CREATE)),
                ("create a new file", guest.open(new, CREATE | EXCLUSIVE)),
                ("open the folder", guest.open_folder(link)),
                ("open a folder", guest.open_folder(empty)),
                ("stat", guest.stat(file, true)),
                ("stat without following", guest.stat(file, false)),
                ("stat the folder", guest.stat(link, true)),
                ("set times", guest.set_times(file, true)),
                ("set times without following", guest.set_times(file, false)),
                ("set times of the folder", guest.set_times(link, true)),
                ("read a link", guest.read_link(&format!("{link}/link"))),
                (
                    "create a folder",
                    guest.with_path("path_create_directory", new, &[TOP], &[]),
                ),
                (
                    "remove a folder",
                    guest.with_path("path_remove_directory", empty, &[TOP], &[]),
                ),
                (
                    "remove a file",
                    guest.with_path("path_unlink_file", file, &[TOP], &[]),
                ),
                (
                    "move out",
                    guest.with_two("path_rename", "folder/file", new),
                ),
                ("move in", guest.with_two("path_rename", file, "stolen")),
                ("link out", guest.with_two("path_link", "folder/file", new)),
                ("link in", guest.with_two("path_link", file, "stolen")),
                ("create a link", guest.symlink("file", new)),
            ];
            for (what, errno) in results {
                assert_eq!(errno, NOTCAPABLE, "{tier:?}: {what} through {link}");
            }
        }

        // The last part is the link, and leads to a file or to nothing.
        for target in ["../outside/file", "../outside/new"] {
            assert_eq!(guest.symlink(target, "last"), SUCCESS);
            assert_eq!(guest.open("last", 0), NOTCAPABLE, "{tier:?} {target}");
            assert_eq!(guest.open("last", CREATE), NOTCAPABLE, "{tier:?} {target}");
            assert_eq!(guest.open("last", CREATE | EXCLUSIVE), EXIST, "{tier:?}");
            assert_eq!(guest.stat("last", true), NOTCAPABLE, "{tier:?} {target}");
            // The link itself is in the folder.
            assert_eq!(guest.stat("last", false), SUCCESS, "{tier:?} {target}");
            let removed = guest.with_path("path_unlink_file", "last", &[TOP], &[]);
            assert_eq!(removed, SUCCESS, "{tier:?} {target}");
        }

        assert_eq!(snapshot(&folders.outside()), before, "{tier:?}");
        for link in ["made_by_guest", "chain", "detour"] {
            let removed = guest.with_path("path_unlink_file", link, &[TOP], &[]);
            assert_eq!(removed, SUCCESS, "{tier:?} {link}");
        }
    }
}

#[test]
fn links_that_stay_in_the_folder_are_followed() {
    let folders = Folders::new("links-in");
    for &tier in Tier::ALL {
        let mut guest = Guest::new(tier, &folders.inside());
        for (target, path) in [
            ("folder", "to_folder"),
            ("../file", "folder/deep/to_file"),
            ("to_folder/deep/to_file", "chain"),
            ("folder/new", "to_new"),
            ("round", "round"),
        ] {
            assert_eq!(guest.symlink(target, path), SUCCESS, "{tier:?} {path}");
        }
        for path in [
            "to_folder/file",
            "folder/deep/to_file",
            "chain",
            "to_folder/deep/../file",
        ] {
            assert_eq!(guest.open(path, 0), SUCCESS, "{tier:?} {path}");
            assert_eq!(guest.stat(path, true), SUCCESS, "{tier:?} {path}");
            assert_eq!(guest.set_times(path, true), SUCCESS, "{tier:?} {path}");
        }
        let changed = fs::metadata(folders.inside().join("folder/file")).unwrap();
        let after_1970 = changed
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH);
        assert_eq!(after_1970.unwrap().as_secs(), 1, "{tier:?}");

        assert_eq!(guest.open("to_new", CREATE | EXCLUSIVE), EXIST, "{tier:?}");
        assert_eq!(guest.open("to_new", CREATE), SUCCESS, "{tier:?}");
        assert!(folders.inside().join("folder/new").is_file(), "{tier:?}");
        assert_eq!(guest.open_in(TOP, "chain", false, 0, 1 << 1), LOOP);
        assert_eq!(guest.open("round", 0), LOOP, "{tier:?}");
        assert_eq!(guest.open_folder("to_folder"), SUCCESS, "{tier:?}");
        let fd = guest.call("opened", &[]);
        assert_eq!(guest.read_folder(fd), SUCCESS, "{tier:?}");
        assert_eq!(guest.open_in(fd, "file", true, 0, 0), SUCCESS, "{tier:?}");
        assert_eq!(guest.open_in(fd, "../folder", true, 0, 0), NOTCAPABLE);

        for path in [
            "to_folder",
            "folder/deep/to_file",
            "chain",
            "to_new",
            "round",
            "folder/new",
        ] {
            let removed = guest.with_path("path_unlink_file", path, &[TOP], &[]);
            assert_eq!(removed, SUCCESS, "{tier:?} {path}");
        }
    }
}

#[test]
fn an_open_folder_does_not_become_the_target_of_a_link_in_its_place() {
    let folders = Folders::new("links-swap");
    for &tier in Tier::ALL {
        for swapped in ["folder", "folder/deep"] {
            let mut guest = Guest::new(tier, &folders.inside());
            assert_eq!(guest.open_folder("folder/deep"), SUCCESS, "{tier:?}");
            let fd = guest.call("opened", &[]);
            assert_eq!(guest.read_folder(fd), SUCCESS, "{tier:?}");

            let before = snapshot(&folders.outside());
            assert_eq!(guest.with_two("path_rename", swapped, "away"), SUCCESS);
            let target = "../".repeat(swapped.split('/').count()) + "outside";
            assert_eq!(guest.symlink(&target, swapped), SUCCESS);
            fs::create_dir_all(folders.outside().join("deep")).unwrap();
            let stat = [Value::I32(fd), Value::I32(100)];
            let results = [
                guest.read_folder(fd),
                guest.call("fd_filestat_get", &stat),
                guest.open_in(fd, "file", true, 0, 0),
                guest.open_in(fd, "new", true, CREATE, 1 << 6),
            ];
            assert_eq!(results, [NOTCAPABLE; 4], "{tier:?} {swapped}");
            fs::remove_dir(folders.outside().join("deep")).unwrap();
            assert_eq!(snapshot(&folders.outside()), before, "{tier:?} {swapped}");

            let removed = guest.with_path("path_unlink_file", swapped, &[TOP], &[]);
            assert_eq!(removed, SUCCESS, "{tier:?} {swapped}");
            assert_eq!(guest.with_two("path_rename", "away", swapped), SUCCESS);
        }
    }
}

#[test]
fn the_folder_itself_cannot_be_replaced() {
    let folders = Folders::new("links-itself");
    let given = folders.inside().join("folder/deep");
    // The host may name the folder by a link.
    symlink("inside/folder/deep", folders.0.join("given")).unwrap();
    for &tier in Tier::ALL {
        for dir in [given.clone(), folders.0.join("given")] {
            let mut guest = Guest::new(tier, &dir);
            for path in [".", "", "./", "x/.."] {
                let one = |guest: &mut Guest, name| guest.with_path(name, path, &[TOP], &[]);
                assert_eq!(one(&mut guest, "path_create_directory"), EXIST, "{path:?}");
                assert_eq!(one(&mut guest, "path_remove_directory"), INVAL, "{path:?}");
                assert_eq!(one(&mut guest, "path_unlink_file"), ISDIR, "{path:?}");
                assert_eq!(guest.with_two("path_rename", path, "x"), BUSY, "{path:?}");
                assert_eq!(guest.open_folder(path), SUCCESS, "{tier:?} {path:?}");
            }
            assert_eq!(guest.symlink("../../../outside", "."), EXIST, "{tier:?}");
            assert_eq!(guest.open("new", CREATE), SUCCESS, "{tier:?}");
            assert_eq!(guest.with_two("path_rename", "new", "."), BUSY, "{tier:?}");
            assert!(given.join("new").is_file(), "{tier:?}");
        }
    }
}

#[test]
fn one_folder_does_not_change_where_another_leads() {
    let folders = Folders::new("links-two");
    let inner = folders.inside().join("folder/deep");
    for &tier in Tier::ALL {
        for (replaced, target) in [("folder/deep", "../../outside"), ("folder", "../outside")] {
            let context = WasiContextBuilder::new()
                .preopen_dir("/", folders.inside())
                .preopen_dir("/inner", &inner);
            let mut guest = Guest::with_context(tier, context);
            fs::create_dir_all(folders.outside().join("deep")).unwrap();
            assert_eq!(guest.with_two("path_rename", replaced, "away"), SUCCESS);
            assert_eq!(guest.symlink(target, replaced), SUCCESS);
            let stat = [Value::I32(TOP + 1), Value::I32(100)];
            let results = [
                guest.open_in(TOP + 1, "file", true, 0, 0),
                guest.open_in(TOP + 1, ".", true, DIRECTORY, 0),
                guest.read_folder(TOP + 1),
                guest.call("fd_filestat_get", &stat),
            ];
            assert_eq!(results, [NOTCAPABLE; 4], "{tier:?} {replaced}");
            let removed = guest.with_path("path_unlink_file", replaced, &[TOP], &[]);
            assert_eq!(removed, SUCCESS, "{tier:?} {replaced}");
            assert_eq!(guest.with_two("path_rename", "away", replaced), SUCCESS);
        }
    }
}

#[test]
fn a_folder_that_did_not_exist_stays_empty_for_the_guest() {
    let folders = Folders::new("links-missing");
    for &tier in Tier::ALL {
        let missing = folders.inside().join("later");
        let mut guest = Guest::new(tier, &missing);
        symlink("../outside", &missing).unwrap();
        assert_eq!(guest.open("file", 0), NOENT, "{tier:?}");
        assert_eq!(guest.open("new", CREATE), NOENT, "{tier:?}");
        assert_eq!(guest.read_folder(TOP), NOENT, "{tier:?}");
        fs::remove_file(&missing).unwrap();
    }
}
