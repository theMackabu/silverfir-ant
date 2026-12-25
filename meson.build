project('silverfir-ant', version: '0.7.0')

silverfir_source_dir = meson.current_source_dir() / 'sf-nano-core'
silverfir_inputs = files(
  'sf-nano-core/Cargo.toml',
  'sf-nano-core/src/config.rs',
  'sf-nano-core/src/host.rs',
  'sf-nano-core/src/lib.rs',
  'sf-nano-core/src/module/mod.rs',
  'sf-nano-core/src/module/parser.rs',
  'sf-nano-core/src/module/type_context.rs',
  'sf-nano-core/src/value.rs',
  'sf-nano-core/src/vm/entities.rs',
  'sf-nano-core/src/vm/imports.rs',
  'sf-nano-core/src/vm/instance.rs',
  'sf-nano-core/src/vm/jit/arch/arm64/backend.rs',
  'sf-nano-core/src/vm/jit/arch/arm64/control.rs',
  'sf-nano-core/src/vm/jit/arch/arm64/inst.rs',
  'sf-nano-core/src/vm/jit/arch/arm64/preserved.rs',
  'sf-nano-core/src/vm/jit/arch/arm64/simd.rs',
  'sf-nano-core/src/vm/jit/arch/common/eval.rs',
  'sf-nano-core/src/vm/jit/arch/common/text_emitter.rs',
  'sf-nano-core/src/vm/jit/arch/mod.rs',
  'sf-nano-core/src/vm/jit/build.rs',
  'sf-nano-core/src/vm/jit/code_cache.rs',
  'sf-nano-core/src/vm/jit/entities.rs',
  'sf-nano-core/src/vm/jit/gc_heap.rs',
  'sf-nano-core/src/vm/jit/instance.rs',
  'sf-nano-core/src/vm/jit/instantiate.rs',
  'sf-nano-core/src/vm/jit/machine/lower_call.rs',
  'sf-nano-core/src/vm/jit/machine/lower_context.rs',
  'sf-nano-core/src/vm/jit/mod.rs',
  'sf-nano-core/src/vm/jit/sha256.rs',
  'sf-nano-core/src/vm/jit/runtime/code.rs',
  'sf-nano-core/src/vm/jit/runtime/common.rs',
  'sf-nano-core/src/vm/jit/runtime/context.rs',
  'sf-nano-core/src/vm/jit/runtime/mod.rs',
  'sf-nano-core/src/vm/jit/runtime/native_eval.rs',
  'sf-nano-core/src/vm/jit/runtime/preserved/entry.rs',
  'sf-nano-core/src/vm/jit/runtime/preserved/ops.rs',
  'sf-nano-core/src/vm/jit/runtime/runtime_call/abi.rs',
  'sf-nano-core/src/vm/jit/runtime/runtime_call/entry.rs',
  'sf-nano-core/src/vm/jit/runtime/trap_signal.rs',
  'sf-nano-core/src/vm/link.rs',
  'sf-nano-core/src/wasi/preview1.rs',
  'tools/tracked-alloc/Cargo.toml',
)
if import('fs').exists('.git/HEAD')
  silverfir_inputs += files('.git/HEAD')
endif
silverfir_version = meson.project_version()
# The crate builds with its interpreter alone.
silverfir_interpreter = true
