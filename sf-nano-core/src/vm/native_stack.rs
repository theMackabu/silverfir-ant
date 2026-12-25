//! How much of the running thread's own stack is left.
//!
//! Both engines spend native stack on every call that enters a guest, and the
//! JIT on every call inside one too, while guests are only charged for their
//! wasm stack. Each engine asks here when a guest is entered and refuses to
//! go deeper before the thread's stack ends.

/// Bytes from here to the end of this thread's stack.
///
/// `None` where that cannot be known: in builds without std, which have no
/// place to remember the answer, on hosts without an operating system, and
/// when the caller runs on a stack of its own, such as a fiber's, instead of
/// the one the system gave the thread.
#[cfg(all(sf_has_std, not(sf_os_none)))]
#[inline]
pub(crate) fn remaining() -> Option<usize> {
    std::thread_local! {
        /// This thread's stack, or an empty range before the first question.
        static BOUNDS: core::cell::Cell<(usize, usize)> = const { core::cell::Cell::new((0, 0)) };
    }
    let marker = 0u8;
    let here = &raw const marker as usize;
    let (mut low, mut high) = BOUNDS.get();
    if high == 0 {
        (low, high) = bounds()?;
        BOUNDS.set((low, high));
    }
    (low..high).contains(&here).then(|| here - low)
}

#[cfg(not(all(sf_has_std, not(sf_os_none))))]
#[inline]
pub(crate) fn remaining() -> Option<usize> {
    None
}

/// The lowest address of this thread's stack and the one behind its highest.
#[cfg(all(sf_has_std, sf_os_linux))]
#[cold]
fn bounds() -> Option<(usize, usize)> {
    /// At least as large and as aligned as `pthread_attr_t` of any libc.
    #[repr(C, align(16))]
    struct Attributes([u8; 128]);
    unsafe extern "C" {
        fn pthread_self() -> usize;
        fn pthread_getattr_np(thread: usize, attributes: *mut Attributes) -> i32;
        fn pthread_attr_getstack(
            attributes: *const Attributes,
            low: *mut usize,
            size: *mut usize,
        ) -> i32;
        fn pthread_attr_destroy(attributes: *mut Attributes) -> i32;
    }
    let mut attributes = Attributes([0; 128]);
    let (mut low, mut size) = (0, 0);
    // Safety: the attributes are initialized by the first call that succeeds,
    // read only then, and destroyed once.
    unsafe {
        if pthread_getattr_np(pthread_self(), &mut attributes) != 0 {
            return None;
        }
        let status = pthread_attr_getstack(&attributes, &mut low, &mut size);
        pthread_attr_destroy(&mut attributes);
        (status == 0).then_some((low, low + size))
    }
}

#[cfg(all(sf_has_std, sf_os_macos))]
#[cold]
fn bounds() -> Option<(usize, usize)> {
    unsafe extern "C" {
        fn pthread_self() -> usize;
        fn pthread_get_stackaddr_np(thread: usize) -> usize;
        fn pthread_get_stacksize_np(thread: usize) -> usize;
    }
    // Safety: both only read what the system knows about this thread.
    let (high, size) = unsafe {
        let thread = pthread_self();
        (
            pthread_get_stackaddr_np(thread),
            pthread_get_stacksize_np(thread),
        )
    };
    Some((high.checked_sub(size)?, high))
}

#[cfg(all(sf_has_std, sf_os_windows))]
#[cold]
fn bounds() -> Option<(usize, usize)> {
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
    }
    let (mut low, mut high) = (0, 0);
    // Safety: writes both words and nothing else.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    Some((low, high))
}
