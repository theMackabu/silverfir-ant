//! Charging compiled calls for the host stack they use.
//!
//! Compiled code checks the wasm stack on every call and the host stack never.
//! Both grow together, so it is enough to know how fast: if the wasm stack a
//! guest is given ends before the host stack can, the existing check covers
//! both, and calls cost nothing extra.

/// The most host stack that compiled calls use for each byte of wasm stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct HostStackRatio(u32);

impl HostStackRatio {
    const ONE: u32 = 1 << 8;
    /// Code that makes no compiled calls.
    pub(crate) const NO_CALLS: Self = Self(0);
    /// Code of which nothing is known: no wasm stack is safe to use.
    pub(crate) const UNKNOWN: Self = Self(u32::MAX);

    /// For a call that starts its callee's frame `wasm_bytes` after the
    /// caller's and leaves `host_bytes` more on the host stack.
    pub(crate) fn of_call(host_bytes: u32, wasm_bytes: u32) -> Self {
        let scaled = host_bytes.checked_mul(Self::ONE);
        match scaled.filter(|_| wasm_bytes != 0) {
            Some(scaled) => Self(scaled.div_ceil(wasm_bytes)),
            None => Self::UNKNOWN,
        }
    }

    pub(crate) const fn to_bits(self) -> u32 {
        self.0
    }

    pub(crate) const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    /// The host stack that calls may need while they use `wasm_bytes`.
    pub(crate) fn host_bytes_for(self, wasm_bytes: usize) -> usize {
        let scaled = (wasm_bytes as u64).saturating_mul(u64::from(self.0));
        usize::try_from(scaled.div_ceil(u64::from(Self::ONE))).unwrap_or(usize::MAX)
    }

    /// The wasm stack that calls may use while they have `host_bytes`.
    pub(crate) fn wasm_bytes_for(self, host_bytes: usize) -> usize {
        let scaled = host_bytes as u64 * u64::from(Self::ONE);
        match self {
            Self::NO_CALLS => usize::MAX,
            Self::UNKNOWN => 0,
            Self(ratio) => usize::try_from(scaled / u64::from(ratio)).unwrap_or(usize::MAX),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::HostStackRatio;

    #[test]
    fn granted_wasm_stack_never_outgrows_the_host_stack() {
        for (host, wasm) in [(16, 24), (32, 40), (160, 96), (192, 112), (8, 4096)] {
            let ratio = HostStackRatio::of_call(host, wasm);
            for bytes in [1usize, 100, 65_536, 8 << 20] {
                let calls = ratio.wasm_bytes_for(bytes) / wasm as usize;
                assert!(calls * host as usize <= bytes, "{host} {wasm} {bytes}");
                let calls = bytes / wasm as usize;
                let needed = ratio.host_bytes_for(bytes);
                assert!(calls * host as usize <= needed, "{host} {wasm} {bytes}");
            }
        }
    }

    #[test]
    fn nothing_is_granted_without_a_known_ratio() {
        let unknown = HostStackRatio::of_call(16, 0);
        assert_eq!(unknown, HostStackRatio::UNKNOWN);
        assert_eq!(unknown.wasm_bytes_for(8 << 20), 0);
        assert!(unknown.host_bytes_for(4096) > 8 << 20);
    }
}
