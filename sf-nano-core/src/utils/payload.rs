use crate::collections;
use crate::utils::leb128;
use core::fmt;

#[derive(Debug)]
pub(crate) enum PayloadError {
    UnexpectedEndOfInput(&'static str),
    InvalidData(&'static str),
    InvalidLEB128(leb128::ReadError),
    RewindOutOfBounds(&'static str),
}

impl fmt::Display for PayloadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PayloadError::UnexpectedEndOfInput(s) => write!(f, "UnexpectedEndOfInput: {}", s),
            PayloadError::InvalidData(s) => write!(f, "InvalidData: {}", s),
            PayloadError::InvalidLEB128(e) => write!(f, "InvalidLEB128: {}", e),
            PayloadError::RewindOutOfBounds(s) => write!(f, "RewindOutOfBounds: {}", s),
        }
    }
}

impl From<leb128::ReadError> for PayloadError {
    fn from(e: leb128::ReadError) -> Self {
        PayloadError::InvalidLEB128(e)
    }
}

#[derive(Clone)]
pub(crate) struct Payload<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> From<&'a [u8]> for Payload<'a> {
    fn from(data: &'a [u8]) -> Self {
        Payload { data, position: 0 }
    }
}

impl<'a> Payload<'a> {
    pub(crate) fn is_empty(&self) -> bool {
        self.data.len() == self.position
    }

    pub(crate) fn position(&self) -> usize {
        self.position
    }

    /// Out of line, so that the readers stay small where they are expanded.
    #[inline(never)]
    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    fn read_long_leb128<T>(
        &mut self,
        read: fn(&[u8]) -> Result<(T, usize), leb128::ReadError>,
    ) -> Result<T, PayloadError> {
        let (value, consumed) = read(&self.data[self.position..])?;
        self.position += consumed;
        Ok(value)
    }

    /// Consume a LEB128 value of a single byte, as nearly all in real code are.
    #[inline]
    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    fn read_short_leb128(&mut self) -> Option<u8> {
        let byte = *self.data.get(self.position)?;
        if byte & 0x80 != 0 {
            return None;
        }
        self.position += 1;
        Some(byte)
    }

    #[inline(always)]
    pub(crate) fn read_leb128_u32(&mut self) -> Result<u32, PayloadError> {
        if let Some(byte) = self.read_short_leb128() {
            return Ok(u32::from(byte));
        }
        self.read_long_leb128(leb128::read_leb128_u32)
    }

    #[inline(always)]
    pub(crate) fn read_leb128_i32(&mut self) -> Result<i32, PayloadError> {
        if let Some(byte) = self.read_short_leb128() {
            // Bit 6 is the sign.
            return Ok(i32::from((byte << 1) as i8 >> 1));
        }
        self.read_long_leb128(leb128::read_leb128_i32)
    }

    #[inline(always)]
    pub(crate) fn read_leb128_i64(&mut self) -> Result<i64, PayloadError> {
        if let Some(byte) = self.read_short_leb128() {
            // Bit 6 is the sign.
            return Ok(i64::from((byte << 1) as i8 >> 1));
        }
        self.read_long_leb128(leb128::read_leb128_i64)
    }

    #[inline(always)]
    pub(crate) fn read_leb128_u64(&mut self) -> Result<u64, PayloadError> {
        if let Some(byte) = self.read_short_leb128() {
            return Ok(u64::from(byte));
        }
        self.read_long_leb128(leb128::read_leb128_u64)
    }

    #[inline]
    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    pub(crate) fn read_u8(&mut self) -> Result<u8, PayloadError> {
        if self.is_empty() {
            return Err(PayloadError::UnexpectedEndOfInput("read_u8"));
        }
        let byte = self.data[self.position];
        self.position += 1;
        Ok(byte)
    }

    pub(crate) fn peek_u8(&self) -> Result<u8, PayloadError> {
        if self.is_empty() {
            return Err(PayloadError::UnexpectedEndOfInput("peek_u8"));
        }
        Ok(self.data[self.position])
    }

    pub(crate) fn read_f32(&mut self) -> Result<f32, PayloadError> {
        if self.position + 4 > self.data.len() {
            return Err(PayloadError::UnexpectedEndOfInput("read_f32"));
        }
        let bytes = &self.data[self.position..self.position + 4];
        self.position += 4;
        Ok(f32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| PayloadError::InvalidData("read_f32"))?,
        ))
    }

    pub(crate) fn read_f64(&mut self) -> Result<f64, PayloadError> {
        if self.position + 8 > self.data.len() {
            return Err(PayloadError::UnexpectedEndOfInput("read_f64"));
        }
        let bytes = &self.data[self.position..self.position + 8];
        self.position += 8;
        Ok(f64::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| PayloadError::InvalidData("read_f64"))?,
        ))
    }

    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&[u8], PayloadError> {
        if self.position + len > self.data.len() {
            return Err(PayloadError::UnexpectedEndOfInput("read_bytes"));
        }
        let bytes = &self.data[self.position..self.position + len];
        self.position += len;
        Ok(bytes)
    }

    pub(crate) fn read_length_prefixed_utf8(&mut self) -> Result<&str, PayloadError> {
        let len = self.read_leb128_u32()? as usize;
        let bytes = self.read_bytes(len)?;
        core::str::from_utf8(bytes)
            .map_err(|_| PayloadError::InvalidData("read_length_prefixed_utf8"))
    }

    pub(crate) fn rewind(&mut self, len: usize) -> Result<(), PayloadError> {
        if len > self.position {
            return Err(PayloadError::RewindOutOfBounds("rewind"));
        }
        self.position -= len;
        Ok(())
    }

    /// An empty vector for `count` items that are about to be read from here.
    ///
    /// The count comes from the module, and nothing has checked it: 15 bytes
    /// can claim four billion globals. Every item takes a byte at least, so
    /// there is no room for more of them than there are bytes left.
    pub(crate) fn vec_for_items<T>(&self, count: u32) -> collections::Vec<T> {
        let room = self.data.len() - self.position;
        collections::Vec::with_capacity(room.min(count as usize))
    }

    pub(crate) fn remaining_slice(&self) -> &'a [u8] {
        &self.data[self.position..]
    }

    /// Advance after a caller has already proved that `len` bytes remain.
    ///
    /// The interpreter predecoder probes a borrowed suffix before committing
    /// a common-op fast decode. Keeping the proof on the probe lets the commit
    /// be one cursor update rather than decoding the immediates a second time.
    #[cfg(sf_interp)]
    #[inline]
    pub(crate) fn advance_known_valid(&mut self, len: usize) {
        debug_assert!(len <= self.data.len() - self.position);
        self.position += len;
    }

    pub(crate) fn advance_and_split_at(&mut self, len: usize) -> Result<&'a [u8], PayloadError> {
        if self.position + len > self.data.len() {
            return Err(PayloadError::UnexpectedEndOfInput("advance_and_split_at"));
        }
        let slice = &self.data[self.position..self.position + len];
        self.position += len;
        Ok(slice)
    }
}

#[cfg(test)]
mod tests {
    use super::{leb128, Payload};

    #[test]
    fn single_byte_leb128_values_match_the_general_reader() {
        for byte in 0..=0x7f_u8 {
            let data = [byte, 0xff];
            let read = || Payload::from(&data[..]);
            macro_rules! check {
                ($($reader:ident),*) => {$(
                    let mut payload = read();
                    let value = payload.$reader().unwrap();
                    assert_eq!((value, payload.position()), leb128::$reader(&data).unwrap());
                )*};
            }
            check!(
                read_leb128_u32,
                read_leb128_u64,
                read_leb128_i32,
                read_leb128_i64
            );
        }
        assert!(Payload::from(&[][..]).read_leb128_u32().is_err());
        assert!(Payload::from(&[0x80][..]).read_leb128_i64().is_err());
    }
}
