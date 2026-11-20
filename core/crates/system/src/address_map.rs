//! Hash maps keyed by guest addresses, looked up on every system call: the shared fast hasher
//! (`frey_gpu::fast_hash`), not SipHash — keys come from the title, not from an attacker. It
//! replaced this file's own multiplicative hasher, which took u64 keys byte by byte.

pub type AddressMap<V> = frey_gpu::fast_hash::FastMap<u32, V>;
