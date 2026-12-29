# Reference documents

Read local copies in `references/cache/` first. Git ignores everything under
`references/` except this README. The cache can be a symlink to a shared private directory.

| File | Document | Used for |
|---|---|---|
| `PPC_Vers202_Book1_public.pdf` | IBM PowerPC User Instruction Set Architecture, Book I, v2.02 (2005) | user instruction set |
| `PPC_Vers202_Book2_public.pdf` | IBM [PowerPC Virtual Environment Architecture, Book II, v2.02](https://powerpc.dev/general/PPC_Vers202_Book2_public.pdf) (2005) | shared storage, reservations, cache operations and memory barriers |
| `PPC_Vers202_Book3_public.pdf` | IBM [PowerPC Operating Environment Architecture, Book III, v2.02](https://powerpc.dev/general/PPC_Vers202_Book3_public.pdf) (2005) | MSR, address translation, interrupts and privileged synchronization |
| `ALTIVECPEM.pdf` | Freescale AltiVec Technology Programming Environments Manual, Rev. 3 (2006) | VMX |
| `binutils-2007-vmx128-patch.eml` | S. Biallas, "[PATCH] Support VMX128 Instruction for PowerPC", binutils list, 2007-03-08 | VMX128 encodings and operand fields |
| `amd/R600_ISA.pdf`, `amd/isa.txt` | AMD R600-Family Instruction Set Architecture (and its text extract) | shader microcode fields shared with Xenos |
| `amd/R6xx_3D_Registers.pdf`, `amd/regs.txt` | AMD R6xx 3D Registers (and its text extract) | GPU register fields shared with Xenos |
| `xkelib/` | xkelib (jogolden/testdev): Xbox 360 kernel headers for homebrew | layouts of KPCR, KTHREAD, MM_STATISTICS, kernel signatures |

## PowerPC reading guide

All three title pages give version 2.02, January 28, 2005. The links for Books II
and III point to the public copies used for the local cache. Page references below
use the printed page number followed by the one-based PDF page number.

| Subject | Book and section | Printed pages | PDF pages |
|---|---|---|---|
| Effective addresses that alias the same storage location | II §1.7 | 7 | 15 |
| Reservation size, loss, restored values and forward progress | II §§1.7.3.1–1.7.3.2 | 10–11 | 18–19 |
| `isync` | II §3.3.1 | 22 | 30 |
| `lwarx`, `ldarx`, `stwcx.`, `stdcx.` and real-address matching | II §3.3.2 | 23–25 | 31–33 |
| `sync` (L = 0), `lwsync` (L = 1) and `eieio` | II §3.3.3 | 26–28 | 34–36 |
| Machine State Register | III §2.2.3 | 10–11 | 18–19 |
| Effective to real address translation | III §4.3 | 32 | 40 |
| `ptesync` (L = 2) | III §4.11.2 | 47 | 55 |

Book II defines an aligned reservation granule in real storage. Its size is an
implementation-dependent power of two of at least 16 bytes. For coherent storage,
another processor's store anywhere in that granule invalidates the reservation
even if it writes the same value through a different effective address. A
conditional store checks the specific real address. Xenon's exact reservation
granule size remains unverified.

## Other sources

- [ZArchive](https://github.com/Exzap/ZArchive), [on-disk fields](https://github.com/Exzap/ZArchive/blob/master/include/zarchive/zarchivecommon.h)
  and [writer](https://github.com/Exzap/ZArchive/blob/master/src/zarchivewriter.cpp).
  The reader uses the v1 footer, 48-bit file extents, variable-length names and
  independent 64 KiB Zstandard or uncompressed blocks. Metadata and block
  ranges are checked without hashing the entire archive on library scans.

The Cell Broadband Engine Programming Handbook for the `lvlx`/`lvrx` family
is still missing from the cache.

The ordinal-to-name tables for xboxkrnl.exe and xam.xex in
`core/crates/system/src/hle/names/` contain only the export names from
`namegen.cpp` in emoose/idaxex (BSD-3-Clause).
