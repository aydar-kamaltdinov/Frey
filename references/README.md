# Reference documents

Local copies live in `references/cache/` (ignored by Git). Read the cached file first.

| File | Document | Used for |
|---|---|---|
| `PPC_Vers202_Book1_public.pdf` | IBM PowerPC Architecture Book I, v2.02 (2005) | user instruction set |
| `ALTIVECPEM.pdf` | Freescale AltiVec Technology Programming Environments Manual, Rev. 3 (2006) | VMX |
| `binutils-2007-vmx128-patch.eml` | S. Biallas, "[PATCH] Support VMX128 Instruction for PowerPC", binutils list, 2007-03-08 | VMX128 encodings and operand fields |

Still to fetch: PowerPC Book II and Book III v2.02 (cache, sync, MSR rows are currently cited from
memory of those books and confirmed by their use in game code), Cell Broadband Engine Programming
Handbook (lvlx/lvrx family).
| `xkelib/` | xkelib (jogolden/testdev): Xbox 360 kernel headers for homebrew | layouts of KPCR, KTHREAD, MM_STATISTICS, kernel signatures |

Export names (ordinal → name) of xboxkrnl.exe and xam.xex: `namegen.cpp` of emoose/idaxex
(BSD-3-Clause), names only, approved by the user 2026-10-25; copied into
`core/crates/system/src/hle/names/`.
