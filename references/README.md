# Reference documents

Local copies live in `references/` (everything there except this README is ignored by Git; most files in `references/cache/`). Read the local file first.

| File | Document | Used for |
|---|---|---|
| `PPC_Vers202_Book1_public.pdf` | IBM PowerPC Architecture Book I, v2.02 (2005) | user instruction set |
| `ALTIVECPEM.pdf` | Freescale AltiVec Technology Programming Environments Manual, Rev. 3 (2006) | VMX |
| `binutils-2007-vmx128-patch.eml` | S. Biallas, "[PATCH] Support VMX128 Instruction for PowerPC", binutils list, 2007-03-08 | VMX128 encodings and operand fields |
| `amd/R600_ISA.pdf`, `amd/isa.txt` | AMD R600-Family Instruction Set Architecture (and its text extract) | shader microcode fields shared with Xenos |
| `amd/R6xx_3D_Registers.pdf`, `amd/regs.txt` | AMD R6xx 3D Registers (and its text extract) | GPU register fields shared with Xenos |
| `xkelib/` | xkelib (jogolden/testdev): Xbox 360 kernel headers for homebrew | layouts of KPCR, KTHREAD, MM_STATISTICS, kernel signatures |

Still to fetch: PowerPC Book II and Book III v2.02 (cache, sync, MSR rows are currently cited from
memory of those books and confirmed by their use in game code), Cell Broadband Engine Programming
Handbook (lvlx/lvrx family).

Export names (ordinal → name) of xboxkrnl.exe and xam.xex: `namegen.cpp` of emoose/idaxex
(BSD-3-Clause), names only, approved by the user 2026-10-25; copied into
`core/crates/system/src/hle/names/`.
