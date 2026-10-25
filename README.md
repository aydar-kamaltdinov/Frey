# Frey

An experimental Xbox 360 emulator, written from scratch, Android first.

Frey does not include or download games, keys or system software. Use dumps of your own discs.
No code from other Xbox 360 emulators is used; formats and the instruction set come from public
documents (see `references/README.md`).

## Status

- Game dumps: extracted folders, disc images (GDFX), Games on Demand (SVOD) and STFS packages
  (XBLA) are read as one file tree; XEX2 executables are decrypted and decompressed; library
  metadata (title, icon) comes from package headers and XDBF resources.
- CPU: instruction table (PowerPC 64, VMX, VMX128), decoder, disassembler and a coverage report.
- No emulation yet.

## Tools

```
cd core
cargo run --release -p frey-cli --bin frey-inspect -- <dump>            # format, title, files, imports
cargo run --release -p frey-cli --bin frey-inspect -- --scan <dir>      # every game under a directory
cargo run --release -p frey-cli --bin frey-disasm -- <dump> --coverage  # instruction use
```
