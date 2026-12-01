# Changelog

All notable changes to text2date are documented in this file.

## [0.1.3] - 2026-12-01

### Fixed

- Importing text2date could deadlock a program at startup (Hindsight hung in about 3 of 5 CI runs). Building threadpoolctl's controller at import walks the loaded libraries under glibc's loader lock, while another thread holding the GIL may be loading a native module. Nothing from threadpoolctl runs at import now: `ProcessParser` starts its child with `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` set to 1, and the in-process `Parser` builds the controller on its first parse.
- `ProcessParser` no longer waits forever on a child that hangs without dying: after `timeout` seconds (default 10; a parse takes ~1 ms) it kills the child and raises `TimeoutError`, and the next call starts a new one. The child's start is bounded too (`start_timeout`, default 60 s). Before, one hung child blocked every later parse, since the caller holds the lock while it waits.

### Changed

- The repository moved to [hindsightai/text2date](https://github.com/hindsightai/text2date).

## [0.1.2] - 2026-11-27

### Added

- `ProcessParser`: the model in a small child process, with `parse()` and `aparse()` for asyncio. In-process, the model's numpy steps hold the GIL, so even on a worker thread an event loop could stall for 30-60 ms with 64 parses at once; through `ProcessParser` it stays under ~8 ms. Same answers as `text2date.parse`; the child restarts if it dies and exits with its parent.

## [0.1.1] - 2026-11-27

### Fixed

- Fast when several processes share the CPU (test workers, a busy server). On Linux, numpy's math library split each of the model's tiny matrix products across all cores, and the threads fought: with 6 processes on 6 cores a parse took ~350 ms instead of ~5 ms. text2date now runs its math on one thread and restores the setting afterwards. One thread is also faster alone (2.5 ms instead of 3.9 ms). New dependency: `threadpoolctl`.

## [0.1.0] - 2026-11-27

First release.

- `text2date.parse()` finds the date ranges in a question in 16 languages, with numpy only, in about 1 ms.
- Ships the [hs-date-1](https://huggingface.co/hindsight-ai/hs-date-1) model (4.8M parameters) inside the package.
- `text2date.hindsight.extract_temporal_constraint`: the shape Hindsight's recall expects.
