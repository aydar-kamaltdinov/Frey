# Finding power regressions on Android

Use Python 3.10 or later on the host. Keep logs, symbols, maps and perf data in
a private measurement directory. A full JIT map can contain game code.
Use the same executable, device configuration, inputs and warm-up for both
variants. Run on battery with the same display state. Check for other jobs
before each run. Keep CPU frequency and affinity under normal OS control.

## Isolate builds

Use a fresh Cargo target directory for each checkout or source snapshot.
Two copies of the workspace can have identical relative paths and different
source timestamps. Reusing the same target directory can silently link an
older dependency. The CLI's worker priority report does not include the
separate Vulkan recording thread.

From `core/`, with the Android NDK and cargo-ndk configured, place the
output under an existing build root outside the checkout.

```sh
export CARGO_TARGET_DIR="$(mktemp -d "${build_root:?}/frey.XXXXXXXX")"
cargo ndk -t arm64-v8a --platform 28 build --locked --release -j 4 -p frey-cli --bin frey-run
```

Record the revision, local diff, build log and executable hashes. Check
unexpected warnings against the source before deployment. When comparing
thread priorities, verify the recording thread as well as the GPU and CPU
workers. Repeat the frequency pair with the very same binary on both runs.

## Record one phase

Build `power_sample.c` with the Android NDK C compiler. While the process is
alive, run the sampler alongside it. Pass a positive interval in milliseconds.
Choose it to capture changes in the fuel gauge. Oversampling repeated readings
does not increase sensor resolution. Additional numeric sysfs files, e.g.
cluster clocks, become extra columns.

```sh
./power_sample "$pid" "$interval_ms" > gauge.tsv
```

This assumes negative current during discharge and microampere and microvolt
units. Confirm both on the device. Integrate over many gauge updates. The
reported power includes the display, GPU, background work and profiler.

Set the following environment variables for frey-run. Pick frame markers
around a stable scene and capture a later frame to check the visual result.
These example numbers describe a measurement window only.

```sh
export FREY_SHOTS=@f3600,@f4200,end@f4300
export FREY_GUEST_SYMBOLS=guest.tsv FREY_JIT_MAP=map
```

Save stdout in `run.log`. Record cpu-cycles for that PID starting before the
first marker and stopping after the second. Use a fixed sampling period for
each event. Check the recording for lost samples. Use the
device's monotonic clock, including while profiling the loading phase.

```sh
simpleperf record --clockid monotonic --no-dump-kernel-symbols \
    -e cpu-cycles -c "$period" -p "$pid" --duration "$seconds" -o scene.perf
```

Copy `run.log`, `gauge.tsv`, `guest.tsv`, `map`, any numbered maps and
`scene.perf` into one directory per run. Retain the matching unstripped
executable. Verify the deployed binary against the stripped copy of that
build. Do not mix executable images, code-cache generations or runs.

## Screen functions

With the NDK's host simpleperf and llvm-nm on PATH, run the following from the
repository root. The CLI accepts explicit `--simpleperf` and `--nm` paths.

```sh
python3 tools/power_window.py "$dir/run.log" "$dir/gauge.tsv" 3600 4200
python3 tools/power_profile.py "$dir" "$dir/scene.perf" "$unstripped" 3600 4200
python3 tools/power_profile.py "$dir" "$dir/scene.perf" "$unstripped" 3600 4200 --screen-pairs 10
```

If reaching the scene requires a specific file, add `--require-open world.fat`
to the first command with that file's basename. The comparison can otherwise
include a loading screen running at the expected FPS. This optional check
looks for a successful guest open anywhere in the run, ignoring case. Verify
the scene and its timing separately. The file log uses guest time and prints
at shutdown.

The first command integrates battery power between **actual** frame markers
using linear interpolation at both edges. Check the maximum gap. The second
reports estimated exclusive cycles per frame. `--group detail` preserves
individual guest blocks, threads and CPU IDs. Unknown addresses stay in the
denominator. Inlined code belongs to its containing native symbol. Guest
function boundaries estimated from the preceding .pdata entry can include
unlisted leaf functions. Samples are weighted by period, not invocation counts.

The third command divides the same interval into ten disjoint pairs, about
one second per half at 30 FPS. Choose the number of pairs before inspection.
Use halves long compared with the gauge's update period and response time.

* `extra_Mcycles_s_when_higher_W` ranks by the average extra CPU activity
  in each pair's higher-power half. Equal power contributes zero.
* `device_delta_W_when_busier` is the mean whole-device power difference
  between halves with greater and smaller activity of that function. Equal
  activity is omitted. Check the sample count, number of unequal pairs and
  number with both measures moving in the same direction.

The functions can run together. Their differences overlap and cannot be summed.
Scene changes, sampling noise, sensor lag and clock changes can all produce
associations. Look for repeatable candidates across runs, including functions
with high steady cost that this difference metric will miss.

## Compare activity at two clock rates

For matched recordings from two clock regimes, include both
`-e cpu-cycles -c "$cycle_period" -e instructions -c "$instruction_period"`
in each recording. Extract each event separately. Keep the two event IDs
distinct even when they have identical periods. Check the measured clock
history over the window and exclude runs with unexpected changes of mode.

```sh
for side in A B; do
    for event in cpu-cycles instructions; do
        python3 tools/power_profile.py "$side" "$side/scene.perf" "$unstripped" \
            3600 4200 --event "$event" > "$side/$event.tsv"
    done
done
python3 tools/power_diff.py --a A/instructions.tsv --b B/instructions.tsv --event instructions
python3 tools/power_diff.py --a A/cpu-cycles.tsv --b B/cpu-cycles.tsv
```

Give each side multiple TSVs for independent repeats. A positive B−A in
instructions per frame suggests more host work. Check invocation counts
and equivalent guest work before calling this an idle loop. Additional
cycles at similar instruction counts can also reflect cache misses, stalls
or scheduling. A change in the energy per cycle can change watts even when
both counts are steady.

## Separate instruction growth from cycle cost

Use one `--pair` per matched comparison. Each side needs the full function
tables for instructions and cycles from the same recording. Check that the
frame markers, workload, sampling periods and symbol coverage match. The
TSV records the frame count but omits the starting frame and run identity.

```sh
python3 tools/power_cycles.py \
    --pair A/instructions.tsv A/cpu-cycles.tsv B/instructions.tsv B/cpu-cycles.tsv \
    --pair C/instructions.tsv C/cpu-cycles.tsv D/instructions.tsv D/cpu-cycles.tsv > paired.tsv
```

Rows are sorted by the smallest instruction increase across pairs. For
example, to find functions with an estimated increase above 10,000
instructions per frame and positive cycle growth in every comparison,
filter on `min_delta_instructions > 10000`, `min_delta_cycles > 0` and
`complete_pairs == pairs`. The two minima may be from different pairs.
Incomplete pairs lack samples for at least one of the four counts. They
still contribute to the pooled estimate with zero for missing samples.

Counts are events per frame. For pooled instruction counts I and cycles C,
`cycles_volume` is (I_B − I_A) × (C_A + C_B) / (I_A + I_B).
The rest of the cycle change, `cycles_cpi`, reflects the change in cycles
per instruction within the group. When a pooled count is missing, the
entire difference goes into `cycles_unclassified`. These signed components
sum to `delta_cycles`. A symbol can span several paths. Check the code and
repeated observations before treating additional instructions as polling.
Only the device measurements provide watts.

## Count repeated observations on identical frames

Set `FREY_HOT_FILE` to a writable path and use unnamed markers such as
`FREY_SHOTS=@f3600,@f4200` on both runs. The CLI writes cumulative
tab-separated `repeat` records after workers have returned. Compare them
before interpreting changes in samples. Do not mix builds or clocks within
a pair. Verify comparable draws, submitted audio, guest work and scene
transitions. Loading can reach a different phase at the same frame number.

```sh
python3 tools/power_repeats.py A/run.log B/run.log 3600 4200 > repeats.tsv
```

- `pick.consecutive_empty` counts another choice without dispatch on the
  same worker in one run, excluding terminal stops. Its `consecutive_skipped`
  subset also skipped device service. The lock duration is elapsed time.
- `pick.fence_continued` retains a verified watch. Compare it with new
  waits (`pick.fence` minus continuations). `gpu.same_wait` instead counts
  another blocked attempt at the same packet with the same masked value.
  A `gpu.no_packet` call can still deliver completed GPU results.
- `wait.zero_miss` is an immediate timeout. `miss.*` includes the guest
  thread, LR, handle, type and an overflow bucket. Handles can be reused.
- `turn.same` compares consecutive hinted turns of one guest by PC,
  integer registers and observed counter. Instructions in those turns
  may still include useful work. `turn.same_zero_probe` counts speculative
  retries that ended in the same zero delay with matching integer state.
- `xma.*` counts fast queries by worker, guest and context. Aggregate
  rows omit the query name. Equality of observed words cannot rule out a
  change and restoration between samples or writes by another worker.
- Optionally set `FREY_SC_PC` to the same hexadecimal guest store address
  on both runs. A marker records the selected PC when profiling is on.
  Comparing different selectors or a tagged run to an untagged one fails.
  For two older untagged profiles, verify the environment of both runs
  manually. Disabled counters in older builds can look like zero.
  `sc.selected` and `sc.other` count native conditional
  stores. `busy` means the load saw an odd version. `same_busy` is a
  subset repeating the same slot and version since the last worker drain.
  `changed` counts lost claims on an initially even version. Failed value
  comparisons and invalid reservations also prevent success. Handler
  retries are outside these counters. Instrumentation changes loop costs.
- `FREY_VERIFY_SPARSE=1` checks proposed sparse texture reuses against
  the original byte hash and reports missed changes. This performs the
  work that normal execution skips. Use it for validation only and keep
  it identical across both sides of a diagnostic pair.

## Measure one intervention

Keep the workload fixed. Replace one implementation with an equivalent one.
Assign A to baseline and B to replacement. Run ABBA or BAAB to balance linear
drift. Confirm the same scene, work per frame, clocks, frame pacing and starting
temperatures. Repeat without sampling to check for profiler effects.

```sh
python3 tools/power_window.py "$dir/run.log" "$dir/gauge.tsv" 3600 4200 \
    --csv --run "$id" --variant A --order 1 --function "$name" > "$csv"
# Append subsequent measurements with their own run, variant and order using --no-header.
python3 tools/power_ab.py "$csv" --reference-fps 30
```

Pass `--work` and `--slow-frames` only for exact counts in the selected window.
The measured effect of replacing the function is B minus A in watts and
joules per frame. Negative values mean the device used less. A slower scene
can draw fewer watts while consuming more energy per frame. A single pair
is exploratory. Use independent repeated blocks to estimate uncertainty.
