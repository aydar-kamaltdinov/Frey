# Frey scheduling and idle waits

This port preserves the branch's I/O completion ports, input pacing, observed
memory waits and paused guest clocks. The parallel scheduler separates CPU
progress from the existing GPU and memory notifications.

## Scheduling

- Scripted input and frame capture return to the CLI at the host deadline
  already enforced by `run_slice`. The remaining step count belongs to the
  entire run. Reaching a fixed number of instructions between input samples
  used to stop every worker more frequently as aggregate throughput rose.
- Convert a relative NT interval against live guest FILETIME sampled at the
  call. A positive value stays absolute. Use one sample to calculate and
  evaluate each wait. Apply the same rule to the XAM network wait and NT
  timer setup. Preserve the cached query path for ordinary guest time reads.
- A zero delay yields. A null interval retains Frey's compatibility behavior.
  An already expired absolute delay hands off without spin backoff. A future
  delay is a real wait. It can expire while the worker returns the registers.
  A zero object timeout still attempts to acquire the object. A null object
  timeout waits indefinitely unless interrupted.
- Both serial and parallel paths distinguish voluntary yields, lock retries,
  handoffs, real waits and paced device calls. No instruction-count threshold
  classifies a short HLE call as idle. A voluntary yield or a lock retry
  gives runnable peers a turn until the next change of the guest TickCount.
  This is a scheduling policy based on the existing guest clock. It does
  not claim Xbox Sleep(0) blocks for a millisecond. An earlier device or
  thread deadline can wake the worker. Frozen clocks start no backoff.
  A graphics interrupt that needs another processor returns its registers
  for immediate dispatch on that processor and retains the pending interrupt.
- Workers wait before claiming registers. On return they check deadlines,
  priorities and affinity again. A progress notification permits one early
  probe if no active peer is eligible. If that probe ends with another
  zero delay at the same PC with the same integer registers and instruction
  count, a lone caller waits for the remaining fraction of the tick. This
  suppresses speculative CPU and GPU progress probes. The caller stays
  runnable and can be preempted by a newly ready thread. Real waits, core
  throughput and input deadlines
  cannot be shortened by this notification. The shared progress path remains
  for games that publish work through ordinary memory and for GPU progress.
  In the serial scheduler there is no concurrent CPU handoff. A yielding
  thread becomes eligible again on the next guest tick.
- Event sets and semaphore and mutant releases can target an object. Workers
  released by a waker's quantum are notified by affinity. The synchronous HLE
  signal counter is local to the calling host thread. Clearing an event no
  longer requests a scan. The contended lock and wait acquisition semantics
  remain in place. There is no global CPU or compiler limit.

## Guest core throughput

[Microsoft's Hot Chips 17 presentation, slide 6](https://old.hotchips.org/wp-content/uploads/hc_archives/hc17/3_Tue/HC17.S8/HC17.S8T4.pdf#page=6)
gives a peak of two instructions per cycle per 3.2 GHz core. Hardware
threads [0/1, 2/3 and 4/5 share their respective cores](https://learn.microsoft.com/en-us/previous-versions/windows/silverlight/dotnet-windows-silverlight/bb355239%28v%3Dvs.95%29).
An in-order core does not sustain that peak. No measured rate of the Xenon is
published. The closest hardware is the Cell PPE: the same 3.2 GHz, two issues a
cycle, two threads, in order. [7-Zip's LZMA benchmark](https://www.7-cpu.com)
decompresses at 1060 MIPS there on one thread and at 1500 MIPS on two.

Frey gives a hardware thread 1,060,000 instructions a millisecond and a core
1,500,000. Each retired instruction consumes one. Both schedulers charge a
dispatch to the processor which took the registers, including across affinity
changes. An exhausted thread or core must reach its next eligible tick before
starting more work. The other cores and device service continue independently.

Without this a loop that waits for nothing runs as fast as the host allows. The
main loop of Far Cry 3 does so while the title loads.

The rating is normalised, so it is an instruction rate only approximately, and a
hand-tuned vector loop could beat it on the console. `FREY_NO_GUEST_PACING=1`
leaves only the hardware's peak, to tell whether a slow title is held back here.

The accounting window is a scheduling choice. Two in-flight quanta can
cross the boundary, including a dispatch extended at raised IRQL. Excess
is carried into subsequent ticks. Unused slots expire except for work
already dispatched on the sibling. Frozen guest clocks bypass accounting.
This models neither pipeline stalls nor cycle-by-cycle SMT arbitration.
In particular, no extra delay is assigned to any OR instruction.

## Origins of host scheduling budgets

The following values are Frey scheduling choices. None measures a core's
clock rate. The same instruction budget can end sooner on a faster CPU.
Workers can continue immediately when there is work and guest core capacity.

| Budget | Origin and purpose |
|---|---|
| `QUANTUM` | 10,000 instructions since f12a1b0e. Interleave guest threads on the serial scheduler. The original choice has no recorded hardware derivation. |
| `WORKER_QUANTUM` | 16 serial quanta since c1883717. Parallel guest CPUs can make progress together. A longer turn amortizes the kernel lock on return. |
| `RAISED_IRQL_LIMIT` | 46d93091 allowed 16 turns before yielding control even at raised IRQL. c1883717 changed the unit to worker turns. This bounds a runaway elevated thread. |
| `PREEMPTION_SLICE` | Two serial quanta since c1e1be22. Halves JIT re-entry frequency relative to one quantum when looking for a higher priority thread. The original 22 µs estimate assumes 900 million guest instructions per second. |
| `WAKE_HOLD_TICKS` | 5fc91931 deferred a signalled peer until the caller returned its registers to preserve the job handoff in NFS MW. The 1 ms fallback is a Frey scheduling choice. Since c1e1be22 a pending handoff also shortens the caller's remaining turn to at most one `QUANTUM`. |
| `RUN_TIME_LIMIT` | 16 ms since 46d93091. Return control for host input and display service. No sleep is inserted at that boundary. |

## Wake routing and deadlines

- Internal calls request a wait check by default. The graphics dispatcher,
  audio frame and registration checks, and critical section entry only
  operate on behalf of the calling thread. Parking on a clear event or
  waiting for the audio deadline needs no scan of unrelated waiters.
  An already set event, a released completion port slot or thread exit
  still requests a check. Moving the dispatcher wakes its destination
  when the previous worker returns its registers.
- An expired delay, offline select or object timeout can be discovered
  during another thread's call. The expiry does not depend on that caller
  returning its registers. Notify the ready worker immediately and leave
  the caller's budget alone. A partial signal can uncover an expired
  `WaitAll` while a second waiter consumes the signal at the same deadline.
  Only the second waiter needs the handoff.
- Both schedulers measure time since the last full check of guest wait
  objects. A direct guest store or a sign-in reply may arrive without a
  signal. Check again after one guest TickCount period (1 ms). A pending
  signal or expired deadline can request an earlier check. A targeted
  release covers only one object and cannot restart that period. Before
  parking the last serial worker, check for unannounced changes once.
- A worker returning a single wait on a clear event or semaphore has
  already subscribed to its signal. Register the deadline and leave the
  next full check in place. A direct write visible on return, an unknown
  object or an unreadable header still requests a check. An early signal
  has its result saved until the registers return. The clear-return
  counter measures skipped requests, not time saved or successful waits.
- The parallel device path groups ordinary checks into 100 µs FILETIME
  intervals. This is a host scheduling policy introduced in 46d93091.
  An interrupt, pending wake or deadline bypasses it. An early interrupt
  leaves the next interval boundary in place.
- The graphics interrupt stub can move between guest processors. A GPU
  notification follows the stub's latest assignment. This is a hint for
  choosing a worker to wake. The queued source and mask still determine
  delivery, and vertical blanks still use the registering processor. A
  parked dispatcher returns to the scheduler on its own notification.
- An interrupt packet stays in the queue until the stub consumes it. Only
  signal the private event if the stub has subscribed and the event is
  clear. A running stub checks the queue before it can wait again. In
  parallel mode, an interrupt alone checks only subscribers to this event.
  A due deadline, periodic sweep or pending wake still gets a full pass.
  If it is busy, an idle peer can perform the kernel check.
- A worker with live guest registers receives a preemption request when
  necessary. Only idle workers need a condition-variable notification for
  ready work. An idle pick arms its local input deadline under the kernel
  lock. An earlier deadline or a newly ready peer still interrupts the wait.
- A worker waiting on a GPU completion counter leaves its thread runnable.
  A scheduler sweep skips that slot only while the same quantum, program
  counter and GPU publication are still being watched. Another ready thread,
  a changed word, a new publication or an interrupt still triggers a pick.
  An earlier shared timer can require a kernel pass even while that word
  stays unchanged. After the pass, an uninterrupted worker can keep the
  same watch until the original device, local or retry deadline. Each
  continuation rechecks the word, the worker and the runnable peers.
  Idle workers and fence waiters share one timer duty. On a handoff, an
  uninterrupted wait already due by the next shared deadline can take
  over without a notification. Next prefer a worker already returning
  to the scheduler because of a targeted wake. If it finds guest work,
  it passes on the provisional timer before leaving the lock. Otherwise
  it arms the next deadline. When a new wake is needed, prefer idle. If
  only a fence waiter is available, a separate timer sequence interrupts
  its park without forcing another guest iteration. A new task or
  interrupt still ends that wait.
- The wait starts with the monotonic sample at the scheduler decision.
  Subtract the time spent choosing work and registering the waiter under
  the sleep lock before calling the condition variable. An elapsed wait
  goes straight back to the scheduler and clears its registration.
- Each worker run begins with the earliest eligible guest timeout. Returning
  registers can lower this bound. A full scheduler check computes the next
  bound while inspecting waits, including on thread resume. A targeted
  release can leave a conservative early check. Device and local deadlines
  stay independent.
- Register object waits in the dispatcher's set before releasing its lock.
  Attach the scheduler slot before releasing the kernel lock. Take a snapshot
  of the addressed slots in ascending order for each targeted signal. If the
  object has no subscribers, return without taking the dispatcher lock or
  scanning threads. Only completed waits lose their subscriptions. Preserve
  a pending result if registers are still on a worker. Recheck affinity and
  suspension when the signaling quantum ends.
- One CPU progress publication covers outstanding voluntary backoffs until a
  worker registers again. GPU interrupts and checks of observed memory still
  operate independently. The final job of a host slice wakes its coordinator.
- A wait on several objects that is satisfied at once, by objects without
  waiters, needs the dispatcher lock only, as a wait on one object does.

## Guest loops that wait by spinning

The scheduler can observe what a guest thread actually waits for. It must
execute the guest path and preserve all side effects before parking.

- `poll::Observer` recognizes such a loop around a wait on several handles that
  takes a mutant, and around a zero wait that finds its object clear. Two turns
  of equal length come first, then the interpreter executes one whole turn. The
  thread sleeps only if registers and every word read or written end as they
  began: the next turn could do nothing else.
- At dispatch an object wait returning through a known `sc; blr` import
  thunk resumes with the normal CPU engine. Its reply cannot close a
  read-only RAM probe. Zero waits still go through the call hook and
  turn comparison. A yield, query or unknown return keeps its probe.
- A change of any of these words, the object or its handle ends the sleep at the
  next CPU handoff, and the clock tick ends it after 1 ms at the latest.
- A loop that counts its turns, reads the time base or calls anything else is
  work and never sleeps here. One observation a quantum bounds the cost.
- After budget exhaustion or a verified input wait, the next dispatch can
  follow a guest operation from the interrupted PC. An inner counter may
  revisit that PC many times. Every instruction, including every priority
  hint, retires normally. Only a return to the original PC, LR, GPRs, CR,
  CTR and XER can end the check. The interpreter budget bounds the cost
  of an unsuccessful check. No instruction pattern selects the operation.
- Ordinary stores must stay on the guest thread's stack and restore each
  original word. Such a path also needs an external input. A word load
  from an EVENT_WRITE_SHD publication records its sequence at the load.
  Other RAM inputs are checked by value on handoff and under the sleep
  lock. A new publication, a changed input, or the next guest tick ends
  the wait. The check is disabled at elevated IRQL or with a reservation.
- An empty XNotifyGetNext still returns FALSE immediately. A worker can
  observe execution until another empty result for the same live handle,
  event and filter. The state and memory checks above still apply. The
  worker watches the event signal and rechecks the queue after registration.
  Posting enqueues the item before setting the signal. A nonempty queue
  or a contended listener table cannot authorize this wait.
- For a backwards equality, unsigned distance or masked ring counter
  comparison, the shared JIT records the actual address and word.
  A retry can test the wrap count and the position in separate branches.
  Both a forward exit and the last fallthrough clear the candidate.
  The next explicit spin hint returns to the worker before retiring. A JIT
  cache miss by itself does not end the slice. A second real retry must
  reach the same hint with the same integer registers, address and value.
  The worker checks for a matching GPU publication, passive IRQL and no
  live reservation. The scheduler gives a ready peer the turn even at a
  lower priority. Otherwise it rechecks the word after registering the
  wait. Each retired hint consumes one guest instruction.
  The former 512-instruction budget charge and 5 ns host spin per hint
  were heuristics. Neither represents a measured Xenon delay.
- A GPU memory wait can share a page with a CPU poll. A watch on stores
  still allows reads of an already resident word. An outstanding readback
  prevents parking on that word. Before parking, the GPU rechecks the
  masked value even on an already watched page. Pending renderer effects
  can shadow memory and continue to use their own completion path.
- For outstanding results the command processor can arm a wake on the
  oldest Vulkan submission. The recording thread must publish submission
  before the waiter touches its fence. The wait holds the same lifetime
  guarantee as a DMA read. Retirement joins or cancels that wait before
  recycling the fence. New packets, stores and shutdown still wake the
  command processor. Without a known wake source the fallback timeout is
  one guest tick.
- The guest instruction budget determines when to reconsider scheduling.
  It never sets an instruction rate, host CPU frequency or core mask.
  XAM input pacing remains independent. The existing GetState and SetState
  service periods are 4 ms and 8 ms respectively. The exact blocking
  behavior of those exports on hardware remains unverified.

## Audio context waits

- HLE and register reads share a single context array allocation per guest.
  Validity and offset queries read the current RAM word. They need no XMA
  register lock to translate the context address.
- Keep pending contexts in the same bit order as the hardware registers.
  Snapshot the batch under the register lock and release it before decoding.
  Recheck each context at dispatch because the driver can disable or reset
  it after the snapshot. A locked driver resumes work on unlock.
- Register an explicit wait while checking whether the context is pending or
  busy. A completion or cancellation requests a scheduler check for the
  subscribers. A kick before delivery causes the kernel to check again.
  Writes to context words or samples independently notify RAM observers.
- A context still queued when its driver disables it or takes the decoder
  lock register is decoded there, on the calling worker. Cancelling the kick
  lost its samples. The next worker loop publishes the completion. When the
  caller needs to wait for an active decode or cancel another waiter, the
  fast path hands the unchanged call to the kernel.
- A worker checks the queue again after it releases the decoder. A peer that
  kicked a context meanwhile found the decoder taken and may be asleep.

## JIT maintenance

The compiler waits on a condition variable until every worker leaves
retired code, sees the new generation, or the cache shuts down. The
50 ms threshold emits one diagnostic. It never allows code reuse. The
optional `FREY_JIT_USAGE` collector samples twice a second. Its 500 ms
sleep in `cpu/src/jit/usage.rs` dates to 2772d9b0. It sets the resolution
of the block usage journal. Without a journal path the collector never
starts. The interval does not pace the guest or the compiler.

The AArch64 JIT carries guest r1, r31 and LR across chained blocks.
Fastmem also keeps r3, r9, r10, r11 and CR in registers. A shared call boundary
publishes the live state to helpers and reloads their changes. Guest LR
is saved before the outermost native call. Stall samples print x30
separately because it may hold a guest address. The fastmem instruction
budget counts down across blocks. A helper can lower the limit on a code
change, so the state used to recover the exact retired count must be
updated on return. Unlinking a direct exit restores its relocated
branch to the original lookup in the same code chunk.

The indirect lookup preserves the retirement flags through its table read.
A conditional comparison sends both a miss and an exhausted instruction
budget back to the scheduler. Scalar blocks load the current ARM rounding
mode from the JIT context. Native writes to FPSCR[RN], interpreter calls
and guest system calls refresh that value, including in mixed VMX blocks.

## Reading the CLI and Android session reports

Counters accumulate per System across host slices, including fast calls.
No import trace is required. Import tracing disables fast calls. Optional
`FREY_JOURNAL_EVENTS=0` disables the worker fault ring and its timestamps.
Leave the default on when investigating crashes.

- `KeDelayExecutionThread` splits null, zero, relative intervals in microseconds,
  expired and future absolute deadlines, and APC dispatches. Relative bins have
  inclusive upper bounds. The eight busiest recorded guest thread ID and LR
  pairs follow. The site table is bounded to 256 pairs. LR can be a wrapper.
- `NtWaitForSingleObjectEx` counts immediate acquisitions, unsuccessful zero
  polls, expired deadlines, parks, invalid handles and APCs. Completions of
  parked calls are separate and may lag entries at the end of a capture.
  With `FREY_HOT_FILE`, the eight busiest zero-timeout misses are grouped
  by guest thread ID, LR, handle and object type. The kernel path reports
  `kernel` when the fast path's type is unavailable. Handles can be reused.
  The remainder includes sites outside the bounded 256-entry table.
- `guest spin hints` counts individual executed hints across JIT groups and
  interpreter exits. Zero delays, yields and lock retries count quantum
  boundaries. Use the per-frame line with the same completed frame range.
  Different loop bodies can contain different numbers of hints. The optional
  `FREY_HOT_FILE` companion file (`.hints`) attributes hints to the quantum's
  final PC. With this option the CLI also emits cumulative `poll totals`
  alongside each heat sample. Divide differences by the completed frame
  difference for the selected window. The accompanying `hint turns` split
  parallel worker turns containing hints by whether they returned a verified
  GPU counter to the scheduler. Whole turns include useful work and elapsed
  time inside kernel calls. A verified counter can change before the worker
  parks. The separate `picks without dispatch` sample counts the decisions
  actually taken, including timer checks that kept the same fence.
- `worker picks without dispatch` breaks down the historical `found nothing`
  count by cause. It includes ordinary idle decisions, voluntary backoffs,
  memory and fence waits, retries and stops. A scheduling decision can be
  interrupted before the worker sleeps. CPU progress signals count groups
  of waiting workers, so one signal may cause several rechecks.
- `worker backoff rechecks` counts timer returns and changes observed in worker
  and shared progress sequences, including changes just before sleep. Worker
  events take precedence in the report if both sequences changed. These
  counts are not CPU time measurements.

For comparison use the same scene, duration and device thermal conditions.
Keep cold and warm pipeline-cache runs separate. Compare the worker and kernel
lock lines, frame times, audio lateness, pipeline creation time and temperatures.
