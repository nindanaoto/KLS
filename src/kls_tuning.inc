/* Compile-time performance policy for KLS.
 *
 * This is the single catalog for empirical crossover points, admission
 * thresholds, batching sizes, and resource budgets. These values are not
 * correctness requirements: they may be retuned as the implementation,
 * compiler, or target machines change. Changes should be validated with the
 * correctness suite and a representative benchmark corpus, not one matrix.
 *
 * Mathematical constants, sentinel and state values, integer/ABI limits,
 * storage-layout masks, SIMD widths, and ordinary loop/index literals do not
 * belong here. Keeping that boundary prevents this file from becoming a
 * misleading list of every number used by the implementation.
 */
#ifndef KLS_TUNING_INC
#define KLS_TUNING_INC

/* Accuracy recovery search policy. These bound proposal effort, never the
 * acceptance tolerance. Compiler/CPU/corpus validation is required before
 * retuning. The current lattice implementation supports at most 64 columns. */
#define KLS_COLD_RECOVERY_SECONDS 100.0
#define KLS_COLD_LATTICE_FIRST_WIDTH 32
#define KLS_COLD_LATTICE_LAST_WIDTH 64
#define KLS_COLD_LATTICE_SWEEPS 32
#define KLS_COLD_LATTICE_ROW_LIMIT 1024
#define KLS_COLD_LATTICE_REGULARIZER 1.0e-7
#define KLS_COLD_LATTICE_MAX_STEPS 10000

/* Bounded serial/parallel certificate timing trials; never an accuracy limit. */
#define KLS_CERTIFICATE_PROBE_PAIRS 3
#define KLS_CERTIFICATE_VERDICT_PROBE_RUNS 3

/* Workload lifecycle and repeated-factorization admission. */
#define KLS_LEAN_LIFECYCLE_REAUDIT_SAMPLES 4
#define KLS_LEAN_SNODE_AVX512_MIN_TARGETS 32
#define KLS_REPEATED_UPDATE_MIN_REFACTORIZATIONS 16
#define KLS_COMPACT_CYCLE_MIN_RELATIVE_SAVING 0.02
#define KLS_COMPACT_CYCLE_MIN_SECONDS_SAVED 1.0e-6
#define KLS_COMPACT_CYCLE_PREPARATION_PAYBACK 2.0
/* Portable seconds per operation for bounded AUTO exploration. Optional
 * synthetic calibration overrides these rates, never correctness gates. */
#define KLS_POLICY_SCAN_SECONDS 1.0e-9
#define KLS_POLICY_PAIR_SECONDS 4.0e-9
#define KLS_POLICY_SORT_SECONDS 2.0e-9
#define KLS_POLICY_FLOP_SECONDS 2.0e-10
#define KLS_POLICY_ENTRY_SECONDS 3.0e-9
#define KLS_POLICY_SOLVE_ENTRY_SECONDS 2.0e-9
#define KLS_POLICY_COPY_ENTRY_SECONDS 1.0e-9
#define KLS_POLICY_DISPATCH_SECONDS 5.0e-8
#define KLS_POLICY_EXPLORATION_FRACTION 0.02
/* One bounded grouping search and four paired lifecycle samples. */
#define KLS_SNB_GROUP_SAMPLES 4
/* Total speculative allowance relative to observed or caller-estimated work.
   A cooperative time budget, not a hard real-time latency guarantee. */
#define KLS_SNB_GROUP_MAX_OVERHEAD_FRACTION 0.02

/* Row-oriented refactor batching and dense-panel crossovers. */
#define KLS_ROW_REFACTOR_BATCH_MIN_ROWS 8u
#define KLS_ROW_REFACTOR_BATCH_MAX_ROWS 16u
#define KLS_ROW_REFACTOR_SMALL_SORT_MAX 32u
#define KLS_ROW_REFACTOR_DENSE_MIN_WORK 1024.0
#define KLS_ROW_REFACTOR_COMPACT_PANEL_MIN_WORK 32768.0
#define KLS_ROW_REFACTOR_COMPACT_PANEL_MIN_WORK_PER_ENTRY 8.0
/* Native panels retain their separate floor because their setup cost differs
 * from the generic compact-panel path. Arithmetic intensity is gated below. */
#define KLS_ROW_REFACTOR_NATIVE_PANEL_AUTO_MIN_WORK 32768.0
#define KLS_ROW_REFACTOR_DENSE_BLOCK_ROWS 32u
#define KLS_ROW_REFACTOR_BLOCKED_TRAILING_MIN_ROWS 8u
#define KLS_ROW_REFACTOR_BLOCKED_TRAILING_MIN_COLS 16u
#define KLS_ROW_REFACTOR_BATCH_SUPERNODE_MIN_WORK 32768.0
#define KLS_ROW_REFACTOR_BATCH_SUPERNODE_MIN_WORK_PER_ENTRY 8.0
#define KLS_ROW_REFACTOR_SEPARATOR_BALANCE_BETA 1.2
#define KLS_DENSE_HELP_TAIL_SLICE 128u

/* Row-first pipeline construction and execution. */
#define KLS_BTF_SCALAR_RUN_EXEC_MIN_ROWS 16u
#define KLS_BTF_SCALAR_RUN_EXEC_MAX_ROWS 1024u
#define KLS_ROW_FIRST_PIPELINE_PREFIX_CACHE_REBUILD_MAX_ROWS 32768u
#define KLS_ROW_FIRST_MISSED_PANEL_CACHE_MAX_STORED_ENTRIES 4194304u
#define KLS_ROW_FIRST_PRODUCER_BATCH_MIN_SAVED_STREAM 1024u

/* Triangular solve work sharing. */
#define KLS_ROW_SOLVE_DENSE_TAIL_MIN_NNZ 300000u
#define KLS_ROW_SOLVE_DENSE_TAIL_MIN_FRACTION 0.70
#define KLS_ROW_SOLVE_TRAPEZOID_SLICES 8u
#define KLS_ROW_SOLVE_PARALLEL_RECT_MIN_NNZ KLS_ROW_SOLVE_DENSE_TAIL_MIN_NNZ
#define KLS_ROW_SOLVE_PARALLEL_MIN_ENTRIES_PER_SYNC \
  KLS_ROW_SOLVE_DENSE_TAIL_MIN_NNZ
#define KLS_ROW_SOLVE_CLUSTER_ALPHA_NUMERATOR 2u
#define KLS_PTS_MAX_THREADS 16
/* Smallest block the subtree planner partitions; callers that prepare its
   inputs use the same floor.  The floor only spares the plan's construction
   where no partition can repay a crew hand-off: whether a published plan
   carries a solve is settled by the timed trials, and on the generated mesh,
   ring and memory families those trials stop finding a gain at a few
   hundred columns (4.7 against 4.0 microseconds at 529). */
#define KLS_PTS_MIN_BLOCK 256u

/* Supernode batching and EGraph execution. */
#define KLS_SNODE_DEFAULT_MIN_BATCH 3u
#define KLS_SNODE_DEFAULT_MIN_BATCH_WORK 192u
#define KLS_SNODE_MAX_BATCH 64
#define KLS_SNODE_TAIL_CHUNK 32
#define KLS_SNODE_MAX_FUSE 4
#define KLS_EGRAPH_CACHED_SUPERNODE_MIN_ROWS 16u
#define KLS_EGRAPH_CACHED_SUPERNODE_MIN_WORK 512.0
#define KLS_EGRAPH_CACHED_SUPERNODE_MIN_WORK_PER_ENTRY \
  KLS_ROW_REFACTOR_BATCH_SUPERNODE_MIN_WORK_PER_ENTRY
/* Minimum work needed to amortize EGraph worker dispatch. */
#define KLS_EGRAPH_REFACTOR_MIN_FLOPS_PER_THREAD 2.5e5
#define KLS_EGRAPH_REFACTOR_MIN_SIZE 128u
/* Expected whole cost of the first parallel candidate (starting the crew and
   faulting in its data) until one has been measured in this process: about
   half a millisecond for an eight-thread crew. */
#define KLS_OBSERVED_PARALLEL_STARTUP_SECONDS 5.0e-4
/* Fixed cost of one dispatch to an awake crew (wake, barriers, join): about
   twenty microseconds, which is why cycles of a few tens of microseconds
   gain nothing from one. */
#define KLS_OBSERVED_PARALLEL_DISPATCH_SECONDS 2.0e-5
#define KLS_EGRAPH_POOL_SPIN_ITERS 200000u
/* The caller participates as worker zero. Background workers get only a short
 * grace period between SPICE refactors, avoiding contention in serial phases. */
#define KLS_EGRAPH_WORKER_SPIN_ITERS 4096u
/* Idle workers stay awake across the caller's gap between numeric phases
 * only when the upper quartile of recent gaps predicts the next phase within
 * this bound. */
#define KLS_IDLE_GAP_SPIN_CAP_NS UINT64_C(20000000)
#define KLS_IDLE_GAP_HISTORY 16
/* Predicted polling windows for gaps beyond the cap (kls_idle_gap_dispatch):
   at most this many windows; only gaps long enough that a timed sleep is
   worth its wake-up latency; gaps within 1/RUN_DIV of their neighbour form
   one run; a window opens 1/LEAD_DIV of the gap early and closes as late. */
#define KLS_IDLE_GAP_NAPS 3
#define KLS_IDLE_GAP_NAP_MIN_NS UINT64_C(1000000)
#define KLS_IDLE_GAP_NAP_RUN_DIV 8u
#define KLS_IDLE_GAP_NAP_LEAD_DIV 16u
#define KLS_SNB_MAX_ENTRIES 150000000
/* A lone task above this size is divided across the whole worker crew. */
#define KLS_SNB_COOP_MIN_DOUBLES 32768

/* Ordering and nested-dissection policy. */
#define KLS_NICSLU_PARALLEL_R1_THRESHOLD 2.0
#define KLS_NICSLU_PARALLEL_R2_THRESHOLD 50.0
#define KLS_NICSLU_TASK_FLOW_SYNC_COST 1.0
#define KLS_METIS_NDP_MIN_ROWS 30000u
#define KLS_METIS_NDP_MIN_LEAF_ROWS 200u
#define KLS_METIS_NDP_TARGET_DIVISOR 1000u
#define KLS_METIS_NDP_SUBTREE_THRESHOLD_MIN_ROWS 200000u
#define KLS_METIS_NDP_MAX_OVERPARTITION_LEAVES 1024u

/* Fast factor/refactor pipeline admission. */
#define KLS_FAST_FACTOR_PIPELINE_REFACTOR_MIN_WORK 100000000.0
#define KLS_FAST_FACTOR_PIPELINE_REFACTOR_MIN_SHARE 0.95

#endif /* KLS_TUNING_INC */

/* Bounded initial consultation allowance in successful call equivalents. */
#define KLS_SNB_AUTO_EARLY_CALL_ALLOWANCE 8.0

/* Maximum transient storage for an optional graph representation. */
#define KLS_POLICY_GRAPH_WORKSPACE_BYTES (128.0 * 1024.0 * 1024.0)
