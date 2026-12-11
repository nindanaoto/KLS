/* Exercise the production structural planner, without timing or numeric
   dependencies. Publication-order dispatch is covered separately. */
#include "../src/kls.c"

#define CHECK(c) do { if (!(c)) { \
  fprintf(stderr, "batch plan contract failed at line %d\n", __LINE__); \
  return 1; } } while (0)

static int check_private_prefix(void) {
  enum { N = 96 };
  UF_long columns[N], block[N] = {0}, dependency[N] = {0};
  UF_long lengths[N] = {0}, llengths[N] = {0}, *indices[N] = {0}, ranges[2] = {0, N};
  UF_long level_ptr[2] = {0, N};
  trilinos_klu_l_numeric numeric = {0};
  trilinos_klu_l_symbolic symbolic = {0};
  kls_solver solver = {0};
  for (unsigned k = 0; k < N; ++k) {
    columns[k] = N - 1 - k;
    indices[k] = &dependency[k];
  }
  /* A cross-worker predecessor excludes both its consumer and that
     consumer's local descendant from the barrier-free region. */
  dependency[49] = 4;
  dependency[50] = 49;
  lengths[49] = lengths[50] = 1;
  numeric.Ulen = lengths;
  numeric.Llen = llengths;
  symbolic.R = ranges;
  solver.n = N;
  solver.numeric = &numeric;
  solver.symbolic = &symbolic;
  solver.refactor_level_count = 1;
  solver.refactor_level_ptr = level_ptr;
  solver.refactor_level_cols = columns;
  solver.refactor_col_block = block;
  solver.refactor_u_indices = indices;
  kls_private_prefix *plan = &solver.private_prefix;
  for (int call = 0; call < 32; ++call) {
    CHECK(!kls_select_private_prefix(&solver, N, 2));
  }
  for (int sample = 0; sample < 16; ++sample) {
    const int use_private = kls_select_private_prefix(&solver, N, 2);
    CHECK(use_private == (sample % 4 == 1 || sample % 4 == 2));
    kls_score_private_prefix(plan, use_private, use_private ? 1.0 : 2.0);
  }
  CHECK(kls_select_private_prefix(&solver, N, 2));
  CHECK(plan->scheduled == 0);
  CHECK(plan->offsets[1] == N / 2 && plan->offsets[2] == N - 2);
  CHECK(plan->columns[N - 1] == 49 && plan->columns[N - 2] == 50);
  unsigned seen[N] = {0};
  for (int i = 0; i < N; ++i) {
    CHECK(plan->columns[i] >= 0 && plan->columns[i] < N);
    CHECK(++seen[plan->columns[i]] == 1);
  }
  /* A crew change invalidates both the ranges and the timing verdict. */
  CHECK(!kls_select_private_prefix(&solver, N, 3));
  CHECK(!plan->columns && !plan->offsets && !plan->choice && !plan->samples);
  return 0;
}

static int check_component_prefix_contiguous(void) {
  /* 8 independent two-column chains (16 cols across 2 levels) plus 4 tail cols
     merged at level 2. Contiguous partition for 2 threads should assign chains
     0..3 (cols 0..7) to worker 0 and chains 4..7 (cols 8..15) to worker 1. */
  enum { N = 20 };
  UF_long level_ptr[4] = {0, 8, 16, 20};
  UF_long level_cols[N] = {
    0, 2, 4, 6, 8, 10, 12, 14,
    1, 3, 5, 7, 9, 11, 13, 15,
    16, 17, 18, 19
  };
  UF_long block[N] = {0}, deps[N] = {0};
  UF_long ulen[N] = {0}, llen[N] = {0}, *uind[N] = {0}, ranges[2] = {0, N};
  for (int k = 0; k < 16; ++k) {
    uind[k] = &deps[k];
    if (k % 2 == 1) {
      deps[k] = k - 1;
      ulen[k] = 1;
    }
  }
  trilinos_klu_l_numeric numeric = {0};
  trilinos_klu_l_symbolic symbolic = {0};
  kls_solver solver = {0};
  numeric.Ulen = ulen;
  numeric.Llen = llen;
  symbolic.R = ranges;
  solver.n = N;
  solver.numeric = &numeric;
  solver.symbolic = &symbolic;
  solver.refactor_level_count = 3;
  solver.refactor_level_ptr = level_ptr;
  solver.refactor_level_cols = level_cols;
  solver.refactor_col_block = block;
  solver.refactor_u_indices = uind;

  CHECK(kls_build_component_prefix(&solver, 8, 2));
  kls_private_prefix *plan = &solver.private_prefix;
  CHECK(plan->scheduled == 16);
  CHECK(plan->offsets[0] == 0 && plan->offsets[1] == 8 && plan->offsets[2] == 16);
  for (int i = 0; i < 8; ++i) CHECK(plan->columns[i] == i);
  for (int i = 0; i < 8; ++i) CHECK(plan->columns[8 + i] == 8 + i);
  free(plan->columns);
  free(plan->offsets);
  return 0;
}

static int check_component_prefix_lpt_fallback(void) {
  /* 4 components in column order with weights [500, 500, 10, 10] plus 4 tail
     cols. Any contiguous 2-way cut puts at least 520 vs 500? Wait: [500 | 520]
     IS balanced; make weights [10, 500, 500, 10] -> contiguous cuts are
     [10 | 1010] or [510 | 510]. Make 3 components [500, 500, 500] on 2 threads?
     No, 2*500 <= 1.1*1500 is 1000 <= 1650 (passes!), and contiguous cuts for
     [100, 100, 400, 400] on 2 threads -> [200 | 800] or [600 | 400] (1.2x > 1.15x!),
     while LPT produces [400+100 | 400+100] = [500 | 500]! */
  enum { N = 8 };
  UF_long level_ptr[3] = {0, 4, 8};
  UF_long level_cols[N] = {0, 1, 2, 3, 4, 5, 6, 7};
  UF_long block[N] = {0}, deps[N] = {0};
  UF_long ulen[N] = {0}, llen[N] = {76, 76, 376, 376, 0, 0, 0, 0};
  UF_long *uind[N] = {0}, ranges[2] = {0, N};
  for (int k = 0; k < N; ++k) uind[k] = &deps[k];
  trilinos_klu_l_numeric numeric = {0};
  trilinos_klu_l_symbolic symbolic = {0};
  kls_solver solver = {0};
  numeric.Ulen = ulen;
  numeric.Llen = llen;
  symbolic.R = ranges;
  solver.n = N;
  solver.numeric = &numeric;
  solver.symbolic = &symbolic;
  solver.refactor_level_count = 2;
  solver.refactor_level_ptr = level_ptr;
  solver.refactor_level_cols = level_cols;
  solver.refactor_col_block = block;
  solver.refactor_u_indices = uind;

  CHECK(kls_build_component_prefix(&solver, 4, 2));
  kls_private_prefix *plan = &solver.private_prefix;
  CHECK(plan->scheduled == 4);
  CHECK(plan->offsets[0] == 0 && plan->offsets[1] == 2 && plan->offsets[2] == 4);
  /* LPT pairs one heavy (2 or 3) with one light (0 or 1) per worker. */
  const UF_long w0a = plan->columns[0], w0b = plan->columns[1];
  const UF_long w1a = plan->columns[2], w1b = plan->columns[3];
  CHECK(w0a < w0b && w1a < w1b);
  CHECK((llen[w0a] + llen[w0b]) == (llen[w1a] + llen[w1b]));
  free(plan->columns);
  free(plan->offsets);
  return 0;
}

static int check_panel_and_dense_prefix(void) {
  /* Verify 2-way supernode panel updates match scalar column-by-column updates,
     and verify dense L-prefix detection (after warmup) + contiguous scatter
     match indexed scatter bit-for-bit. */
  enum { N = 32, T = 7, TLEN = 12 };
  double l_storage[T][T + TLEN];
  double *l_values[T];
  UF_long tli[TLEN];
  int32_t tli32[TLEN];
  for (int i = 0; i < TLEN; ++i) {
    tli[i] = (UF_long)(T + 2 + i);
    tli32[i] = (int32_t)tli[i];
  }
  for (int c = 0; c < T; ++c) {
    l_values[c] = l_storage[c];
    const int len = (T - 1 - c) + TLEN;
    for (int r = 0; r < len; ++r) {
      l_storage[c][r] = 0.03 * ((c + 1) * (r + 2) % 13) - 0.15;
    }
  }
  double x_ref[N], ux_ref[T], x[N], ux[T];
  for (int i = 0; i < N; ++i) x_ref[i] = x[i] = 0.1 * (i + 1) - 1.2;
  for (int c = 0; c < T; ++c) {
    const double u = x_ref[c];
    x_ref[c] = 0.0;
    ux_ref[c] = u;
    int p = 0;
    for (int r = c + 1; r < T; ++r) x_ref[r] -= l_storage[c][p++] * u;
    for (int r = 0; r < TLEN; ++r) x_ref[tli[r]] -= l_storage[c][p++] * u;
  }
  kls_solver solver = {0};
  memset(ux, 0, sizeof(ux));
  CHECK(kls_snode_batch_consume_cached_apply(
    &solver, l_values, ux, 0, x, 0, 0, T, tli, tli32, TLEN) == T);
  for (int i = 0; i < T; ++i) CHECK(fabs(ux[i] - ux_ref[i]) < 1e-13);
  for (int i = 0; i < N; ++i) CHECK(fabs(x[i] - x_ref[i]) < 1e-13);

  enum { M = 24 };
  int32_t rows0[10] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 15};
  int32_t *li32[M] = {0};
  li32[0] = rows0;
  UF_long udep = 0, *uind[M] = {0}, block[M] = {0}, ranges[2] = {0, M};
  UF_long llen[M] = {0}, ulen[M] = {0};
  llen[0] = 10;
  ulen[1] = 1;
  uind[1] = &udep;
  trilinos_klu_l_numeric numeric = {0};
  trilinos_klu_l_symbolic symbolic = {0};
  numeric.Llen = llen;
  numeric.Ulen = ulen;
  symbolic.R = ranges;
  kls_solver s = {0};
  s.n = M;
  s.numeric = &numeric;
  s.symbolic = &symbolic;
  s.refactor_l_indices32 = li32;
  s.refactor_u_indices = uind;
  s.refactor_col_block = block;
  for (unsigned w = 0; w < 32u; ++w) {
    kls_build_l_dense_prefix(&s);
    CHECK(s.refactor_l_dense_prefix == NULL);
  }
  kls_build_l_dense_prefix(&s);
  CHECK(s.refactor_l_dense_prefix != NULL);
  CHECK(s.refactor_l_dense_prefix[0] == 9);
  double vals[10], x1[M], x2[M];
  for (int i = 0; i < 10; ++i) vals[i] = 0.25 * (i + 1);
  for (int i = 0; i < M; ++i) x1[i] = x2[i] = 1.5 * i;
  kls_scatter_dense_prefix(&s, x1, (UF_long)s.refactor_l_dense_prefix[0],
                           rows0, vals, 10, 2.5);
  kls_scatter_subtract_refactor_i32(&s, x2, rows0, vals, 10, 2.5);
  CHECK(memcmp(x1, x2, sizeof(x1)) == 0);
  free(s.refactor_l_dense_prefix);
  return 0;
}

static int check_padded_prefix(void) {
  enum { N = 80, WIDTH = 5, TAIL = 64 };
  UF_long run_of[N] = {0}, start[1], length[1] = {WIDTH};
  UF_long union_ptr[2] = {0, TAIL}, rows[TAIL], panel_ptr[1] = {0};
  UF_long ui[WIDTH] = {0, 1, 2, 3, 4};
  double panel[WIDTH * TAIL], x[N], expected[N], ux[WIDTH], eu[WIDTH];
  atomic_uint published[N];
  kls_solver solver = {0};
  solver.n = N;
  solver.padded_run_of = run_of;
  solver.padded_run_start = start;
  solver.padded_run_len = length;
  solver.padded_union_ptr = union_ptr;
  solver.padded_union_rows = rows;
  solver.padded_panel_ptr = panel_ptr;
  solver.padded_panel_values = panel;
  kls_egraph_refactor_shared shared = {0};
  shared.solver = &solver;
  shared.pipeline_done = published;
  shared.pipeline_generation = 1;
  atomic_init(&shared.stop, 0);
  for (int r = 0; r < TAIL; ++r) rows[r] = (UF_long)r + 1;
  for (int i = 0; i < WIDTH * TAIL; ++i) panel[i] = 0.001 * (i % 11);
  for (UF_long offset = 0; offset <= 8; offset += 8) {
    memset(run_of, 0, sizeof(run_of));
    start[0] = offset;
    for (int i = 0; i < N; ++i) atomic_init(&published[i], 0);
    for (int i = 0; i < WIDTH; ++i) run_of[offset + i] = 1;
    for (int i = 0; i < 3; ++i) atomic_store(&published[offset + i], 1);
    CHECK(kls_padded_batch_length(&solver, offset, 0, ui, 3, 0) == 3);
    CHECK(kls_padded_batch_length(&solver, offset, 0, ui, 2, 0) == 0);
    CHECK(kls_padded_batch_length(&solver, offset, 0, ui, 0, 0) == 0);
    ui[2] = 4;
    CHECK(kls_padded_batch_length(&solver, offset, 0, ui, 3, 0) == 0);
    ui[2] = 2;
    for (int i = 0; i < N; ++i) x[i] = expected[i] = i * 0.017;
    memset(ux, 0, sizeof(ux));
    memset(eu, 0, sizeof(eu));
    /* Consumer 3 and later run columns are unpublished. Waiting for the
       whole run would deadlock here; only producers 0..2 are required. */
    const kls_cached_batch_result result = kls_egraph_padded_consume(
      &shared, offset, 3, 0, ui, ux, 3, 0, x, 1);
    CHECK(!result.pending && result.consumed == 3);
    CHECK(kls_padded_run_consume(&solver, offset, 0, ui, eu, 3, 0, expected) == 3);
    CHECK(memcmp(x, expected, sizeof(x)) == 0);
    CHECK(memcmp(ux, eu, sizeof(ux)) == 0);
    atomic_store(&published[offset + 1], 0);
    atomic_store(&shared.stop, 1);
    const kls_cached_batch_result stopped = kls_egraph_padded_consume(
      &shared, offset, 3, 0, ui, ux, 3, 0, x, 1);
    CHECK(stopped.pending && stopped.consumed == 0);
    CHECK(memcmp(x, expected, sizeof(x)) == 0);
    CHECK(memcmp(ux, eu, sizeof(ux)) == 0);
    atomic_store(&shared.stop, 0);
  }
  return 0;
}

static int check_fusion(void) {
  enum { N = 160, C = 4 };
  kls_solver solver = {0};
  solver.n = N;
  solver.tuning.snode_min_batch = 2;
  solver.tuning.snode_min_batch_work = 16;
  kls_egraph_refactor_shared shared = {0};
  shared.solver = &solver;
  atomic_init(&shared.stop, 0);
  atomic_uint published[3];
  for (int c = 0; c < 3; ++c) atomic_init(&published[c], 1u);
  shared.pipeline_done = published;
  shared.pipeline_generation = 1u;
  UF_long u[3] = {0, 1, 2}, runs[N] = {3, 3, 3};
  int32_t u32[3] = {0, 1, 2};
  UF_long rows[3][N], lengths[3];
  UF_long *indices[3] = {rows[0], rows[1], rows[2]};
  double values[3][N], *lv[3] = {values[0], values[1], values[2]};
  double initial[C][N], x[C][N], expected[C][N];
  double ux[C][3], eu[C][3];
  const UF_long *ui[C] = {u, u, u, u};
  const int32_t *ui32[C] = {NULL, u32, NULL, u32};
  UF_long lens[C] = {3, 3, 3, 3}, positions[C] = {0};
  double *xv[C] = {x[0], x[1], x[2], x[3]};
  double *uv[C] = {ux[0], ux[1], ux[2], ux[3]};
  const int tails[] = {8, 65, 145};
  for (unsigned trial = 0; trial < 60; ++trial) {
    const int tail = tails[trial % 3];
    for (int c = 0; c < 3; ++c) {
      lengths[c] = (UF_long)(tail + 2 - c);
      for (UF_long r = 0; r < lengths[c]; ++r) {
        rows[c][r] = (UF_long)c + r + 1;
        values[c][r] = ((int)((r * 17 + trial * 13 + c) % 29) - 14) * 0.013;
      }
    }
    for (int c = 0; c < C; ++c) {
      for (int r = 0; r < N; ++r) initial[c][r] = (r - 21 + c) * 0.017;
    }
    memcpy(expected, initial, sizeof(initial));
    memset(eu, 0, sizeof(eu));
    for (int c = 0; c < C; ++c) {
      CHECK(kls_snode_batch_consume_cached(indices, lv, lengths, ui[c],
        ui32[c], eu[c], 3, 0, expected[c], 0, 3, runs, &shared, 1).consumed == 3);
    }
    memcpy(x, initial, sizeof(x));
    memset(ux, 0, sizeof(ux));
    CHECK(kls_snode_batch_consume_cached_pair(indices, lv, lengths,
      u, NULL, ux[0], 3, 0, x[0], u, u32, ux[1], 3, 0, x[1],
      0, 3, runs, &shared) == 3);
    CHECK(memcmp(x, expected, 2 * sizeof(x[0])) == 0);
    CHECK(memcmp(ux, eu, 2 * sizeof(ux[0])) == 0);
    for (int nc = 2; nc <= C; ++nc) {
      memcpy(x, initial, sizeof(x));
      memset(ux, 0, sizeof(ux));
      CHECK(kls_snode_batch_consume_cached_multi(indices, lv, lengths,
        nc, ui, ui32, uv, lens, positions, xv, 0, 3, runs, &shared) == 3);
      CHECK(memcmp(x, expected, (size_t)nc * sizeof(x[0])) == 0);
      CHECK(memcmp(ux, eu, (size_t)nc * sizeof(ux[0])) == 0);
    }
    /* A shorter partner must not silently change the other consumer's
       grouping. Rejection must leave both SPAs and U outputs untouched. */
    memcpy(x, initial, sizeof(x));
    memset(ux, 0, sizeof(ux));
    double saved_u[C][3];
    memcpy(saved_u, ux, sizeof(ux));
    CHECK(kls_snode_batch_consume_cached_pair(indices, lv, lengths,
      u, NULL, ux[0], 3, 0, x[0], u, u32, ux[1], 2, 0, x[1],
      0, 3, runs, &shared) == 0);
    lens[1] = 2;
    CHECK(kls_snode_batch_consume_cached_multi(indices, lv, lengths,
      C, ui, ui32, uv, lens, positions, xv, 0, 3, runs, &shared) == 0);
    lens[1] = 3;
    CHECK(memcmp(x, initial, sizeof(x)) == 0);
    CHECK(memcmp(ux, saved_u, sizeof(ux)) == 0);
    /* Combining consumers cannot promote individually ineligible work. */
    solver.tuning.snode_min_batch_work = (unsigned)(3 * tail + 1);
    CHECK(kls_snode_batch_consume_cached_pair(indices, lv, lengths,
      u, NULL, ux[0], 3, 0, x[0], u, u32, ux[1], 3, 0, x[1],
      0, 3, runs, &shared) == 0);
    CHECK(kls_snode_batch_consume_cached_multi(indices, lv, lengths,
      C, ui, ui32, uv, lens, positions, xv, 0, 3, runs, &shared) == 0);
    CHECK(memcmp(x, initial, sizeof(x)) == 0);
    CHECK(memcmp(ux, saved_u, sizeof(ux)) == 0);
    solver.tuning.snode_min_batch_work = 16;
    atomic_store(&published[1], 0u);
    const kls_cached_batch_result waiting = kls_snode_batch_try_cached(
      indices, lv, lengths, u, NULL, ux[0], 3, 0, x[0], 0, 3,
      runs, &shared, 1);
    CHECK(waiting.pending && waiting.consumed == 0u);
    atomic_store(&shared.stop, 1);
    const kls_cached_batch_result interrupted = kls_snode_batch_consume_cached(
      indices, lv, lengths, u, NULL, ux[0], 3, 0, x[0], 0, 3,
      runs, &shared, 1);
    CHECK(interrupted.pending && interrupted.consumed == 0u);
    atomic_store(&shared.stop, 0);
    const kls_cached_batch_result absent = kls_snode_batch_try_cached(
      indices, lv, lengths, u, NULL, ux[0], 1, 0, x[0], 0, 3,
      runs, &shared, 1);
    CHECK(!absent.pending && absent.consumed == 0u);
    CHECK(kls_snode_batch_consume_cached_pair(indices, lv, lengths,
      u, NULL, ux[0], 3, 0, x[0], u, u32, ux[1], 3, 0, x[1],
      0, 3, runs, &shared) == 0);
    CHECK(kls_snode_batch_consume_cached_multi(indices, lv, lengths,
      C, ui, ui32, uv, lens, positions, xv, 0, 3, runs, &shared) == 0);
    CHECK(memcmp(x, initial, sizeof(x)) == 0);
    CHECK(memcmp(ux, saved_u, sizeof(ux)) == 0);
    atomic_store(&published[1], 1u);
    const kls_cached_batch_result ready = kls_snode_batch_try_cached(
      indices, lv, lengths, u, NULL, ux[0], 3, 0, x[0], 0, 3,
      runs, &shared, 1);
    CHECK(!ready.pending && ready.consumed == 3u);
    CHECK(memcmp(x[0], expected[0], sizeof(x[0])) == 0);
    CHECK(memcmp(ux[0], eu[0], sizeof(ux[0])) == 0);
  }
  return 0;
}

int main(void) {
  enum { N = 128 };
  kls_solver solver = {0};
  solver.tuning.snode_min_batch = 2;
  solver.tuning.snode_min_batch_work = 16;
  UF_long ui[N], runs[N], lengths[N], row = 0;
  int32_t ui32[N];
  UF_long *indices[N];
  for (UF_long i = 0; i < N; ++i) {
    ui[i] = i;
    ui32[i] = (int32_t)i;
    runs[i] = N;
    lengths[i] = 32;
    indices[i] = &row;
  }
  /* Global run and pointer indices; block-relative U and length indices. */
  for (UF_long offset = 0; offset < 8; ++offset) {
    for (UF_long end = 0; end <= 70; ++end) {
      for (UF_long up = 0; up <= end; ++up) {
        for (UF_long limit = up; limit <= end + 1; ++limit) {
          UF_long expected = end - up;
          if (expected > KLS_SNODE_MAX_BATCH) expected = KLS_SNODE_MAX_BATCH;
          if (expected < 2 || up + expected > limit) expected = 0;
          const UF_long a = kls_snode_cached_batch_length(
            &solver, indices, lengths, ui, NULL, end, up, offset, limit, runs);
          const UF_long b = kls_snode_cached_batch_length(
            &solver, indices, lengths, NULL, ui32, end, up, offset, limit, runs);
          CHECK(a == expected && b == expected);
        }
      }
    }
  }
  /* A U gap ends the prefix, even when the producer run continues. */
  ui[3] = 5; ui32[3] = 5;
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    8, 0, 0, 8, runs) == 3);
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, NULL, ui32,
    8, 0, 0, 8, runs) == 3);
  /* Unequal consumer prefixes stay unequal: no common-prefix clipping. */
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    2, 0, 0, 8, runs) == 2);
  lengths[2] = 5;
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    8, 0, 0, 8, runs) == 0);
  lengths[2] = 6;
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    8, 0, 0, 8, runs) == 3);
  indices[2] = NULL;
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    8, 0, 0, 8, runs) == 0);
  indices[2] = &row;
  runs[0] = 1;
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    8, 0, 0, 8, runs) == 0);
  runs[0] = 2;
  CHECK(kls_snode_cached_batch_length(&solver, indices, lengths, ui, NULL,
    8, 0, 0, 8, runs) == 2);
  CHECK(check_fusion() == 0);
  CHECK(check_padded_prefix() == 0);
  CHECK(check_private_prefix() == 0);
  CHECK(check_component_prefix_contiguous() == 0);
  CHECK(check_component_prefix_lpt_fallback() == 0);
  CHECK(check_panel_and_dense_prefix() == 0);
  puts("EGraph cached batch structural and fusion contracts passed");
  return 0;
}
