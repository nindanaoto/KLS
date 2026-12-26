/* Full interval proof for a validated, duplicate-free row plan. Stable
 * scatter retains each row's CSC encounter order. Every elementary operation
 * below matches componentwise_certify_body, including its correction RHS.
 * No per-entry mark/coalescing arrays or residual scatter are needed. */
static int componentwise_workspace_overlaps(const double *work,size_t n,
    const void *input,size_t bytes) {
  if(!bytes) return 0;
  const uintptr_t w=(uintptr_t)work,i=(uintptr_t)input;
  const size_t size=2*n*sizeof(*work);
  if(size>UINTPTR_MAX-w || bytes>UINTPTR_MAX-i) return 1;
  return w<i+bytes && i<w+size;
}

/* -2 declines this optional traversal; the original full pass remains the
 * fallback. A finite upper on return zero still promises all n corrections. */
static int componentwise_interval_rows(const kls_componentwise_plan *plan,
    const int64_t *p,const int64_t *rows,const double *a,const double *b,
    const double *x,int transpose,long double *upper,double **correction) {
  *upper=INFINITY;
  if(!correction || !componentwise_plan_environment()) return -2;
  const size_t n=plan->n,nnz=(size_t)plan->nnz;
  /* The CSC pass reads all inputs before publishing corrections. Streaming
   * rows may publish sooner, so retain that pass for overlapping workspaces. */
  if(*correction &&
     (componentwise_workspace_overlaps(*correction,n,b,n*sizeof(*b)) ||
      componentwise_workspace_overlaps(*correction,n,x,n*sizeof(*x)) ||
      componentwise_workspace_overlaps(*correction,n,a,nnz*sizeof(*a)) ||
      componentwise_workspace_overlaps(*correction,n,p,(n+1)*sizeof(*p)) ||
      componentwise_workspace_overlaps(*correction,n,rows,nnz*sizeof(*rows)))) return -2;
  if(!*correction) {
    *correction=malloc(2*n*sizeof(**correction));
    if(!*correction) return -1;
  }
  const long double tolerance=interval_outward(
      1.0L/KLS_COMPONENTWISE_TOLERANCE_DENOMINATOR,-INFINITY);
  long double maximum=0;
  int accepted=1,correction_valid=1;
  for(size_t row=0;row<n;++row) {
    volatile long double bi=(long double)b[row],xi=(long double)x[row];
    if(!isfinite(bi) || !isfinite(xi)) return 0;
    long double lo=bi,hi=bi,den=fabsl(bi);
    const size_t first=transpose?(size_t)p[row]:plan->rowptr[row];
    const size_t last=transpose?(size_t)p[row+1]:plan->rowptr[row+1];
    for(size_t k=first;k<last;++k) {
      const size_t at=transpose?k:(size_t)plan->positions[k];
      const size_t col=transpose?(size_t)rows[k]:(size_t)plan->columns[k];
      volatile long double av=(long double)a[at],xv=(long double)x[col];
      if(!isfinite(av)) return 0;
      if(xv==0 || av==0) continue;
      const long double pl=interval_outward(av*xv,-INFINITY);
      const long double ph=interval_outward(av*xv,INFINITY);
      if(!isfinite(pl) || !isfinite(ph)) return 0;
      lo=interval_outward(lo-ph,-INFINITY);
      hi=interval_outward(hi-pl,INFINITY);
      const long double lower=pl>0?pl:(ph<0?-ph:0);
      if(lower>0) {
        const long double next=interval_outward(den+lower,-INFINITY);
        den=next>0?next:0;
      }
    }
    if(!isfinite(lo) || !isfinite(hi) || !isfinite(den)) return 0;
    const long double left=fabsl(lo),right=fabsl(hi);
    const long double error=left>right?left:right;
    const long double midpoint=lo/2+hi/2;
    if(!isfinite(midpoint) || fabsl(midpoint)>DBL_MAX) correction_valid=0;
    else (*correction)[row]=(double)midpoint;
    if(error==0) continue;
    if(den==0) {maximum=INFINITY;accepted=0;continue;}
    const long double ratio=interval_outward(error/den,INFINITY);
    if(ratio>maximum) maximum=ratio;
    if(error>interval_outward(tolerance*den,-INFINITY)) accepted=0;
  }
  *upper=(!accepted && !correction_valid)?INFINITY:maximum;
  return accepted;
}

/* Fast parallel rejection-and-correction pass for verdict_only mode after the
 * accumulated row proof has already rejected.  Returns:
 *   0  when at least one row is mathematically proved to exceed tolerance
 *      (|r_exact| >= |r|-error > tol_up*(m+error) >= tol*S_exact) and every
 *      row produced a finite double correction RHS in (*correction)[0..n-1];
 *  -1  on allocation failure;
 *  -2  to fall back to the exact per-nonzero interval pass (e.g., boundary
 *      rows where accumulated error could straddle tolerance, nonfinite/overflow
 *      entries, or overlapping workspace).
 * This helper NEVER returns 1 (acceptance), so it cannot weaken soundness. */
typedef struct {
  int environment, fallback, definite_reject;
  long double max_reject_upper;
} componentwise_verdict_reject_result;

typedef struct {
  const kls_componentwise_plan *plan;
  const int64_t *p, *rows;
  const double *a, *b, *x;
  double *correction;
  int transpose, threads;
  long double tolerance_up;
  componentwise_verdict_reject_result *results;
} componentwise_verdict_reject_job;

static void componentwise_verdict_reject_range(
    const kls_componentwise_plan *plan, size_t first, size_t last,
    const int64_t *p, const int64_t *rows, const double *a, const double *b,
    const double *x, double *correction, int transpose,
    long double tolerance_up, componentwise_verdict_reject_result *out) {
  out->environment = componentwise_plan_environment();
  out->fallback = 0;
  out->definite_reject = 0;
  out->max_reject_upper = 0.0L;
  if (!out->environment) return;
  const unsigned saved_csr = _mm_getcsr();
  _mm_setcsr(saved_csr & ~((1u << 15) | (1u << 6)));
  for (size_t row = first; row < last; ++row) {
    const long double bi = (long double)b[row];
    const long double xi = (long double)x[row];
    if (!isfinite(bi) || !isfinite(xi)) { out->fallback = 1; break; }
    long double r = bi, m = fabsl(bi);
    const size_t rfirst = transpose ? (size_t)p[row] : plan->rowptr[row];
    const size_t rlast  = transpose ? (size_t)p[row + 1] : plan->rowptr[row + 1];
    for (size_t k = rfirst; k < rlast; ++k) {
      const size_t at  = transpose ? k : (size_t)plan->positions[k];
      const size_t col = transpose ? (size_t)rows[k] : (size_t)plan->columns[k];
      const long double prod = (long double)a[at] * (long double)x[col];
      r -= prod;
      m += fabsl(prod);
    }
    const long double abs_r = fabsl(r);
    if (!isfinite(r) || !isfinite(m) || abs_r > (long double)DBL_MAX) {
      out->fallback = 1; break;
    }
    correction[row] = (double)r;
    const long double c =
      4.0L * ((long double)(rlast - rfirst) + 1.0L) * LDBL_EPSILON;
    if (c <= 0.25L) {
      const long double error = interval_outward(c * m, INFINITY);
      if (abs_r > error) {
        const long double r_lo = interval_outward(abs_r - error, -INFINITY);
        const long double m_hi = interval_outward(m + error, INFINITY);
        if (m_hi == 0.0L ||
            r_lo > interval_outward(tolerance_up * m_hi, INFINITY)) {
          const long double r_hi = interval_outward(abs_r + error, INFINITY);
          const long double m_lo = interval_outward(m - error, -INFINITY);
          if (!(m_lo > 0.0L)) { out->fallback = 1; break; }
          const long double ratio = interval_outward(r_hi / m_lo, INFINITY);
          if (!isfinite(ratio)) { out->fallback = 1; break; }
          out->definite_reject = 1;
          if (ratio > out->max_reject_upper) out->max_reject_upper = ratio;
        }
      }
    }
  }
  _mm_setcsr(saved_csr);
}

static void componentwise_verdict_reject_worker(void *opaque, int tid) {
  componentwise_verdict_reject_job *job = opaque;
  if (tid < 0 || tid >= job->threads) return;
  const size_t q = job->plan->n / (size_t)job->threads;
  const size_t r = job->plan->n % (size_t)job->threads;
  const size_t first = q * (size_t)tid + (r < (size_t)tid ? r : (size_t)tid);
  const size_t last  = first + q + ((size_t)tid < r);
  componentwise_verdict_reject_range(
      job->plan, first, last, job->p, job->rows, job->a, job->b, job->x,
      job->correction, job->transpose, job->tolerance_up, job->results + tid);
}

static int componentwise_verdict_fast_rejection_rows(
    const kls_componentwise_plan *plan, int threads,
    const int64_t *p, const int64_t *rows, const double *a, const double *b,
    const double *x, int transpose, long double *upper, double **correction) {
  *upper = INFINITY;
  if (!correction || !componentwise_plan_environment()) return -2;
  const size_t n = plan->n, nnz = (size_t)plan->nnz;
  if (*correction &&
      (componentwise_workspace_overlaps(*correction, n, b, n * sizeof(*b)) ||
       componentwise_workspace_overlaps(*correction, n, x, n * sizeof(*x)) ||
       componentwise_workspace_overlaps(*correction, n, a, nnz * sizeof(*a)) ||
       componentwise_workspace_overlaps(*correction, n, p, (n + 1) * sizeof(*p)) ||
       componentwise_workspace_overlaps(*correction, n, rows, nnz * sizeof(*rows))))
    return -2;
  if (!*correction) {
    *correction = malloc(2 * n * sizeof(**correction));
    if (!*correction) return -1;
  }
  const long double tolerance_up = interval_outward(
      1.0L / KLS_COMPONENTWISE_TOLERANCE_DENOMINATOR, INFINITY);
  const int dir_choice = plan->direction[transpose].choice;
  const int use_parallel =
      threads > 1 && plan->executor != NULL && dir_choice >= 0;
  int environment = 1, fallback = 0, definite_reject = 0;
  long double max_reject_upper = 0.0L;
  if (use_parallel) {
    if ((size_t)threads > SIZE_MAX / sizeof(componentwise_verdict_reject_result))
      return -2;
    componentwise_verdict_reject_result *results =
        calloc((size_t)threads, sizeof(*results));
    if (!results) return -2;
    componentwise_verdict_reject_job job = {
        plan, p, rows, a, b, x, *correction, transpose, threads,
        tolerance_up, results};
    const int completed = plan->executor(
        plan->executor_context, componentwise_verdict_reject_worker,
        &job, threads);
    for (int tid = 0; tid < threads; ++tid) {
      environment &= results[tid].environment;
      fallback |= results[tid].fallback;
      definite_reject |= results[tid].definite_reject;
      if (results[tid].max_reject_upper > max_reject_upper)
        max_reject_upper = results[tid].max_reject_upper;
    }
    free(results);
    if (!completed) return -2;
  } else {
    componentwise_verdict_reject_result res;
    componentwise_verdict_reject_range(
        plan, 0, n, p, rows, a, b, x, *correction, transpose,
        tolerance_up, &res);
    environment = res.environment;
    fallback = res.fallback;
    definite_reject = res.definite_reject;
    max_reject_upper = res.max_reject_upper;
  }
  if (!environment || fallback || !definite_reject || !isfinite(max_reject_upper))
    return -2;
  *upper = max_reject_upper;
  return 0;
}
