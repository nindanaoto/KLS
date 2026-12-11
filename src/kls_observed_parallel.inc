/* Complete-call consultation. Speculative success is never a caller answer.
   Whether a parallel engine pays is a property of the matrix and the machine,
   not of who checks accuracy: an application-managed caller gets the same
   consultation, and each speculative candidate is still certified below
   against the retained operator before it can be compared or retained. */
static int kls_observed_parallel_capable(const kls_solver *s) {
  return s && s->symbolic && s->numeric &&
    (s->accuracy_policy==KLS_ACCURACY_COMPONENTWISE_BACKWARD_ERROR ||
     s->accuracy_policy==KLS_ACCURACY_APPLICATION_MANAGED) &&
    s->options.backend==KLS_BACKEND_AUTO && s->options.threads>1 &&
    s->options.expected_refactorizations<=0 && s->options.expected_solves<=0 &&
    !kls_kernel_tuning_overridden(s) &&
    s->n>=(UF_long)s->tuning.egraph_min_size &&
    s->common.flops>0 &&
    (s->common.scale>0)==(s->numeric->Rs!=NULL) &&
    s->row_perm==NULL && s->user_col_perm==NULL &&
    s->row_scale==NULL && s->col_scale==NULL &&
    !s->dense_tail_cols && !s->numeric_is_predicted &&
    !s->numeric_needs_refinement && !s->tight_tol_refine &&
    !s->pivot_nudge_count && !s->common.kls_perturb_count &&
    !s->in_solve_refinement && !s->private_scaled_recovery &&
    !s->factor_preps_deferred && !s->prestatic_deferred &&
    !s->rowmatch_deferred && !s->metis_race_deferred &&
    !s->auto_scale_deferred && !s->tight_pivot_deferred &&
    !s->pts_build_deferred && !s->generic_nd_portfolio_selected &&
    s->unchanged_refactor_state<0 &&
    !s->snb && s->lean_choice<0 && s->lean_probe_arm<=0 &&
    !s->row_refactor_values_ready && !s->row_refactor_values_dirty &&
    !s->row_accept_pending_side && !s->lean_reaudit_pending_side &&
    (s->observed_parallel.choice == 2 ||
     (!s->refactor_l_packed_valid && !s->refactor_u_packed_valid)) &&
    s->solve_contract_probe>=1 && s->solve_contract_probe<=2 &&
    s->transpose_cycle.choice<=0 && !s->transpose_cycle.active &&
    s->private_original_valid &&
    private_original_operator_input_order(s->private_original) &&
    !getenv("KLS_EGRAPH_REFACTOR_FLOOR") &&
    !getenv("KLS_DISABLE_EGRAPH_REFACTOR") &&
    !getenv("KLS_DISABLE_OBSERVED_PARALLEL") &&
    !kls_row_refactor_env_enabled();
}

/* The serial incumbent a candidate is compared with: the mapped refactor,
   or the vendor refactor a row-scaled factor uses. */
static int kls_observed_parallel_incumbent_path(const kls_solver *s) {
  return s->stats.last_refactor_path==KLS_REFACTOR_PATH_MAPPED ||
    (s->common.scale>0 && s->stats.last_refactor_path==KLS_REFACTOR_PATH_KLU);
}

/* Whole extra cost of a first (crew-starting) candidate, in nanoseconds: the
   last one measured in this process, or the tuning default before any. */
static _Atomic uint64_t kls_observed_parallel_startup_ns;
static double kls_observed_parallel_startup(void) {
  const uint64_t ns=atomic_load_explicit(&kls_observed_parallel_startup_ns,
      memory_order_relaxed);
  return ns?(double)ns*1e-9:KLS_OBSERVED_PARALLEL_STARTUP_SECONDS;
}

/* All refactor work over the work on the longest chain of updates that must
   follow one another, from the retained factor's U pattern and with the same
   per-column work the schedule uses. A column is finished one step after the
   last of its updates, and an update by column j can start once j is
   finished; updates of one column by different columns are counted as free
   to overlap, which a pipelined engine approaches and which keeps this an
   upper bound. Blocks are independent of one another. Zero when
   unavailable. */
static double kls_observed_parallel_dependency_speedup(const kls_solver *s) {
  if(!s || !s->symbolic || !s->numeric || !s->symbolic->R ||
      !s->numeric->LUbx || !s->numeric->Uip || !s->numeric->Ulen ||
      !s->numeric->Llen || !s->n) return 0;
  double *path=(double *)malloc((size_t)s->n*sizeof(*path));
  if(!path) return 0;
  double total=0,longest=0;
  for(UF_long block=0;block<s->symbolic->nblocks;++block) {
    const UF_long k1=s->symbolic->R[block],k2=s->symbolic->R[block+1u];
    if(k1>k2 || k2>s->n) {free(path);return 0;}
    const UF_long nk=k2-k1;
    if(nk<=1u) {
      if(nk==1u) {total+=1.0;if(longest<1.0) longest=1.0;}
      continue;
    }
    double *lu=(double *)s->numeric->LUbx[block];
    if(!lu) {free(path);return 0;}
    const UF_long *uip=s->numeric->Uip+k1,*ulen=s->numeric->Ulen+k1;
    for(UF_long k=0;k<nk;++k) {
      UF_long *ui=NULL;double *ux=NULL;UF_long len=0;
      kls_klu_get_pointer(lu,uip,ulen,k,&ui,&ux,&len);
      double work=1.0,before=0;
      for(UF_long p=0;p<len;++p) {
        const UF_long dep=ui[p];
        if(dep>=k) {free(path);return 0;}
        const double step=1.0+(double)s->numeric->Llen[k1+dep];
        if(path[k1+dep]+step>before) before=path[k1+dep]+step;
        work+=step;
      }
      path[k1+k]=before+1.0;total+=work;
      if(path[k1+k]>longest) longest=path[k1+k];
    }
  }
  free(path);
  return longest>0 && isfinite(total)?total/longest:0;
}

typedef struct {
  unsigned epoch;
  int observed,changed,sampled,candidate_ok,timed_out;
  double candidate_seconds,extra,incumbent_start;
} kls_observed_parallel_call;

static void kls_observed_parallel_restore_native(kls_solver *s) {
  kls_sync_authoritative_packed_l_values(s);
  kls_sync_authoritative_packed_u_values(s);
  s->refactor_l_packed_valid=0;s->refactor_u_packed_valid=0;
}

__attribute__((noinline))
static kls_observed_parallel_call kls_observed_parallel_before(kls_solver *s,
    const double *values,int64_t nrhs,const double *b,double *x) {
  kls_observed_parallel_call call={0};
  if(s && (s->native_i16_policy.active || s->snb_auto.choice>0))return call;
  kls_observed_parallel_state *g=&s->observed_parallel;
  if(nrhs!=1 || !kls_observed_parallel_capable(s)) {
    if(g->choice>0 || g->retry_pending) {
      g->choice=-1;g->retry_pending=0;kls_observed_parallel_restore_native(s);
      destroy_egraph_refactor_pool(s);free_refactor_schedule(s);
    }
    return call;
  }
  if(g->choice==2) {
    call.epoch=s->observed_parallel_epoch;call.observed=2;return call;
  }
  if(!kls_observed_parallel_incumbent_path(s)) return call;
  if(g->choice<0) {
    /* Declined, but perhaps not for good: keep the clock running. */
    if(!(g->reopen>0)) return call;
    call.epoch=s->observed_parallel_epoch;call.observed=3;
    if(!kls_observed_parallel_due(g)) return call;
  }
  call.epoch=s->observed_parallel_epoch;
  /* The snapshot is used solely to classify observed workload. It never
     proves factor validity, a solve, nonsingularity or accuracy. Most changed
     inputs differ early; exact repeats contribute no exploration funding. */
  call.changed=s->private_original->nnz==(size_t)s->nnz &&
    s->private_original->values && memcmp(values,s->private_original->values,
                                        (size_t)s->nnz*sizeof(double))!=0;
  g->startup=kls_observed_parallel_startup();
  g->prior=s->stats.analysis_seconds+s->stats.factor_seconds;
  g->crew=(int)s->options.threads;
  g->dispatch=KLS_OBSERVED_PARALLEL_DISPATCH_SECONDS;
  if(call.observed==3) {
    if(!call.changed || !kls_observed_parallel_reopen(g)) return call;
  }
  call.observed=1;
  if(call.changed && !g->choice && g->cycles>=8 && !(g->speedup>0)) {
    /* One pass over the factor pattern, paid from the same allowance. */
    const double begin=kls_now_seconds();
    g->speedup=kls_observed_parallel_dependency_speedup(s);
    if(!(g->speedup>0)) g->speedup=(double)g->crew;
    g->spent+=kls_now_seconds()-begin;
  }
  if(!call.changed || !kls_observed_parallel_start(g)) return call;
  /* A process-level engine override is an explicit policy. Collection may
     precede the funding threshold, but no competing consultation starts. */
  extern char **environ;
  for(char **entry=environ;entry && *entry;++entry)
    if(strncmp(*entry,"KLS_",4)==0) {g->choice=-1;return call;}
  if(fegetround()!=FE_TONEAREST) {g->choice=-1;return call;}
  const double start=kls_now_seconds();
  const double prior_spent=g->spent;
  const int first=!kls_observed_parallel_priced(g) && !g->retry_pending;
  const double budget=kls_observed_parallel_preparation_budget(g);
  const int retained_retry=g->retry_pending && s->egraph_pool && s->refactor_level_ptr;
  /* The confirming sample waits for funding; the first one never does. Its
     whole extra cost must stay inside the allowance or the record is void:
     one cycle bounds the candidate (its deadline), a second covers its
     validation and the restoration of the incumbent representation. */
  if(!kls_observed_parallel_funded(g,budget)) return call;
  g->active=1;g->deadline=start+(retained_retry?fmax(budget,g->cycle):budget);
  /* The complete plan and joined pool survived a deadline, not a layout
     change. The actual refactor still revalidates every map/cache under its
     numeric deadline; only duplicate preparation is avoided here. */
  int ready=(retained_retry || (budget>0 && kls_build_refactor_schedule(s))) &&
    kls_egraph_refactor_is_eligible(s);
  g->spent+=kls_now_seconds()-start;
  const double remaining=g->limit-g->spent;
  if(ready && remaining>=g->cycle &&
      call.epoch==s->observed_parallel_epoch) {
    const double trial_start=kls_now_seconds();
    /* The very first candidate also faults in the engine's representation.
       Cut off at one incumbent cycle it usually dies a few tens of
       microseconds short, and the abandoned work plus the serial redo cost
       more than letting it finish; half a cycle of the four-cycle reserve
       that funded this start covers the difference. Later candidates are
       warm and keep the one-cycle bound. */
    const double bound=kls_observed_parallel_priced(g)?g->cycle:1.5*g->cycle;
    g->deadline=trial_start+remaining;g->bound=fmin(bound,remaining);
    int status=kls_refactor_solve_impl(s,values,1,b,0,x,0);
    /* The comparison must price what a retained candidate will cost. An
       application-managed caller pays no certificate afterwards, so the one
       that validates this speculative candidate is exploration cost (charged
       to the budget through call.extra below), not candidate time. */
    const double kernel_seconds=kls_now_seconds()-trial_start;
    status=private_componentwise_finish(s,0,1,b,x,0,status);
    call.candidate_seconds=
      s->accuracy_policy==KLS_ACCURACY_APPLICATION_MANAGED?kernel_seconds:
      kls_now_seconds()-trial_start;
    call.sampled=1;
    call.candidate_ok=status==KLS_OK &&
      call.epoch==s->observed_parallel_epoch &&
      s->stats.last_refactor_path==KLS_REFACTOR_PATH_EGRAPH &&
      !s->numeric_is_predicted && !s->numeric_needs_refinement &&
      !s->private_scaled_recovery && !s->pivot_nudge_count &&
      !s->common.kls_perturb_count;
    const int deadline=s->egraph_pool &&
      atomic_load_explicit(&s->egraph_pool->shared.trial_deadline_hit,memory_order_acquire) &&
      !atomic_load_explicit(&s->egraph_pool->active_workers,memory_order_acquire);
    if(s->egraph_pool) kls_idle_gap_hold(&s->egraph_pool->idle_gap);
    kls_observed_parallel_restore_native(s);
    if(status==KLS_OK && !call.candidate_ok && deadline && s->refactor_level_ptr &&
       call.epoch==s->observed_parallel_epoch && kls_observed_parallel_capable(s) &&
       !kls_observed_parallel_defer_deadline(g))
      /* The refunded retry is spent. A candidate cut off at its bound was
         correct but no faster than the incumbent: that is a lost comparison,
         judged like one that finished late, not a failed one. */
      call.timed_out=1;
  } else if(ready && call.epoch==s->observed_parallel_epoch)
    /* Preparation used up the budget: a cost, not a verdict. */
    kls_observed_parallel_decline(g);
  else g->choice=-1;
  g->deadline=0;g->bound=0;g->active=2;
  call.extra=kls_now_seconds()-start;
  /* Full extra work, including setup, numeric, snapshot, solve and proof,
     is charged even on failed or timed-out trials. */
  if(call.epoch==s->observed_parallel_epoch) {
    g->spent=prior_spent+call.extra;
    if(call.sampled && call.extra>g->price) g->price=call.extra;
    if(call.sampled && first && call.extra>0 && call.extra<1.0)
      atomic_store_explicit(&kls_observed_parallel_startup_ns,
          (uint64_t)(call.extra*1e9),memory_order_relaxed);
  }
  call.incumbent_start=kls_now_seconds();
  return call;
}

__attribute__((noinline))
static void kls_observed_parallel_after(kls_solver *s,
    kls_observed_parallel_call call,int status) {
  kls_observed_parallel_state *g=&s->observed_parallel;
  const int stable=call.epoch==s->observed_parallel_epoch;
  if(g->choice>0 && s->egraph_pool) kls_idle_gap_hold(&s->egraph_pool->idle_gap);
  if(call.incumbent_start) {
    const double incumbent=kls_now_seconds()-call.incumbent_start;
    if(stable && call.sampled)
      (void)kls_observed_parallel_record(g,
          (call.candidate_ok || call.timed_out) && status==KLS_OK &&
          kls_observed_parallel_incumbent_path(s),
          call.timed_out?fmax(call.candidate_seconds,incumbent):
            call.candidate_seconds,incumbent);
    else if(g->choice==1) g->choice=-1;
    if(!stable || status!=KLS_OK ||
       (g->retry_pending && !kls_observed_parallel_incumbent_path(s)))g->choice=-1;
    g->active=0;
    s->stats.refactor_seconds+=call.extra;
    if(g->choice<0) {
      g->retry_pending=0;
      const double cleanup_start=kls_now_seconds();
      destroy_egraph_refactor_pool(s);
      free_refactor_schedule(s);
      const double cleanup_seconds=kls_now_seconds()-cleanup_start;
      g->spent+=cleanup_seconds;s->stats.refactor_seconds+=cleanup_seconds;
    }
  }
  if(call.observed==3) {
    if(stable) kls_observed_parallel_wait(g,status==KLS_OK &&
        kls_observed_parallel_incumbent_path(s),
        s->stats.refactor_seconds+s->stats.solve_seconds);
    return;
  }
  if(call.observed==2) {
    /* A retained engine keeps being measured at the caller's own rhythm. */
    if(stable && kls_observed_parallel_audit(g,status==KLS_OK &&
          s->stats.last_refactor_path==KLS_REFACTOR_PATH_EGRAPH,
          s->stats.refactor_seconds+s->stats.solve_seconds)) {
      kls_observed_parallel_restore_native(s);
      destroy_egraph_refactor_pool(s);free_refactor_schedule(s);
    }
    return;
  }
  if(call.observed && stable && !call.incumbent_start) {
    const int clean=status==KLS_OK && kls_observed_parallel_capable(s) &&
      kls_observed_parallel_incumbent_path(s);
    kls_observed_parallel_observe(g,call.changed,clean,
        s->stats.refactor_seconds+s->stats.solve_seconds);
    if(call.changed) kls_observed_parallel_fund(g,clean,
        s->stats.refactor_seconds+s->stats.solve_seconds);
    if(!clean) kls_observed_parallel_invalidate(s);
  }
}

/* Keep optional consultation and its recovery out of the public entry point.
   Inlining speculative numeric work here needlessly enlarges every call's
   instruction footprint, including small serial solves. */
__attribute__((noinline))
static int kls_observed_parallel_refactor_solve(kls_solver *s,
    const double *values,int64_t nrhs,double *b,double *x,int owns_rhs) {
  const kls_observed_parallel_call call=
    kls_observed_parallel_before(s,values,nrhs,b,x);
  int status;
  if(call.incumbent_start && !s->numeric && s->symbolic) {
    status=kls_factor(s,values);
    if(status==KLS_OK) status=kls_solve(s,nrhs,b,0,x,0);
  } else status=private_refactor_solve_body(s,values,nrhs,b,0,x,0);
  status=private_caller_finish_storage(s,0,nrhs,b,x,0,status,owns_rhs);
  kls_observed_parallel_after(s,call,status);
  return status;
}
