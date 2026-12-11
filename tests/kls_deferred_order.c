/* Deferred minimum-fill candidate: once a caller's refactorizations have
   funded it, the matrix is analyzed again with the candidate ordering; the
   result is kept only when predicted work falls, and either way the solver
   keeps answering the caller's systems. */
#include "../src/kls.c"
#undef NDEBUG
#include <assert.h>

#define G 40
#define N (G*G)
static int64_t cp[N+1],ri[5*N];
static double av[5*N],rhs[N],sol[N];
static void grid(double shift) {
  int64_t nz=0;
  for(int c=0;c<N;++c) {
    const int i=c/G,j=c%G;
    cp[c]=nz;
    if(i>0){ri[nz]=c-G;av[nz++]=-1.0;}
    if(j>0){ri[nz]=c-1;av[nz++]=-1.0;}
    ri[nz]=c;av[nz++]=4.0+shift+1e-3*(c%7);
    if(j<G-1){ri[nz]=c+1;av[nz++]=-1.0;}
    if(i<G-1){ri[nz]=c+G;av[nz++]=-1.0;}
  }
  cp[N]=nz;
}
static double residual(void) {
  double worst=0;
  static double r[N];
  for(int i=0;i<N;++i)r[i]=rhs[i];
  for(int c=0;c<N;++c)
    for(int64_t k=cp[c];k<cp[c+1];++k)r[ri[k]]-=av[k]*sol[c];
  for(int i=0;i<N;++i)if(fabs(r[i])>worst)worst=fabs(r[i]);
  return worst;
}
static void cycle(kls_solver *s,double shift) {
  grid(shift);
  assert(kls_refactor_solve(s,av,1,rhs,0,sol,0)==KLS_OK);
  assert(residual()<1e-9);
}
int main(void) {
  for(int i=0;i<N;++i)rhs[i]=1.0+0.01*i;
  for(int pass=0;pass<2;++pass) {
    kls_solver *s=NULL;
    kls_options o;
    kls_default_options(&o);
    o.threads=1;
    /* Pass 1 starts from the candidate's own ordering, so the trial cannot
       find a tenth less work and must rebuild what it started from. */
    if(pass)o.ordering=KLS_ORDERING_AMF3;
    assert(kls_create(&s)==KLS_OK);
    assert(kls_set_accuracy_policy(s,KLS_ACCURACY_APPLICATION_MANAGED)==KLS_OK);
    grid(0.0);
    assert(kls_analyze_csc(s,KLS_INDEX_INT64,N,cp,ri,0,&o)==KLS_OK);
    assert(kls_factor(s,av)==KLS_OK);
    const kls_ordering before=s->stats.selected_ordering;
    const double flops=s->stats.estimated_flops;
    const void *numeric_before=s->numeric;
    cycle(s,0.1);
    /* Not funded yet: nothing happens however often the caller returns. */
    s->deferred_order_state=1;
    s->deferred_order_setup=1e9;
    cycle(s,0.2);
    assert(s->deferred_order_state==1 && s->deferred_order_observed>0.0);
    assert(!s->fast_lane_armed);
    /* Funded: the trial runs once, on the next call. */
    s->deferred_order_setup=1e-12;
    cycle(s,0.3);
    assert(s->deferred_order_state==2);
    if(s->stats.selected_ordering!=before)
      assert(s->stats.estimated_flops<=0.90*flops);
    else {
      assert(s->stats.estimated_flops<=1.0001*flops && s->stats.estimated_flops>=0.9999*flops);
      assert(s->numeric==numeric_before);
    }
    if(pass)assert(s->stats.selected_ordering==before && s->numeric==numeric_before);
    for(int k=0;k<20;++k)cycle(s,0.4+0.01*k);
    assert(s->deferred_order_state==2);
    kls_destroy(s);
  }
  /* Parallel deferred ordering verifies steady-state per-call time:
     pass 0 simulates a faster candidate (kept), pass 1 simulates a slower
     candidate (reverted cleanly to incumbent). */
  for(int revert=0;revert<2;++revert) {
    kls_solver *s=NULL;
    kls_options o;
    kls_default_options(&o);
    o.threads=2;
    assert(kls_create(&s)==KLS_OK);
    assert(kls_set_accuracy_policy(s,KLS_ACCURACY_APPLICATION_MANAGED)==KLS_OK);
    grid(0.0);
    assert(kls_analyze_csc(s,KLS_INDEX_INT64,N,cp,ri,0,&o)==KLS_OK);
    assert(kls_factor(s,av)==KLS_OK);
    const kls_ordering before=s->stats.selected_ordering;
    cycle(s,0.1);
    s->deferred_order_state=1;
    s->deferred_order_setup=1e-12;
    s->deferred_order_observed=1.0;
    s->deferred_order_calls=96u;
    s->deferred_order_steady_calls=32u;
    s->deferred_order_steady_seconds=revert ? 1e-6 : 32.0;
    cycle(s,0.2);
    if(s->deferred_order_state==3) {
      s->deferred_order_calls=144u;
      s->deferred_order_steady_calls=64u;
      s->deferred_order_steady_seconds=revert ? 64.0 : 1e-6;
      cycle(s,0.3);
      assert(s->deferred_order_state==2);
      if(revert) assert(s->stats.selected_ordering==before);
      else assert(s->stats.selected_ordering==KLS_ORDERING_AMF3);
    } else {
      assert(s->deferred_order_state==2);
    }
    for(int k=0;k<10;++k)cycle(s,0.4+0.01*k);
    kls_destroy(s);
  }
  return 0;
}
