#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "../src/kls.c"
#undef NDEBUG
#include <assert.h>
#include "kls_scaled_recovery_fixtures.h"

static void witness(size_t n,size_t nz,const int64_t *p,const int64_t *j,
    const double *a,const double *b) {
  double *x=malloc(2*(n+1)*sizeof(double));
  double *rhs=malloc(2*(n+1)*sizeof(double));
  double *updated=malloc(nz*sizeof(double));
  assert(x && rhs && updated);
  kls_options o;kls_default_options(&o);
  o.ordering=KLS_ORDERING_METIS;o.use_btf=0;o.threads=1;
  for(int mode=0;mode<3;++mode) {
    o.scale=mode==0?-1:mode==1?2:-2;
    kls_solver *s=NULL;assert(kls_create(&s)==KLS_OK);
    assert(kls_analyze_csr(s,KLS_INDEX_INT64,n,p,j,0,&o)==KLS_OK);
    assert(kls_factor(s,a)==KLS_OK);
    for(size_t i=0;i<n;++i) {rhs[i]=b[i];rhs[n+1+i]=2*b[i];}
    rhs[n]=rhs[2*n+1]=77;
    for(size_t i=0;i<2*(n+1);++i) x[i]=91;
    /* Stand in for a loaded numeric profile, after the incumbent factor. */
    if(mode==2) ++s->tuning.snode_min_batch;
    trilinos_klu_l_numeric *incumbent=s->numeric;
    int status=kls_solve(s,2,rhs,n+1,x,n+1);
    assert(s->numeric==incumbent);
    if(mode==0) {
      /* A fixed unscaled factor has no scaled recovery. Its answer misses
       * the plain rule only on rows that sit below one rounding unit of
       * their own scale, so the last-resort floor accepts it and stays
       * armed for this pattern. */
      assert(status==KLS_OK && !s->private_scaled_recovery);
      assert(s->componentwise_floor_active && s->componentwise_floor_accepts>0);
      assert(x[n]==91 && x[2*n+1]==91);
      int plain_rejected=0;
      for(int k=0;k<2;++k) {
        long double bound;
        plain_rejected+=kls_componentwise_certify(n,p,j,a,rhs+k*(n+1),
            x+k*(n+1),1,NULL,&bound)==0;
        assert(kls_componentwise_certify_floor(n,p,j,a,rhs+k*(n+1),
            x+k*(n+1),1,&bound)==1);
      }
      assert(plain_rejected>0);
      /* A new analysis disarms the floor. */
      assert(kls_analyze_csr(s,KLS_INDEX_INT64,n,p,j,0,&o)==KLS_OK);
      assert(!s->componentwise_floor_active);
      kls_destroy(s);continue;
    }
    assert(status==KLS_OK && x[n]==91 && x[2*n+1]==91);
    for(int k=0;k<2;++k) {
      long double bound;
      assert(kls_componentwise_certify(n,p,j,a,rhs+k*(n+1),x+k*(n+1),
          1,NULL,&bound)==1);
    }
    if(mode==1) {assert(!s->private_scaled_recovery);kls_destroy(s);continue;}
    kls_solver *retained=s->private_scaled_recovery;
    assert(s->private_scaled_recovery_builds==1);
    assert(retained && retained->common.scale==2 && retained->private_cold_trial);
    assert(retained->tuning.snode_min_batch==s->tuning.snode_min_batch);
    assert(!retained->private_scaled_recovery && s->options.scale==-2);
    /* Reuse only a factor, never a previous answer or RHS certificate. */
    assert(kls_solve(s,2,rhs,n+1,rhs,n+1)==KLS_OK);
    assert(s->private_scaled_recovery==retained && rhs[n]==77);
    memset(rhs,0,n*sizeof(double));
    /* Build A^T * ones from the public CSR input, independently of the
     * certificate snapshot's storage orientation. */
    for(size_t row=0;row<n;++row)
      for(int64_t k=p[row];k<p[row+1];++k)
        rhs[j[k]]+=a[k];
    assert(kls_solve_transpose(s,1,rhs,0,x,0)==KLS_OK);
    long double bound;
    assert(kls_componentwise_certify(n,p,j,a,rhs,x,0,NULL,&bound)==1);
    /* Failure in a later RHS cannot publish the earlier RHS or replace the
     * retained factor. Nonfinite input remains a failure under DEFAULT. */
    memcpy(rhs,b,n*sizeof(double));memcpy(rhs+n+1,b,n*sizeof(double));
    rhs[n+1]=NAN;
    for(size_t i=0;i<2*(n+1);++i) x[i]=91;
    assert(kls_solve(s,2,rhs,n+1,x,n+1)!=KLS_OK);
    for(size_t i=0;i<2*(n+1);++i) assert(x[i]==91);
    assert(s->private_scaled_recovery==retained);
    /* Public updates invalidate numeric validity but retain compatible analysis. */
    for(size_t i=0;i<nz;++i) updated[i]=2*a[i];
    assert(kls_refactor(s,updated)==KLS_OK && s->private_scaled_recovery==retained);
    assert(s->private_scaled_recovery_pending);
    for(size_t i=0;i<n;++i) rhs[i]=2*b[i];
    assert(kls_solve(s,1,rhs,0,x,0)==KLS_OK);
    assert(kls_componentwise_certify(n,p,j,updated,rhs,x,1,NULL,&bound)==1);
    assert(s->private_scaled_recovery==retained && !s->private_scaled_recovery_pending);
    assert(s->private_scaled_recovery_updates==1 && s->private_scaled_recovery_accepts==1);
    assert(s->private_scaled_recovery_builds==1);
    assert(kls_factor(s,a)==KLS_OK && s->private_scaled_recovery==retained);
    assert(s->private_scaled_recovery_pending);
    assert(kls_solve(s,1,b,0,x,0)==KLS_OK && s->private_scaled_recovery);
    assert(kls_analyze_csr(s,KLS_INDEX_INT64,n,p,j,0,&o)==KLS_OK);
    assert(!s->private_scaled_recovery);
    assert(kls_factor(s,a)==KLS_OK);
    assert(kls_refactor_solve(s,a,1,b,0,x,0)==KLS_OK);
    assert(kls_componentwise_certify(n,p,j,a,b,x,1,NULL,&bound)==1);
    kls_destroy(s);
  }
  free(x);free(rhs);free(updated);
}

int main(void) {
  witness(34,147,fixture_p0,fixture_j0,fixture_a0,fixture_b0);
  witness(58,349,fixture_p1,fixture_j1,fixture_a1,fixture_b1);
  puts("PASS scaled recovery: witnesses, multi-RHS, aliasing, transpose, epochs, rollback");
  return 0;
}
