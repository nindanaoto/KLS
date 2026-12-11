/* Gap-predicted worker polling: extended polling is granted only after a
   full history of short gaps, is bounded by that history, and is withdrawn
   by one long gap; long gaps that repeat get bounded polling windows. */
#include "../src/kls.c"
#undef NDEBUG
#include <assert.h>

static void feed(kls_idle_gap *g,uint64_t gap_ns) {
  g->last_finish_ns=kls_idle_gap_now()-gap_ns;
  kls_idle_gap_dispatch(g);
}
int main(void) {
  kls_idle_gap g={0};
  uint64_t start=0;unsigned tick=0;
  kls_idle_gap_dispatch(&g);                    /* no finish seen yet */
  assert(!atomic_load(&g.budget_ns) && !g.count);
  assert(!kls_idle_gap_poll(&g,&start,&tick));
  for(int i=0;i<KLS_IDLE_GAP_HISTORY-1;++i) {
    feed(&g,1000000);
    assert(!atomic_load(&g.budget_ns));         /* history not yet full */
  }
  feed(&g,1000000);
  const uint64_t budget=atomic_load(&g.budget_ns);
  assert(budget>=1500000 && budget<=3000000);
  /* A worker polls for about the budget and then gives up. */
  const uint64_t begin=kls_idle_gap_now();
  unsigned long polls=0;
  while(kls_idle_gap_poll(&g,&start,&tick))++polls;
  const uint64_t waited=kls_idle_gap_now()-begin;
  assert(polls>0 && waited>=budget/2 && waited<=budget+50000000);
  /* A longest gap that fits under the cap sets the budget. */
  feed(&g,4000000);
  assert(atomic_load(&g.budget_ns)>=6000000);
  for(int i=0;i<KLS_IDLE_GAP_HISTORY;++i) feed(&g,1000000);
  /* Otherwise the upper-quartile gap does: up to a quarter of the recent
     gaps may be long pauses without changing it. */
  for(int i=0;i<KLS_IDLE_GAP_HISTORY/4;++i) {
    feed(&g,10*KLS_IDLE_GAP_SPIN_CAP_NS);
    const uint64_t b=atomic_load(&g.budget_ns);
    assert(b>=1500000 && b<=3000000);
  }
  /* One more long pause makes long gaps typical: polling is withdrawn. */
  feed(&g,10*KLS_IDLE_GAP_SPIN_CAP_NS);
  assert(!atomic_load(&g.budget_ns));
  start=0;tick=0;
  assert(!kls_idle_gap_poll(&g,&start,&tick));
  /* It returns once a long pause has aged out of the history, leaving short
     gaps as three quarters of it again. */
  int restored=0;
  for(int i=0;i<KLS_IDLE_GAP_HISTORY;++i) {
    feed(&g,1000000);
    if(atomic_load(&g.budget_ns)){restored=i+1;break;}
  }
  assert(restored==KLS_IDLE_GAP_HISTORY-KLS_IDLE_GAP_HISTORY/4);
  /* The typical gap, not the shortest, sets the size. */
  for(int i=0;i<KLS_IDLE_GAP_HISTORY;++i) feed(&g,4000000);
  assert(atomic_load(&g.budget_ns)>=6000000);
  /* Typical gaps beyond the cap never get extended polling. */
  for(int i=0;i<KLS_IDLE_GAP_HISTORY;++i) feed(&g,KLS_IDLE_GAP_SPIN_CAP_NS);
  assert(!atomic_load(&g.budget_ns));
  {
    /* A hold keeps a crew without history polling for one cap after the
       caller's last renewal; a complete history takes no hold. */
    kls_idle_gap h={0};
    uint64_t s0=0;unsigned t0=0;
    assert(!kls_idle_gap_poll(&h,&s0,&t0));
    kls_idle_gap_hold(&h);
    const uint64_t until=atomic_load(&h.hold_until_ns),t1=kls_idle_gap_now();
    assert(until>t1 && until<=t1+KLS_IDLE_GAP_SPIN_CAP_NS);
    unsigned long n=0;s0=0;t0=0;
    while(kls_idle_gap_poll(&h,&s0,&t0))++n;
    const uint64_t t2=kls_idle_gap_now();
    assert(n>0 && t2>=until && t2<=until+50000000);
    kls_idle_gap full={0};full.count=KLS_IDLE_GAP_HISTORY;
    kls_idle_gap_hold(&full);assert(!atomic_load(&full.hold_until_ns));
  }
  {
    /* Long gaps that repeat predict polling windows: here calls come in
       pairs (a short gap), about 25 ms apart, with a 40 ms pause now and
       then. No budget is granted, but each repeated length gets a window
       that opens before it and closes after it. */
    kls_idle_gap p={0};
    for(int i=0;i<KLS_IDLE_GAP_HISTORY/2;++i) {
      feed(&p,10000);
      feed(&p,i%4==3 ? 40000000 : (i&1 ? 26000000 : 25000000));
    }
    assert(!atomic_load(&p.budget_ns));
    assert(atomic_load(&p.nap_count)==2u);
    const uint64_t a0=atomic_load(&p.nap_at[0]),u0=atomic_load(&p.nap_until[0]);
    const uint64_t a1=atomic_load(&p.nap_at[1]),u1=atomic_load(&p.nap_until[1]);
    assert(a0>22000000 && a0<25000000 && u0>26000000 && u0<29000000);
    assert(a1>36000000 && a1<40000000 && u1>40000000 && u1<44000000);
    assert((u0-a0)+(u1-a1)<=KLS_IDLE_GAP_SPIN_CAP_NS/2u);
    /* A worker going idle inside a window polls to its end at once; before
       a window it sleeps until the window opens. */
    pthread_mutex_t m=PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t c=PTHREAD_COND_INITIALIZER;
    uint64_t until=0;
    pthread_mutex_lock(&m);
    uint64_t base=kls_idle_gap_now()-(a0+u0)/2u;
    atomic_store(&p.nap_base_ns,base);
    kls_idle_gap_wait(&p,&c,&m,&until);
    assert(until==base+u0);
    base=kls_idle_gap_now()-(a0-2000000);
    atomic_store(&p.nap_base_ns,base);
    until=0;
    const uint64_t s1=kls_idle_gap_now();
    kls_idle_gap_wait(&p,&c,&m,&until);
    const uint64_t s2=kls_idle_gap_now();
    assert(until==base+u0 && s2-s1>=1000000 && s2-s1<=100000000);
    pthread_mutex_unlock(&m);
    /* A long gap seen once predicts nothing, and short gaps bring the
       ordinary budget back in place of the windows. */
    kls_idle_gap q={0};
    for(int i=0;i<KLS_IDLE_GAP_HISTORY-1;++i) feed(&q,10000);
    feed(&q,25000000);
    assert(!atomic_load(&q.nap_count));
    for(int i=0;i<KLS_IDLE_GAP_HISTORY;++i) feed(&p,1000000);
    assert(atomic_load(&p.budget_ns) && !atomic_load(&p.nap_count));
    /* Mixed short gaps with repeated tail pauses beyond the polling budget
       keep the short-gap budget while adding a bounded window for the tail. */
    kls_idle_gap r={0};
    for(int i=0;i<KLS_IDLE_GAP_HISTORY;++i)
      feed(&r, i < KLS_IDLE_GAP_HISTORY - 3 ? 2000000 : 28000000);
    const uint64_t rb=atomic_load(&r.budget_ns);
    assert(rb>=3000000 && rb<=6000000);
    assert(atomic_load(&r.nap_count)==1u);
    assert(atomic_load(&r.nap_at[0])>rb && atomic_load(&r.nap_at[0])<28000000);
    assert(atomic_load(&r.nap_until[0])>28000000);
  }
  return 0;
}
