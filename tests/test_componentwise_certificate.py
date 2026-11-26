"""Exact differential audit of the sufficient componentwise certificate."""
import ctypes as C
from fractions import Fraction as F
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import tempfile
import unittest


class CertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='kls-componentwise-test-')
        cls.library = Path(cls.temp.name)/'certificate.so'
        source = Path(__file__).with_name('kls_componentwise_probe.c')
        subprocess.run([os.environ.get('CC','cc'),'-O2',*shlex.split(os.environ.get('CFLAGS','')),
                        '-shared','-fPIC',str(source),'-o',str(cls.library),'-lm'],check=True)
        cls.lib = C.CDLL(str(cls.library))
        cls.check = cls.lib.kls_componentwise_certify
        cls.check.argtypes = [C.c_size_t,C.POINTER(C.c_int64),C.POINTER(C.c_int64),
            C.POINTER(C.c_double),C.POINTER(C.c_double),C.POINTER(C.c_double),
            C.c_int,C.POINTER(C.c_double),C.POINTER(C.c_longdouble)]
        cls.check.restype = C.c_int
        cls.floor = cls.lib.kls_componentwise_certify_floor
        cls.floor.argtypes = [*cls.check.argtypes[:7],C.POINTER(C.c_longdouble)]
        cls.floor.restype = C.c_int
        cls.verdict = cls.lib.kls_test_verdict
        cls.verdict.argtypes = cls.check.argtypes
        cls.verdict.restype = C.c_int
        cls.fast = cls.lib.kls_test_fast
        cls.fast.argtypes = cls.check.argtypes
        cls.fast.restype = C.c_int
        cls.extended_rows = cls.lib.kls_test_extended_rows
        cls.extended_rows.argtypes = cls.check.argtypes
        cls.extended_rows.restype = C.c_int
        cls.interval_rows = cls.lib.kls_test_interval_rows
        cls.interval_rows.argtypes = cls.check.argtypes
        cls.interval_rows.restype = C.c_int
        cls.interval_capture = cls.lib.kls_test_interval_capture
        cls.interval_capture.argtypes = cls.check.argtypes
        cls.interval_capture.restype = C.c_int
        cls.binary64 = cls.lib.kls_test_binary64
        cls.binary64.argtypes = cls.check.argtypes
        cls.binary64.restype = C.c_int
        cls.capture = cls.lib.kls_test_capture
        cls.capture.argtypes = cls.check.argtypes
        cls.capture.restype = C.c_int
        cls.bound_text = cls.lib.kls_test_bound
        cls.bound_text.argtypes = [C.POINTER(C.c_longdouble),C.c_char_p,C.c_size_t]
        cls.bound_text.restype = C.c_int
        cls.parallel=cls.lib.kls_test_parallel
        cls.parallel.argtypes=[*cls.check.argtypes,C.c_int]
        cls.parallel.restype=C.c_int
        cls.range_equivalence=cls.lib.kls_test_range_equivalence
        cls.range_equivalence.argtypes=[*cls.check.argtypes[:7],C.c_int,C.c_int]
        cls.range_equivalence.restype=C.c_int

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def compare(self,n,p,rows,a,b,x,transpose=False,parallel_threads=None):
        pp=(C.c_int64*len(p))(*p);rr=(C.c_int64*len(rows))(*rows)
        aa=(C.c_double*len(a))(*a);bb=(C.c_double*n)(*b);xx=(C.c_double*n)(*x)
        bound=C.c_longdouble()
        got=self.check(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(bound))
        coeff={}
        for j in range(n):
            for k in range(p[j],p[j+1]):
                i=rows[k];key=(j,i) if transpose else (i,j)
                coeff[key]=coeff.get(key,F(0))+F(a[k])
        residual=list(map(F,b));den=list(map(lambda v:abs(F(v)),b))
        for (i,j),av in coeff.items():
            product=av*F(x[j]);residual[i]-=product;den[i]+=abs(product)
        exact=all(abs(r)<=d/F(10**8) for r,d in zip(residual,den))
        # Rounding floor: a row may instead have both its magnitude and its
        # residual below DBL_EPSILON * sum|a_ij| * max|x|.
        rowsum=[F(0)]*n
        for (i,j),av in coeff.items(): rowsum[i]+=abs(av)
        xmax=max((abs(F(v)) for v in x),default=F(0))
        unit=[F(2)**-52*s*xmax for s in rowsum]
        exact_floor=all(abs(r)<=d/F(10**8) or (d<=u and abs(r)<=u)
                        for r,d,u in zip(residual,den,unit))
        floor_bound=C.c_longdouble()
        floored=self.floor(n,pp,rr,aa,bb,xx,int(transpose),C.byref(floor_bound))
        self.assertIn(floored,(0,1))
        if floored==1:self.assertTrue(exact_floor,(p,rows,a,b,x,transpose))
        if not exact_floor:self.assertEqual(got,0)
        def verify(result,upper):
            if result!=1:return
            self.assertTrue(exact,(p,rows,a,b,x,transpose))
            text=C.create_string_buffer(128)
            length=self.bound_text(C.byref(upper),text,len(text))
            self.assertTrue(0<length<len(text))
            significand,exponent=text.value.decode().lower().split('p')
            whole,point,fraction=significand.partition('.')
            integer=int(whole+fraction,16)
            reported=F(integer)*F(2)**(int(exponent)-4*len(fraction))
            actual=max((abs(r)/d if d else F(0) for r,d in zip(residual,den)),default=F(0))
            self.assertGreaterEqual(reported,actual)
        verify(got,bound)
        verdict_bound=C.c_longdouble()
        verdict=self.verdict(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(verdict_bound))
        verify(verdict,verdict_bound)
        fast_bound=C.c_longdouble()
        fast=self.fast(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(fast_bound))
        verify(fast,fast_bound)
        extended_bound=C.c_longdouble()
        extended=self.extended_rows(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(extended_bound))
        if extended!=-2:
            verify(extended,extended_bound)
            self.assertEqual(extended,fast,('extended row/CSC verdict disagreement',p,rows,a,b,x,transpose))
        row_bound=C.c_longdouble();reference_bound=C.c_longdouble()
        row_residual=(C.c_double*n)();reference_residual=(C.c_double*n)()
        interval=self.interval_rows(n,pp,rr,aa,bb,xx,int(transpose),row_residual,C.byref(row_bound))
        if interval!=-2:
            reference=self.interval_capture(n,pp,rr,aa,bb,xx,int(transpose),reference_residual,C.byref(reference_bound))
            verify(interval,row_bound)
            self.assertEqual(interval,reference,('full interval row/CSC verdict disagreement',p,rows,a,b,x,transpose))
            def bound_text(upper):
                text=C.create_string_buffer(128)
                length=self.bound_text(C.byref(upper),text,len(text))
                self.assertTrue(0<length<len(text))
                return text.value
            self.assertEqual(bound_text(row_bound),bound_text(reference_bound))
            if interval==0 and b'inf' not in bound_text(row_bound).lower():
                self.assertEqual(bytes(row_residual),bytes(reference_residual))
        binary_bound=C.c_longdouble()
        binary=self.binary64(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(binary_bound))
        verify(binary,binary_bound)
        capture_bound=C.c_longdouble()
        capture=self.capture(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(capture_bound))
        verify(capture,capture_bound)
        if got==1:self.assertEqual(capture,1)
        if fast==1:self.assertEqual(got,1)
        if parallel_threads is not None:
            parallel_bound=C.c_longdouble()
            parallel=self.parallel(n,pp,rr,aa,bb,xx,int(transpose),None,C.byref(parallel_bound),parallel_threads)
            verify(parallel,parallel_bound)
            self.assertEqual(parallel,fast)
        range_equal=self.range_equivalence(n,pp,rr,aa,bb,xx,int(transpose),
            parallel_threads or 1,0)
        self.assertIn(range_equal,(-2,1))
        return got,exact

    def test_mixed_range_reduction(self):
        # A tiny product and an overflowing binary64 magnitude require the
        # extended row proof; normal and empty rows use binary64 bounds.
        tiny=math.ldexp(1.,-1023);huge=math.ldexp(1.,1023)
        for n in (1,3,7,31,65):
            a=[1.,tiny,huge/2]+[1.]*(max(0,n-3))
            x=[1.,1.,2.]+[0.]*(max(0,n-3))
            b=[1.,tiny*(1.+2e-9),huge]+[0.]*(max(0,n-3))
            a=a[:n];x=x[:n];b=b[:n]
            p=list(range(n+1));rows=list(range(n))
            for reject in (False,True):
                rhs=b.copy()
                if reject:rhs[-1]=1. if x[-1]==0 else rhs[-1]*(1.+4e-8)
                for transpose in (False,True):
                    self.compare(n,p,rows,a,rhs,x,transpose)
                    pp=(C.c_int64*(n+1))(*p);rr=(C.c_int64*n)(*rows)
                    aa=(C.c_double*n)(*a);bb=(C.c_double*n)(*rhs);xx=(C.c_double*n)(*x)
                    for threads in (1,2,3,8):
                        for mode in (0,1,2,3):
                            equal=self.range_equivalence(n,pp,rr,aa,bb,xx,
                                int(transpose),threads,mode)
                            if equal==-2:self.skipTest('row proof unavailable')
                            self.assertEqual(equal,1,(n,reject,transpose,threads,mode))

    def test_rounding_floor(self):
        # Row 1 holds a term far below one unit in the last place of x[0];
        # x[1] carries none of it, so the plain ratio is one.
        for coupling,accept in ((1e-20,1),(1e-10,0)):
            p=[0,2,3];rows=[0,1,1];a=[1.,coupling,1.]
            b=[1.,coupling*1e-5];x=[1.,0.]
            pp=(C.c_int64*3)(*p);rr=(C.c_int64*3)(*rows)
            aa=(C.c_double*3)(*a);bb=(C.c_double*2)(*b);xx=(C.c_double*2)(*x)
            bound=C.c_longdouble()
            self.assertEqual(self.check(2,pp,rr,aa,bb,xx,0,None,C.byref(bound)),0)
            self.assertEqual(self.floor(2,pp,rr,aa,bb,xx,0,C.byref(bound)),accept)
            self.compare(2,p,rows,a,b,x)
        # The transposed operator reads the same entries by column.
        p=[0,1,3];rows=[0,0,1];a=[1.,1e-20,1.];b=[1.,1e-25];x=[1.,0.]
        pp=(C.c_int64*3)(*p);rr=(C.c_int64*3)(*rows)
        aa=(C.c_double*3)(*a);bb=(C.c_double*2)(*b);xx=(C.c_double*2)(*x)
        bound=C.c_longdouble()
        self.assertEqual(self.check(2,pp,rr,aa,bb,xx,1,None,C.byref(bound)),0)
        self.assertEqual(self.floor(2,pp,rr,aa,bb,xx,1,C.byref(bound)),1)
        # A zero matrix row has no scale: a nonzero right-hand side stays rejected.
        p=[0,1,1];rows=[0];a=[1.];b=[1.,1e-300];x=[1.,0.]
        pp=(C.c_int64*3)(*p);rr=(C.c_int64*1)(*rows)
        aa=(C.c_double*1)(*a);bb=(C.c_double*2)(*b);xx=(C.c_double*2)(*x)
        self.assertEqual(self.floor(2,pp,rr,aa,bb,xx,0,C.byref(bound)),0)

    def test_parallel_bounds(self):
        if not self.lib.kls_test_parallel_available():self.skipTest('OpenMP fast proof unavailable')
        for threads in (1,2,4,8):
            for n in (1,3,31,65,257):
                values=[math.ldexp(1.+(j%7)/8.,(j%31)-15) for j in range(n)]
                total=sum(map(F,values),F(0));tol=F(1,10**8)
                edge=float(total*(1+tol)/(1-tol))
                for b0 in (float(total),math.nextafter(edge,-math.inf),edge,math.nextafter(edge,math.inf)):
                    for trans in (False,True):
                        p=[0,n]+[n]*(n-1) if trans else list(range(n+1))
                        rows=list(range(n)) if trans else [0]*n
                        self.compare(n,p,rows,values,[b0]+[0.]*(n-1),[1.]*n,trans,threads)

    def test_fast_dispatch(self):
        if not self.lib.kls_test_fast_available():self.skipTest('extended fast proof unavailable')
        pp=(C.c_int64*2)(0,1);rr=(C.c_int64*1)(0)
        aa=(C.c_double*1)(1);bb=(C.c_double*1)(1);xx=(C.c_double*1)(1)
        bound=C.c_longdouble()
        self.assertEqual(self.fast(1,pp,rr,aa,bb,xx,0,None,C.byref(bound)),1)
        # Duplicates must miss the fast proof even when their exact sum is safe.
        dp=(C.c_int64*2)(0,2);dr=(C.c_int64*2)(0,0);da=(C.c_double*2)(.5,.5)
        self.assertEqual(self.fast(1,dp,dr,da,bb,xx,0,None,C.byref(bound)),0)
        self.assertEqual(self.check(1,dp,dr,da,bb,xx,0,None,C.byref(bound)),1)

    def test_binary64_dispatch_and_range_guards(self):
        if not self.lib.kls_test_parallel_available():
            self.skipTest('row proof unavailable')
        self.assertEqual(self.lib.kls_test_binary64_classification(),1)
        pp=(C.c_int64*2)(0,1);rr=(C.c_int64*1)(0)
        bound=C.c_longdouble()
        def call(a,b,x):
            return self.binary64(1,pp,rr,(C.c_double*1)(a),
                (C.c_double*1)(b),(C.c_double*1)(x),0,None,C.byref(bound))
        self.assertEqual(call(1.,1.,1.),1)
        self.assertEqual(call(0.,0.,1.),1)
        self.assertEqual(call(math.ulp(0.),math.ulp(0.),1.),0)
        self.assertEqual(call(2.**-1022,0.,2.**-1022),0)
        self.assertEqual(call(2.**1023,1.,2.**1023),0)
        # The exact product is subnormal but rounds to the smallest normal:
        # its relative error can slightly exceed u. Check the reported bound
        # against exact fractions rather than assuming the ordinary u model.
        smallest_normal=2.**-1022
        below_one=math.nextafter(1.,0.)
        self.assertEqual(call(smallest_normal,smallest_normal,below_one),1)
        for transpose in (False,True):
            self.compare(1,[0,1],[0],[smallest_normal],[smallest_normal],
                         [below_one],transpose,parallel_threads=2)
        environment=self.lib.kls_test_binary64_environment
        environment.argtypes=[C.c_int];environment.restype=C.c_int
        self.assertEqual(environment(0),1)
        for mode in range(1,6):
            self.assertEqual(environment(mode),0)
            self.assertEqual(environment(0),1)  # Each test restores the state.
        scoped=self.lib.kls_test_binary64_scoped_environment
        scoped.argtypes=[C.c_int,C.c_int,C.c_int];scoped.restype=C.c_int
        for mode in (1,2,3):
            for reject in (0,1):
                for transpose in (0,1):
                    self.assertEqual(scoped(mode,reject,transpose),1)

    def test_random_and_boundaries(self):
        rng=random.Random(5021)
        for _ in range(1500):
            n=rng.randrange(1,7);p=[0];rows=[];a=[]
            x=[math.ldexp(rng.uniform(-1,1),rng.randrange(-500,501)) for i in range(n)]
            b=[math.ldexp(rng.uniform(-1,1),rng.randrange(-500,501)) for i in range(n)]
            for j in range(n):
                for k in range(rng.randrange(1,2*n+1)):
                    rows.append(rng.randrange(n));a.append(math.ldexp(rng.uniform(-1,1),rng.randrange(-500,501)))
                p.append(len(rows))
            self.compare(n,p,rows,a,b,x, bool(rng.randrange(2)))
        for x in [0.,1.,math.nextafter(1.,0.),math.nextafter(1.,2.),
                  1.+2e-8,math.nextafter(1.+2e-8,0.),math.nextafter(1.+2e-8,2.)]:
            self.compare(1,[0,1],[0],[1.],[1.],[x])

    def test_extremes_and_cancellation(self):
        for a in [0.,math.ulp(0.),2.**-1022,1.,2.**1023]:
            got,exact=self.compare(1,[0,1],[0],[a],[a],[1.])
            self.assertTrue(exact);self.assertEqual(got,1)
        got,exact=self.compare(2,[0,1,3],[0,0,1],[1.,2.**100,1.],
                               [1.,1.],[-2.**100,1.])
        self.assertTrue(exact);self.assertEqual(got,1)
        # Inflating |A| by taking abs before duplicate cancellation is unsafe.
        got,exact=self.compare(1,[0,3],[0,0,0],[2.**54,1.,-2.**54],[1.],[2.])
        self.assertFalse(exact);self.assertEqual(got,0)

    def test_near_solutions(self):
        # Exercise the accepting side too, including empty rows, signed
        # duplicates and transpose. Form the RHS exactly before rounding it.
        rng=random.Random(91237)
        accepted=0
        for trans in (False,True):
            for _ in range(300):
                n=rng.randrange(1,9);p=[0];rows=[];a=[]
                x=[math.ldexp(rng.uniform(-1,1),rng.randrange(-20,21)) for i in range(n)]
                exact_b=[F(0) for i in range(n)]
                for j in range(n):
                    for k in range(rng.randrange(0,2*n+1)):
                        i=rng.randrange(n);v=math.ldexp(float(rng.randrange(-16,17)),rng.randrange(-20,21))
                        rows.append(i);a.append(v)
                        dest,src=(j,i) if trans else (i,j)
                        exact_b[dest]+=F(v)*F(x[src])
                    p.append(len(rows))
                b=list(map(float,exact_b))
                got,exact=self.compare(n,p,rows,a,b,x,trans)
                self.assertTrue(exact)
                accepted+=got==1
        # An interval certificate may conservatively reject exact cancellation
        # with a zero denominator; rejection is not evidence of inaccuracy.
        self.assertGreater(accepted,0)

    def test_unique_irregular_rows(self):
        rng=random.Random(29731)
        for trans in (False,True):
            for _ in range(250):
                n=rng.randrange(1,65);p=[0];rows=[];a=[]
                x=[math.ldexp(rng.uniform(-1,1),rng.randrange(-100,101)) for i in range(n)]
                rhs=[F(0) for i in range(n)]
                for j in range(n):
                    selected=rng.sample(range(n),rng.randrange(min(n,12)+1))
                    for i in selected:
                        value=math.ldexp(rng.uniform(-1,1),rng.randrange(-100,101))
                        rows.append(i);a.append(value)
                        dest,src=(j,i) if trans else (i,j)
                        rhs[dest]+=F(value)*F(x[src])
                    p.append(len(rows))
                b=list(map(float,rhs))
                if rng.randrange(2) and b:
                    i=rng.randrange(n);b[i]*=1.+rng.choice((-2e-8,2e-8))
                self.compare(n,p,rows,a,b,x,trans)

    def test_verdict_activation(self):
        active=self.lib.kls_test_verdict_activation()
        if '-fopenmp' in os.environ.get('CFLAGS',''):
            self.assertEqual(active,1)
        else:
            self.assertEqual(active,-1)

    def test_accumulation_boundaries(self):
        # No duplicate coordinates: the fast gate must bound accumulation,
        # not just each individual product, on either side of the tolerance.
        tol=F(1,10**8)
        for n in (1,3,31,128,257):
            values=[math.ldexp(1.+(j%7)/8.,(j%31)-15) for j in range(n)]
            total=sum(map(F,values),F(0))
            edge=float(total*(1+tol)/(1-tol))
            for b0 in (math.nextafter(edge,-math.inf),edge,math.nextafter(edge,math.inf)):
                for trans in (False,True):
                    p=[0,n]+[n]*(n-1) if trans else list(range(n+1))
                    rows=list(range(n)) if trans else [0]*n
                    self.compare(n,p,rows,values,[b0]+[0.]*(n-1),[1.]*n,trans)

    def test_scaled_boundaries(self):
        # Exercise outward bound arithmetic when its error/threshold is
        # subnormal, and when the magnitude sum approaches binary64 overflow.
        tol=F(1,10**8)
        for exponent in (-1074,-1073,-1023,-1022,-1021,-1000,-500,0,500,1000,1022,1023):
            scale=math.ldexp(1.,exponent)
            edge=float(F(scale)*(1+tol)/(1-tol))
            for b0 in (scale,math.nextafter(edge,-math.inf),edge,math.nextafter(edge,math.inf)):
                for trans in (False,True):
                    self.compare(1,[0,1],[0],[scale],[b0],[1.],trans)


if __name__=='__main__':unittest.main()
