import numpy as np, time
def woa(f,lo,hi,seed,pop=20,max_iter=100,max_fe=2000,b=1.0,p_sw=0.5,tol=1e-6,patience=30):
    rng=np.random.default_rng(seed)
    X=rng.uniform(lo,hi,pop); fit=np.array([f(x) for x in X]); fe=pop
    i=fit.argmin(); xb=X[i]; fb=fit[i]
    conv=[fb]; fe_hist=[fe]; stall=0; t0=time.perf_counter()
    for it in range(max_iter):
        a=2-2*it/max_iter                      # a: 2 -> 0 linear
        prev=fb
        for k in range(pop):
            if fe>=max_fe: break
            r1,r2=rng.random(),rng.random()
            A=2*a*r1-a; C=2*r2; l=rng.uniform(-1,1); p=rng.random()
            if p<p_sw:
                if abs(A)<1: Xn=xb-A*abs(C*xb-X[k])
                else:
                    xr=X[rng.integers(pop)]; Xn=xr-A*abs(C*xr-X[k])
            else:
                Xn=abs(xb-X[k])*np.exp(b*l)*np.cos(2*np.pi*l)+xb
            Xn=min(max(Xn,lo),hi)
            X[k]=Xn; fit[k]=f(Xn); fe+=1
            if fit[k]<fb: fb=fit[k]; xb=Xn
        conv.append(fb); fe_hist.append(fe)
        stall = stall+1 if prev-fb<=tol else 0
        if fe>=max_fe or stall>=patience: break
    return xb,fb,fe,np.array(conv),np.array(fe_hist),time.perf_counter()-t0
