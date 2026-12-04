"""
tres_rv.py - relative radial velocities of TOI-5532 from the three public TRES reconnaissance spectra
(ExoFOP tags 436817, 437997, 438155; 2023-12-26, 2024-02-01, 2024-02-05).

Method: each spectrum is put in the barycentric frame (header BCV), a line mask is built from the
combined spectrum (orders 4800-6700 A, telluric regions removed), and each night is cross-correlated
against that mask; per-order velocities are combined with a median. A telluric O2 A-band check measures
the instrument zero-point between nights (should be ~0).

Run from the wobble_hunter folder:   python tres_rv.py
Needs: numpy, scipy, astropy.  Spectra expected in planet_hosts\\TIC0318836983S-ab*.fits
"""
import os, re, sys, warnings
import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "planet_hosts")
C = 299792.458
F = ["TIC0318836983S-ab20231226.fits", "TIC0318836983S-ab20240201.fits", "TIC0318836983S-ab20240205.fits"]
TELL = [(5885,5990),(6270,6330),(6450,6600),(6865,6960),(7160,7350),(7590,7700),(8100,8350),(8900,9200)]

def _cheb(x, c):  return np.polynomial.chebyshev.chebval(x, c)
def _leg(x, c):   return np.polynomial.legendre.legval(x, c)

def read(path):
    h = fits.open(path); hd = h[0].header; data = h[0].data.astype(float)
    wat = "".join(str(hd[k]).ljust(68) for k in sorted(k for k in hd if k.startswith("WAT2_")))
    specs = re.findall(r'spec\d+\s*=\s*"([^"]*)"', wat)
    npix = data.shape[1]; p = np.arange(1, npix + 1, dtype=float)
    waves = []
    for s in specs:
        v = [float(x) for x in s.split()]
        ap, beam, dtype, w1, dw, nw, z = v[:7]
        if dtype in (0, 1):
            w = w1 + dw * (p - 1)
            if dtype == 1: w = 10 ** w
        else:
            rest = v[9:]; w = np.zeros(npix)
            while rest:
                wt, w0, ftype = rest[0], rest[1], int(rest[2])
                if ftype in (1, 2):
                    order, pmin, pmax = int(rest[3]), rest[4], rest[5]
                    c = rest[6:6 + order]; rest = rest[6 + order:]
                    n = (2 * p - (pmax + pmin)) / (pmax - pmin)
                    w += wt * (w0 + (_cheb(n, c) if ftype == 1 else _leg(n, c)))
                else:
                    raise ValueError(f"function type {ftype} not handled")
        waves.append(w / (1 + z))
    return np.array(waves), data, hd

def norm(w, f):
    m = np.isfinite(f) & (f > 0); x = (w - w.mean()) / np.ptp(w); keep = m.copy()
    for _ in range(6):
        c = np.polyfit(x[keep], f[keep], 4); r = f / np.polyval(c, x); keep = m & (r > np.percentile(r[m], 40))
    return f / np.polyval(c, x)

S = [read(os.path.join(P, f)) for f in F]
E = 200
BCV=[s[2]['BCV'] for s in S]; NAMES=["2023-12-26","2024-02-01","2024-02-05"]

def normd(idx,k):
    w,f,h=S[idx]; ff=norm(w[k],f[k]); return w[k][E:-E], ff[E:-E]

def make_mask(k, frame="bary", depth_min=0.12):
    lo=max(normd(i,k)[0][0] for i in range(3))+3; hi=min(normd(i,k)[0][-1] for i in range(3))-3
    grid=np.linspace(lo,hi,6000); stack=[]
    for i in range(3):
        w,f=normd(i,k); fr=(1+BCV[i]/C) if frame=="bary" else 1.0
        stack.append(np.interp(grid,w*fr,f))
    co=gaussian_filter1d(np.mean(stack,axis=0),2.0)
    d=1-co; lines=[]
    for n in range(3,len(grid)-3):
        if d[n]>depth_min and d[n]==d[n-3:n+4].max():
            # sub-sample centre by parabola
            y0,y1,y2=d[n-1],d[n],d[n+1]; off=0.5*(y0-y2)/(y0-2*y1+y2); lines.append((grid[n]+off*(grid[1]-grid[0]),d[n]))
    L=np.array(lines) if lines else np.zeros((0,2))
    if frame=="bary" and len(L):   # drop lines that fall in telluric regions on ANY night
        keep=np.ones(len(L),bool)
        for i in range(3):
            topo=L[:,0]/(1+BCV[i]/C)
            for a,b in TELL: keep&=~((topo>a-1.5)&(topo<b+1.5))
        L=L[keep]
    return L

def gauss(x,a,mu,s,c): return a*np.exp(-0.5*((x-mu)/s)**2)+c

def epoch_rv(i,k,L,frame="bary",vmax=15):
    w,f=normd(i,k); fr=(1+BCV[i]/C) if frame=="bary" else 1.0
    wb=w*fr; vs=np.arange(-vmax,vmax+0.001,0.05)
    cc=np.array([np.sum(L[:,1]*(1-np.interp(L[:,0]*(1+v/C),wb,f,left=1,right=1))) for v in vs])
    n=np.argmax(cc); sel=np.abs(vs-vs[n])<6
    p,_=curve_fit(gauss,vs[sel],cc[sel],p0=[cc[n]-np.median(cc),vs[n],2.5,np.median(cc)],maxfev=20000)
    return p[1], p[2]

rows=[]
for k in range(51):
    c=np.median(S[0][0][k])
    if c<4800 or c>6700: continue
    L=make_mask(k)
    if len(L)<15: continue
    v=[epoch_rv(i,k,L)[0] for i in range(3)]
    rows.append([c,len(L)]+v)
R=np.array(rows)
out=[]
print(f"{len(R)} orders, {int(R[:,1].sum())} mask lines")
V=R[:,2:]-R[:,2:3]            # relative to night 1, per order
for j in (1,2):
    d=V[:,j]; med=np.median(d); mad=1.4826*np.median(np.abs(d-med))
    print(f"{NAMES[j]} minus {NAMES[0]}: {1000*med:6.0f} +/- {1000*mad/np.sqrt(len(d)):3.0f} m/s   (per-order scatter {1000*mad:.0f})")
d=V[:,2]-V[:,1]; med=np.median(d); mad=1.4826*np.median(np.abs(d-med))
print(f"{NAMES[2]} minus {NAMES[1]}: {1000*med:6.0f} +/- {1000*mad/np.sqrt(len(d)):3.0f} m/s   (per-order scatter {1000*mad:.0f})")
print("per order (m/s, night2-1, night3-1):"," ".join(f"{int(r[0])}:{1000*(r[3]-r[2]):+.0f}/{1000*(r[4]-r[2]):+.0f}" for r in R))
# telluric zero-point check: O2 A band, topocentric mask
k=[q for q in range(51) if S[0][0][q,E]<7594 and S[0][0][q,-E]>7640][0]
Lt=make_mask(k,frame="topo",depth_min=0.2); Lt=Lt[(Lt[:,0]>7594)&(Lt[:,0]<7640)]
vt=[epoch_rv(i,k,Lt,frame="topo")[0] for i in range(3)]
print(f"telluric A-band ({len(Lt)} lines), topocentric, relative to night 1: {1000*(vt[1]-vt[0]):.0f}, {1000*(vt[2]-vt[0]):.0f} m/s  (should be ~0)")
