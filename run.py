"""Run the default Heat Diffusion study in a fresh Python process."""

import matplotlib
matplotlib.use('Agg')

# **Compute budget** · Select standard CPU and keep High-RAM off before connecting. The check below stops work if it detects an accelerator. It cannot control billing. No Drive mount or network download is needed.

import os, platform, sys, json, time, importlib.metadata as meta
from pathlib import Path
from datetime import datetime, timezone

ALLOW_CUDA = False  # This notebook is CPU-only.
_EPDS_ACTIVE = False
_EPDS_TPU = any(os.getenv(k) for k in ('COLAB_TPU_ADDR', 'TPU_NAME', 'TPU_WORKER_ID', 'TPU_ACCELERATOR_TYPE')) or any(Path('/dev').glob('accel[0-9]*')) or Path('/dev/vfio/0').exists()
_EPDS_GPU = (os.getenv('COLAB_GPU', '0').strip().lower() not in ('', '0', 'false', 'none')
             or Path('/dev/nvidia0').exists() or Path('/proc/driver/nvidia/gpus').exists())
if not __debug__:
    raise RuntimeError('Restart Python without -O so validation checks remain active.')
if _EPDS_TPU or _EPDS_GPU:
    raise RuntimeError('Disconnect this accelerator runtime and choose standard CPU before running.')
_EPDS_ACTIVE = True
_EPDS_RESULTS = {}
_EPDS_ENV = dict(python=platform.python_version(), machine=platform.machine(),
                 runtime='Colab' if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ else 'local',
                 started_utc=datetime.now(timezone.utc).isoformat(),
                 versions={p:meta.version(p) for p in ('numpy','scipy','matplotlib')})
print('EPDS  |  Standard CPU checks' if not ALLOW_CUDA else 'EPDS  |  CUDA enabled for the large oscillator run')
print(_EPDS_ENV)

def _epds_check(name):
    if not _EPDS_ACTIVE or name != _current:
        raise RuntimeError('Run the setup cell and the relevant project in order.')

def _epds_record(name, results, steps, digest):
    _epds_check(name)
    if _done != list(range(steps)) or not isinstance(results,dict) or not results:
        raise RuntimeError('Incomplete run. Use Run all from the start.')
    item = dict(checks='PASS', elapsed_s=round(time.perf_counter()-_start,5),
                source_sha256_at_build=digest, metrics=results)
    _EPDS_RESULTS[name] = json.loads(json.dumps(item, allow_nan=False))
    print(f"{name}  ·  PASS  ·  {item['elapsed_s']:.3f} s")

# 1. Check convergence at 16 seconds

_current = 'HeatDiffusion'
_done, RESULTS, _start = [], None, time.perf_counter()
_epds_check('HeatDiffusion')
import numpy as np
from time import perf_counter
import matplotlib.pyplot as plt

L, bath, alpha, amp = 0.20, 20., 1e-4, 60.

def phi(x, t, a):
    z, q = np.pi*x/L, a*t*(np.pi/L)**2
    return np.sin(z)*np.exp(-q) - .25*np.sin(3*z)*np.exp(-9*q)

def profile(n, r=.4, time=16.):
    dt = r*(L/n)**2/alpha
    steps = round(time/dt)
    assert 0 < r <= .5 and abs(time-steps*dt)<1e-10
    x = np.linspace(0., L, n+1)
    u = bath + amp*phi(x, 0., alpha)
    u[[0,-1]] = bath
    for _ in range(steps):
        u[1:-1] = (1-2*r)*u[1:-1]+r*(u[:-2]+u[2:])
    np.testing.assert_array_equal(u[[0,-1]], [bath,bath])
    assert u.min() >= bath-1e-11 and u.max() <= bath+1.25*amp+1e-11
    return np.max(abs(u-bath-amp*phi(x,time,alpha)))

grids = [10,20,40,80,160]
err = np.array([profile(n) for n in grids])
orders = np.log2(err[:-1]/err[1:])
assert np.all(abs(orders-2)<.01)
for n,e in zip(grids,err):
    print(f'{n:3} intervals    {e:.7f} K maximum error')
print('Observed orders', orders.round(5))
_done.append(0)

# 2. Try to break the solver

_epds_check('HeatDiffusion')
mode = np.sin(39*np.pi*np.arange(41)/40)
mode[[0,-1]] = 0.
growth = {}
for r in (.4, .6):
    v = 1e-6 * mode
    for _ in range(60):
        v[1:-1] = (1-2*r)*v[1:-1]+r*(v[2:]+v[:-2])
    gain = 1-4*r*np.sin(39*np.pi/80)**2
    observed = abs(v@mode/(mode@mode))
    np.testing.assert_allclose(observed, 1e-6*abs(gain)**60, rtol=2e-8, atol=1e-20)
    growth[r] = float(observed)
    print(f'r = {r:.1f}    G = {gain:+.5f}    final amplitude = {observed:.5g} K')
assert growth[.4] < 1e-12 and 499 < growth[.6] < 501
_done.append(1)

# 3. Fit at 10 cm and test at 5 cm

_epds_check('HeatDiffusion')
t = np.arange(0.,81.,2.)
def observations(seed):
    rng = np.random.default_rng(seed)
    return np.array([amp*phi(x,t,alpha)+rng.normal(0,.25,t.size) for x in (L/2,L/4)])

samples = np.array([observations(s) for s in range(100,200)])
train, test = samples[:,0,:], samples[:,1,:]
start = perf_counter()
grid = np.linspace(.5e-4,1.5e-4,2001)
basis = phi(L/2,t,grid[:,None])
dot = train @ basis.T
norm = np.sum(basis**2,axis=1)
idx = np.argmax(dot**2/norm,axis=1)
a_hat = grid[idx]
A_hat = dot[np.arange(len(idx)),idx]/norm[idx]
pred = A_hat[:,None] * phi(L/4,t,a_hat[:,None])
rmse = np.sqrt(np.mean((pred-test)**2,axis=1))
batch_seconds = perf_counter()-start
for k in (0,42,99):
    scales = np.sum(basis*train[k],axis=1)/norm
    direct = np.mean((basis*scales[:,None]-train[k])**2, axis=1)
    assert idx[k] == np.argmin(direct)
    np.testing.assert_allclose(A_hat[k], scales[idx[k]], rtol=2e-13)
assert abs(np.median(rmse)-.254)<.0005
assert np.all((idx>0)&(idx<grid.size-1))
print(f'Median prediction RMSE = {np.median(rmse):.6f} K   ·   95th percentile = {np.percentile(rmse,95):.6f} K')
print(f'Median estimated diffusivity = {np.median(a_hat):.7g} m²/s')
_done.append(2)

_epds_check('HeatDiffusion')
fig, ax = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
ax[0].loglog(grids,err,'o-',color='#164c78',label='Finite difference')
ax[0].loglog(grids,err[0]*(10/np.array(grids))**2,'--',color='#bf4e26',label='Second order')
ax[0].set(xlabel='Grid intervals',ylabel='Maximum error (K)',title='Convergence at 16 seconds')
ax[0].legend(frameon=False)
ax[1].plot(t,pred[0]+bath,color='#164c78',label='Prediction')
ax[1].scatter(t,test[0]+bath,s=10,color='#bf4e26',label='Held-out sensor')
ax[1].set(xlabel='Time (s)',ylabel='Temperature (°C)',title='Transfer to 5 cm · seed 100')
ax[1].legend(frameon=False)
plt.savefig('HeatDiffusion-figure.png', dpi=160, bbox_inches='tight')
plt.close('all')

RESULTS = dict(order=float(orders[-1]), error_160_K=float(err[-1]),
               mode39_unstable_K=growth[.6], trials=100, seed_range=[100,199],
               median_transfer_K=float(np.median(rmse)), p95_transfer_K=float(np.percentile(rmse,95)),
               median_diffusivity_m2_s=float(np.median(a_hat)), batch_s=batch_seconds)
print('PASS · convergence, amplification, direct fits and transfer checks')
_done.append(3)

# Interpretation

_epds_record('HeatDiffusion', RESULTS, 4, '75fc5d199c8848efb50a9f817518b22253349d0d68715bf34ffea110ef921eb2')

# Run record

expected_projects = ['HeatDiffusion']
if list(_EPDS_RESULTS) != expected_projects:
    raise RuntimeError('Project checks are missing. Review earlier cells.')
report = dict(environment=_EPDS_ENV, projects=_EPDS_RESULTS)
target = Path('HeatDiffusion-validation.json')
target.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
for key, item in _EPDS_RESULTS.items():
    print(f"{key:17} {item['checks']}   {item['elapsed_s']:8.3f} s")
print('Validation record saved to',target)
