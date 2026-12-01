"""
Lab 5: State-Space Modeling and LQR Control Design
Name: Ajtesh Singh Gusain | Roll No: 2501630014
Plant: DC-motor-driven single robotic joint (through a gearbox).
States x = [theta (rad), omega (rad/s), i (A)],  input u = armature voltage (V).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import control as ct
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize

OUT = "figs/"
# ---------------- Q1: Model ----------------
J, b = 0.02, 0.05        # reflected inertia (kg m^2), viscous friction (N m s/rad)
Kt = Ke = 0.5            # torque / back-emf constant (N m/A, V s/rad)
Ra, La = 2.0, 0.05       # armature resistance (ohm), inductance (H)
A = np.array([[0, 1, 0],
              [0, -b/J, Kt/J],
              [0, -Ke/La, -Ra/La]])
B = np.array([[0], [0], [1/La]])
C = np.array([[1, 0, 0]])
D = np.zeros((1, 1))
sys = ct.ss(A, B, C, D)
print("A =\n", A, "\nB =\n", B)
print("Open-loop eigenvalues:", np.linalg.eigvals(A))

# ---------------- Q2: Controllability ----------------
Mc = ct.ctrb(A, B)
rank = np.linalg.matrix_rank(Mc)
sv = np.linalg.svd(Mc, compute_uv=False)
print("Controllability matrix:\n", Mc, "\nrank =", rank, " singular values:", sv)
Mo = ct.obsv(A, C); print("Observability rank (theta only):", np.linalg.matrix_rank(Mo))

# ---------------- Q3: LQR ----------------
Q = np.diag([100.0, 1.0, 0.1])
R = np.array([[1.0]])
P = solve_continuous_are(A, B, Q, R)
K = np.linalg.solve(R, B.T @ P)
K_ct, S, E = ct.lqr(A, B, Q, R)
assert np.allclose(K, K_ct)
print("Q =", np.diag(Q), "R =", R, "\nK =", K)

# ---------------- Q4: Closed-loop eigenvalues ----------------
Acl = A - B @ K
eig_cl = np.linalg.eigvals(Acl)
print("Closed-loop eigenvalues:", eig_cl)
# Dominant-pole damping
for e in eig_cl:
    wn = abs(e); z = -e.real / wn if wn else 0
    print(f"  {e:.3f}  wn={wn:.2f}  zeta={z:.3f}")

# ---------------- Q5: Simulation (step tracking, 1 rad) ----------------
r = 1.0
T = np.linspace(0, 3, 30001)
# reference tracking: u = -K (x - x_ref), x_ref=[r,0,0]  => u = -K x + K[0] r
Bcl = B * K[0, 0]
sys_lqr = ct.ss(Acl, Bcl, np.eye(3), np.zeros((3, 1)))
resp = ct.forced_response(sys_lqr, T, r * np.ones_like(T))
X = resp.states
u_lqr = (-K @ X + K[0, 0] * r).flatten()
th_lqr = X[0]

def metrics(t, y, u, ref=1.0):
    dt = t[1] - t[0]
    ov = max(0, (y.max() - ref) / ref * 100)
    tr = t[np.argmax(y >= 0.1*ref)], t[np.argmax(y >= 0.9*ref)]
    tr = tr[1] - tr[0]
    out = np.where(np.abs(y - ref) > 0.02*ref)[0]
    ts = t[out[-1] + 1] if len(out) else 0.0
    return dict(overshoot_pct=float(ov), rise_time_s=float(tr), settling_time_s=float(ts),
                peak_u_V=float(np.abs(u).max()), energy_u2=float(np.sum(u**2)*dt),
                ss_error=float(abs(ref - y[-1])), ISE=float(np.sum((ref-y)**2)*dt))

m_lqr = metrics(T, th_lqr, u_lqr)
print("LQR metrics:", m_lqr)

# ---------------- Q6: PID baseline ----------------
dt = 1e-4
Tp = np.arange(0, 3 + dt, dt)
Ad = np.eye(3) + A*dt  # (fine step, Euler) 
def sim_pid(gains, Tvec=Tp, ref=1.0, umax=None, N=100.0):
    Kp, Ki, Kd = gains
    x = np.zeros(3); I = 0.0; d_f = 0.0; e_prev = ref
    y = np.zeros(len(Tvec)); u = np.zeros(len(Tvec))
    Tf = 1.0 / N
    for k in range(len(Tvec)):
        e = ref - x[0]
        I += e*dt
        d_raw = (e - e_prev)/dt if k else 0.0
        d_f += dt/(Tf+dt) * (d_raw - d_f)
        uk = Kp*e + Ki*I + Kd*d_f
        if umax: uk = np.clip(uk, -umax, umax)
        x = x + (A @ x + B.flatten()*uk)*dt
        e_prev = e; y[k] = x[0]; u[k] = uk
    return y, u

def make_cost(upeak_limit):
    def cost(g):
        g = np.abs(g)
        y, u = sim_pid(g, Tvec=Tp[:15001])  # 1.5 s horizon for tuning
        ov = max(0, y.max()-1)
        pen = 0.0 if upeak_limit is None else 50*max(0, np.abs(u).max()-upeak_limit)**2
        return np.sum((1-y)**2)*dt + 5*ov**2 + 1e-3*pen
    return cost

# Fair baseline: PID tuned with the SAME peak-voltage budget as LQR (~10 V)
best = minimize(make_cost(10.0), [3.0, 3.0, 0.3], method="Nelder-Mead",
                options=dict(xatol=1e-2, fatol=1e-7, maxiter=200))
gains = np.abs(best.x)
print("Tuned PID, 10 V budget (Kp,Ki,Kd):", gains)
# Aggressive PID (no voltage budget) for reference
best2 = minimize(make_cost(None), [30, 5, 3], method="Nelder-Mead",
                 options=dict(xatol=1e-2, fatol=1e-7, maxiter=150))
gains_fast = np.abs(best2.x)
th_fast, u_fast = sim_pid(gains_fast); m_fast = metrics(Tp, th_fast, u_fast)
print("Aggressive PID gains:", gains_fast, m_fast)
th_pid, u_pid = sim_pid(gains)
m_pid = metrics(Tp, th_pid, u_pid)
print("PID metrics:", m_pid)

# Saturated comparison (5 V actuator limit) 
USAT = 5.0
th_pid_s, u_pid_s = sim_pid(gains, umax=USAT)
# LQR saturated
def sim_lqr_sat(umax, ref=1.0):
    x = np.zeros(3); y = np.zeros(len(Tp)); u = np.zeros(len(Tp))
    for k in range(len(Tp)):
        uk = float(np.clip((-K @ (x - np.array([ref,0,0])))[0], -umax, umax))
        x = x + (A @ x + B.flatten()*uk)*dt
        y[k] = x[0]; u[k] = uk
    return y, u
th_lqr_s, u_lqr_s = sim_lqr_sat(USAT)
m_pid_s = metrics(Tp, th_pid_s, u_pid_s); m_lqr_s = metrics(Tp, th_lqr_s, u_lqr_s)
print("Saturated LQR:", m_lqr_s); print("Saturated PID:", m_pid_s)

# ---------------- Q&R sweep (trade-off) ----------------
rows = []
for rho in [0.01, 0.1, 1, 10, 100]:
    Kr, _, Er = ct.lqr(A, B, Q, np.array([[rho]]))
    sc = ct.ss(A - B@Kr, B*Kr[0,0], np.eye(3), np.zeros((3,1)))
    rr = ct.forced_response(sc, T, np.ones_like(T)).states
    uu = (-Kr @ rr + Kr[0,0]).flatten()
    mm = metrics(T, rr[0], uu)
    rows.append(dict(R=rho, K=Kr.flatten().tolist(), poles=[complex(e) for e in Er],
                     **mm))
    print(f"R={rho}: K={Kr.round(2)}, ts={mm['settling_time_s']:.3f}, peak u={mm['peak_u_V']:.1f}, E={mm['energy_u2']:.1f}, OS={mm['overshoot_pct']:.2f}")

# ---------------- Plots ----------------
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})
# 1 pole map
fig, ax = plt.subplots(figsize=(5.5, 4))
ol = np.linalg.eigvals(A)
ax.scatter(ol.real, ol.imag, marker="x", s=80, c="tab:red", label="Open-loop")
ax.scatter(eig_cl.real, eig_cl.imag, marker="o", s=60, c="tab:blue", label="LQR closed-loop")
ax.axvline(0, c="k", lw=.8); ax.set_xlabel("Real"); ax.set_ylabel("Imag")
ax.set_title("Eigenvalues: open-loop vs LQR closed-loop"); ax.legend()
fig.tight_layout(); fig.savefig(OUT+"poles.png"); plt.close()

# 2 LQR states + control
fig, axs = plt.subplots(4, 1, figsize=(6.5, 8), sharex=True)
for a, d, l in zip(axs[:3], X, ["θ (rad)", "ω (rad/s)", "i (A)"]):
    a.plot(T, d); a.set_ylabel(l)
axs[0].axhline(r, ls="--", c="gray", lw=.8)
axs[3].plot(T, u_lqr, c="tab:green"); axs[3].set_ylabel("u (V)"); axs[3].set_xlabel("Time (s)")
axs[0].set_title("LQR step response (1 rad reference)"); axs[0].set_xlim(0, 1.5)
fig.tight_layout(); fig.savefig(OUT+"lqr_states.png"); plt.close()

# 3 LQR vs PID
fig, axs = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
axs[0].plot(T, th_lqr, label="LQR"); axs[0].plot(Tp, th_pid, "--", label="PID (10 V budget)"); axs[0].plot(Tp, th_fast, ":", label="PID (aggressive)")
axs[0].axhline(1, c="gray", lw=.8); axs[0].set_ylabel("θ (rad)"); axs[0].legend()
axs[0].set_title("Step response: LQR vs PID (no saturation)")
axs[1].plot(T, u_lqr, label="LQR"); axs[1].plot(Tp, u_pid, "--", label="PID (10 V budget)"); axs[1].plot(Tp, u_fast, ":", label="PID (aggressive)")
axs[1].set_ylabel("u (V)"); axs[1].set_xlabel("Time (s)"); axs[1].legend(); axs[1].set_xlim(0, 1.5)
fig.tight_layout(); fig.savefig(OUT+"lqr_vs_pid.png"); plt.close()

# 4 saturated
fig, axs = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
axs[0].plot(Tp, th_lqr_s, label="LQR (±5 V)"); axs[0].plot(Tp, th_pid_s, "--", label="PID (±5 V)")
axs[0].axhline(1, c="gray", lw=.8); axs[0].set_ylabel("θ (rad)"); axs[0].legend()
axs[0].set_title("With 5 V actuator saturation")
axs[1].plot(Tp, u_lqr_s, label="LQR"); axs[1].plot(Tp, u_pid_s, "--", label="PID")
axs[1].set_ylabel("u (V)"); axs[1].set_xlabel("Time (s)"); axs[1].legend(); axs[1].set_xlim(0, 1.5)
fig.tight_layout(); fig.savefig(OUT+"saturated.png"); plt.close()

# 5 trade-off
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for rw in rows:
    k = rw["R"]
    tt = np.linspace(0, 3, 3001)
    Kr = np.array(rw["K"]).reshape(1, 3)
    sc = ct.ss(A - B@Kr, B*Kr[0,0], np.eye(3), np.zeros((3,1)))
    rr = ct.forced_response(sc, tt, np.ones_like(tt)).states
    ax[0].plot(tt, rr[0], label=f"R={k}")
    ax[1].plot(tt, (-Kr @ rr + Kr[0,0]).flatten(), label=f"R={k}")
ax[0].set_xlim(0, 1.5); ax[1].set_xlim(0, 1.5); ax[0].set_title("θ response"); ax[1].set_title("Control voltage")
ax[0].set_xlabel("Time (s)"); ax[1].set_xlabel("Time (s)"); ax[0].legend(); fig.tight_layout()
fig.savefig(OUT+"tradeoff.png"); plt.close()

json.dump(dict(A=A.tolist(), B=B.tolist(), Q=np.diag(Q).tolist(), R=1.0, K=K.flatten().tolist(),
    ol=[str(e) for e in ol], cl=[str(e) for e in eig_cl], ctrb_rank=int(rank), sv=sv.tolist(),
    Mc=Mc.tolist(), P=P.tolist(), pid=gains.tolist(), m_lqr=m_lqr, m_pid=m_pid,
    m_fast=m_fast, pid_fast=gains_fast.tolist(), m_lqr_s=m_lqr_s, m_pid_s=m_pid_s,
    sweep=[{k:(v if k!="poles" else [f"{p:.2f}" for p in v]) for k,v in rw.items()} for rw in rows]),
    open("results.json", "w"), indent=1)
print("done")
