"""Utility Score (Eq. 12), the selection rule actually run for Table 2, and the team-scale (Form) flag of a candidate."""
import numpy as np

RHO_A = 400.0
DEFAULT_RANGE = 550.0


def utility(dRa, dRo, w=1.0, eta1=0.0, eta2=0.0, eps=0.0):
    dRa = np.asarray(dRa, float)
    dRo = np.asarray(dRo, float)
    return dRo - w * dRa - eta1 * np.maximum(dRa - eps, 0.0) - eta2 * np.maximum(-dRa - eps, 0.0)


def utility_paper_run(Ra, Ro, Ra_b, Ro_b, eta=0.5, eps=0.0):
    Ra = np.asarray(Ra, float)
    Ro = np.asarray(Ro, float)
    dkdb = (Ro - Ra) - (Ro_b - Ra_b)
    pen = eta * np.maximum(Ra - Ra_b - eps, 0.0) ** 2
    return dict(dkdb=dkdb, pen=pen, U=dkdb - pen)


def preset_utility(dRa, dRo, w):
    return np.asarray(dRo, float) - w * np.asarray(dRa, float)


def gate_fire(pos, alive, team, rngs, rho_a=RHO_A):
    pos = np.asarray(pos, float)
    alive = np.asarray(alive, float) > 0
    team = np.asarray(team)
    rngs = np.asarray(rngs, float)
    N, A, _ = pos.shape
    d = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1)
    hostile = team[:, :, None] != team[:, None, :]
    am = alive[:, :, None] & alive[:, None, :]
    combat = (d <= np.maximum(rngs[:, :, None], rngs[:, None, :])) & hostile & am
    assist = (d <= rho_a) & ~hostile & am
    eye = np.eye(A, dtype=bool)[None]
    adj = (combat | assist | eye) & alive[:, :, None] & alive[:, None, :]
    r = adj.astype(np.int32)
    for _ in range(4):
        r = ((r @ r) > 0).astype(np.int32)
    reach = r > 0
    size = reach.sum(-1)
    n100 = (reach & (team == 100)[:, None, :]).sum(-1)
    inside = np.einsum("nij,njk,nik->ni", reach.astype(np.int32), combat.astype(np.int32), reach.astype(np.int32)) > 0
    ok = (size >= 4) & (n100 >= 2) & ((size - n100) >= 2) & inside & alive
    return ok.any(-1)


def form_flags(abs_pos, alive, team, rngs, rho_a=RHO_A):
    abs_pos = np.asarray(abs_pos, float)
    N, T, A, _ = abs_pos.shape
    team = np.broadcast_to(np.asarray(team), (A,))
    rngs = np.broadcast_to(np.asarray(rngs, float), (A,))
    alive = np.asarray(alive, float)
    out = np.zeros(N, bool)
    for s in range(0, N, 256):
        p = abs_pos[s:s + 256]
        n = p.shape[0]
        ff = gate_fire(p.reshape(-1, A, 2), np.broadcast_to(alive[None], (n, T, A)).reshape(-1, A),
                       np.broadcast_to(team[None, None], (n, T, A)).reshape(-1, A),
                       np.broadcast_to(rngs[None, None], (n, T, A)).reshape(-1, A), rho_a)
        out[s:s + n] = ff.reshape(n, T).any(1)
    return out


def selection_row(Ra, Ro, Ra_b, Ro_b, U, form):
    U = np.asarray(U, float)
    form = np.asarray(form, bool)
    k = int(np.argmax(U))
    r = dict(Ra_b=float(Ra_b), Ro_b=float(Ro_b), dRa=float(Ra[k] - Ra_b), dRo=float(Ro[k] - Ro_b), U=float(U[k]), best_k=k,
             improved=bool(U[k] > 0), best_is_form=bool(form[k]), form_rate=float(form.mean()))
    if form.any():
        kf = int(np.flatnonzero(form)[np.argmax(U[form])])
        r.update(f_dRa=float(Ra[kf] - Ra_b), f_dRo=float(Ro[kf] - Ro_b), f_U=float(U[kf]), f_rank=int((U > U[kf]).sum()), f_k=kf)
    return r
