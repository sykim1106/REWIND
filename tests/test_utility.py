import numpy as np
from rewind.recommend import utility as U


def test_eq12_without_guards_is_opponent_minus_ally():
    dRa = np.array([-0.2, 0.1, 0.0])
    dRo = np.array([0.3, 0.3, -0.1])
    np.testing.assert_allclose(U.utility(dRa, dRo), dRo - dRa)
    np.testing.assert_allclose(U.utility(dRa, dRo, w=3.0), dRo - 3.0 * dRa)


def test_eq12_guards_activate_beyond_eps():
    dRa = np.array([0.15, -0.15, 0.05])
    dRo = np.zeros(3)
    u = U.utility(dRa, dRo, eta1=1.0, eta2=2.0, eps=0.1)
    np.testing.assert_allclose(u, [-0.15 - 0.05, 0.15 - 2.0 * 0.05, -0.05])


def test_paper_run_penalty_is_squared_one_sided():
    Ra = np.array([0.3, 0.6])
    Ro = np.array([0.7, 0.9])
    out = U.utility_paper_run(Ra, Ro, Ra_b=0.5, Ro_b=0.5, eta=0.5, eps=0.0)
    np.testing.assert_allclose(out["dkdb"], (Ro - Ra) - 0.0)
    np.testing.assert_allclose(out["pen"], [0.0, 0.5 * 0.1 ** 2])
    np.testing.assert_allclose(out["U"], out["dkdb"] - out["pen"])
    np.testing.assert_allclose(U.utility_paper_run(Ra, Ro, 0.5, 0.5, eta=0.0)["U"], U.utility(Ra - 0.5, Ro - 0.5))


def test_gate_fire_needs_two_per_team_within_range():
    pos = np.array([[[0, 0], [100, 0], [200, 0], [300, 0]] + [[9000 + 2000 * k, 9000] for k in range(6)]], float)
    team = np.array([100, 100, 200, 200, 100, 100, 100, 200, 200, 200])
    alive = np.ones((1, 10))
    rngs = np.full((1, 10), 550.0)
    assert U.gate_fire(pos, alive, team[None], rngs)[0]
    far = pos.copy()
    far[0, 2:4] = [[5000, 0], [5100, 0]]
    assert not U.gate_fire(far, alive, team[None], rngs)[0]
    dead = alive.copy()
    dead[0, 1] = 0
    assert not U.gate_fire(pos, dead, team[None], rngs)[0]


def test_form_flags_any_frame_and_selection_row():
    abs_pos = np.zeros((2, 3, 10, 2))
    abs_pos[:, :, 4:, 0] = 9000.0 + 2000.0 * np.arange(6)
    abs_pos[:, :, 4:, 1] = 9000.0
    abs_pos[1, 2, :4, 0] = [0, 100, 200, 300]
    abs_pos[1, 2, :4, 1] = 0.0
    abs_pos[0, :, 2:4, 0] = 6000.0
    team = np.array([100, 100, 200, 200, 100, 100, 100, 200, 200, 200])
    flags = U.form_flags(abs_pos, np.ones((3, 10)), team, np.full(10, 550.0))
    assert flags.tolist() == [False, True]
    Ra = np.array([0.4, 0.2])
    Ro = np.array([0.6, 0.55])
    Uv = U.utility(Ra - 0.5, Ro - 0.5)
    row = U.selection_row(Ra, Ro, 0.5, 0.5, Uv, flags)
    assert row["best_k"] == 1 and row["best_is_form"] and row["f_k"] == 1 and row["f_rank"] == 0
    row0 = U.selection_row(Ra, Ro, 0.5, 0.5, np.array([1.0, 0.0]), flags)
    assert row0["best_k"] == 0 and not row0["best_is_form"] and row0["f_k"] == 1 and row0["f_rank"] == 1
