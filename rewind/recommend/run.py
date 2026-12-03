"""Recommendation experiment (Sec. 4.3): S candidates per fight, TFGN scoring, selection, per-fight rows and summaries."""
import glob
import inspect
import json
import re
import time
import traceback
from pathlib import Path
import numpy as np
from .. import config, io
from . import align, scoring, utility

ROW_KEYS = ("fight", "i", "kind", "Ra_b", "Ro_b", "dRa", "dRo", "U", "best_k", "improved", "best_is_form", "form_rate",
            "f_dRa", "f_dRo", "f_U", "f_rank", "n_parts", "gen_frames")
PRESET_W = {"aggressive": 0.0, "neutral": 1.0, "defensive": 3.0}


def load_nores(data_dir=None):
    p = Path(data_dir or config.DATA) / "champ_nores.json"
    return set(json.load(open(p))["no_res"]) if p.exists() else set()


def attack_ranges(champ_names, data_dir=None):
    try:
        from ..dtg.segments import load_attack_ranges
        ar, r_def = load_attack_ranges(data_dir)
        return np.array([ar.get(c, r_def) for c in champ_names], np.float32)
    except Exception:
        return np.full(len(champ_names), utility.DEFAULT_RANGE, np.float32)


def window_slices(seg, rec, W=None, T_F=None):
    W = W or config.W
    T_F = T_F or config.T_F
    g = rec["g_loc"]
    return dict(past_pos=seg["pos"][g - W:g], past_feat=seg["feat"][g - W:g], fut_pos=seg["pos"][g:g + T_F],
                fut_feat=seg["feat"][g:g + T_F], champ=[str(c) for c in seg["champ"]], team=np.asarray(seg["team"]),
                origin=seg["pos"][g - 1], alive=1.0 - seg["feat"][g:g + T_F, :, scoring.IS_DEAD], seg_start=int(seg["seg_bounds"][rec["si"]][0]))


def registry_batch(seg, rec, device, sampler=None):
    from ..generators import registry
    if hasattr(registry, "batch_from_segment"):
        return registry.batch_from_segment(seg, rec, device=device)
    sl = window_slices(seg, rec)
    sig = inspect.signature(registry.make_batch).parameters
    kw = {k: v for k, v in dict(past_pos=sl["past_pos"], feat=sl["past_feat"], champ=sl["champ"], team=sl["team"], fut_pos=sl["fut_pos"],
                                alive=sl["alive"], device=device, rec=rec, seg=seg).items() if k in sig}
    return registry.make_batch(**kw)


def sample_candidates(sampler, batch, S, chunk, seed):
    outs_p, outs_v = [], []
    for c in range((S + chunk - 1) // chunk):
        p, v = sampler.sample(batch, chunk, seed * 1000 + c)
        p, v = (x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x) for x in (p, v))
        if p.ndim == 5:
            p, v = p[0], v[0]
        outs_p.append(p.astype(np.float32))
        outs_v.append(v.astype(np.float32))
    return np.concatenate(outs_p)[:S], np.concatenate(outs_v)[:S]


def score_fight(rec, d, seg, abs_pos, vit, tfgn, probs_fn, nores, rngs, ally=100, rule="paper", w=1.0, eta1=0.0, eta2=0.0, eps=0.0,
                presets=None):
    p_base, p_cand, ar, orr = scoring.score_joint(tfgn, rec, ally, abs_pos, d, seg, vit=vit, nores=nores, probs_fn=probs_fn)
    Ra_b, Ro_b, Ra, Ro = scoring.risk_means(p_base, p_cand, ar, orr)
    dRa, dRo = Ra - Ra_b, Ro - Ro_b
    if rule == "paper":
        U = utility.utility_paper_run(Ra, Ro, Ra_b, Ro_b, eta=0.5, eps=0.0)["U"]
    else:
        U = utility.utility(dRa, dRo, w=w, eta1=eta1, eta2=eta2, eps=eps)
    sl = window_slices(seg, rec)
    form = utility.form_flags(abs_pos, sl["alive"], sl["team"], rngs)
    row = utility.selection_row(Ra, Ro, Ra_b, Ro_b, U, form)
    if presets:
        row["presets"] = {}
        for name in presets:
            pw = PRESET_W[name] if isinstance(name, str) else float(name)
            Up = utility.preset_utility(dRa, dRo, pw)
            k = int(np.argmax(Up))
            row["presets"][str(name)] = dict(w=pw, k=k, dRa=float(dRa[k]), dRo=float(dRo[k]), U=float(Up[k]))
    return row, p_base, p_cand, form


def done_fights(out_p):
    if not Path(out_p).exists():
        return set()
    return {json.loads(l)["fight"] for l in open(out_p) if l.strip()}


def recommend(gen, gen_seed=42, tfgn_ckpt=None, fights="all", S=1024, chunk=64, shard=0, nshard=1, limit=0, out=None, device="cuda",
              presets=None, sampler=None, tfgn=None, probs_fn=None, batch_fn=None, data_dir=None, ally=100, rule="paper", w=1.0,
              eta1=0.0, eta2=0.0, eps=0.0, save_probs=False, log_every=20):
    data_dir = Path(data_dir or config.DATA)
    out = Path(out or (config.RESULTS / "recommend"))
    out_d = out / f"{gen}_s{gen_seed}"
    out_d.mkdir(parents=True, exist_ok=True)
    out_p = out_d / f"shard{shard}.jsonl"
    err_p = out_d / f"errors_shard{shard}.jsonl"
    done = done_fights(out_p)
    todo = [(i, r) for j, (i, r) in enumerate(align.fight_list(fights, data_dir)) if j % nshard == shard and r["fight"] not in done]
    if limit:
        todo = todo[:limit]
    if sampler is None:
        from ..generators.registry import load_generator
        sampler = load_generator(gen, gen_seed, data_dir / "checkpoints", device)
    if tfgn is None:
        from ..tfgn.evaluate import load_tfgn
        tfgn = load_tfgn(tfgn_ckpt or (data_dir / "checkpoints" / "tfgn_s42.pt"), device)
    probs_fn = probs_fn or scoring.default_probs_fn()
    nores = load_nores(data_dir)
    t0 = time.time()
    n_skipped = 0
    with open(out_p, "a") as fo:
        for j, (i, rec) in enumerate(todo):
            try:
                d = io.load_fight(data_dir / "tensors_tau14c" / "test" / rec["fight"])
                seg = io.load_segment(align.segment_path(rec, data_dir))
                batch = batch_fn(seg, rec, device) if batch_fn else registry_batch(seg, rec, device, sampler)
                abs_pos, vit = sample_candidates(sampler, batch, S, chunk, i)
                if isinstance(batch, dict) and "rng" in batch:
                    r0 = batch["rng"][0]
                    rngs = r0.detach().cpu().numpy() if hasattr(r0, "detach") else np.asarray(r0)
                else:
                    rngs = attack_ranges([str(c) for c in seg["champ"]], data_dir)
                row, p_base, p_cand, form = score_fight(rec, d, seg, abs_pos, vit, tfgn, probs_fn, nores, rngs, ally, rule, w, eta1, eta2, eps,
                                                        presets)
                row.update(fight=rec["fight"], i=int(i), kind=rec.get("kind", "aligned"), n_parts=int(rec["n_parts"]),
                           gen_frames=int(rec["a_loc"] - rec["g_loc"]))
                if save_probs:
                    (out_d / "pc").mkdir(exist_ok=True)
                    np.savez_compressed(out_d / "pc" / rec["fight"], p_base=np.asarray(p_base, np.float32), p_cand=np.asarray(p_cand, np.float16),
                                        form=np.asarray(form, bool))
                fo.write(json.dumps(row) + "\n")
                fo.flush()
            except Exception as ex:
                n_skipped += 1
                with open(err_p, "a") as fe:
                    fe.write(json.dumps(dict(fight=rec["fight"], i=int(i), err=repr(ex), tb=traceback.format_exc())) + "\n")
                print(f"skip {rec['fight']}: {ex!r}", flush=True)
            if log_every and ((j + 1) % log_every == 0 or j + 1 == len(todo)):
                el = time.time() - t0
                print(f"[{gen} s{gen_seed} {j+1}/{len(todo)}] {el/60:.1f} min, ETA {el/(j+1)*(len(todo)-j-1)/60:.0f} min", flush=True)
    return dict(out=str(out_p), n_done=len(todo) - n_skipped, n_skipped=n_skipped)


def load_rows(out_d):
    rows = {}
    for f in sorted(glob.glob(str(Path(out_d) / "shard*.jsonl"))):
        for l in open(f):
            if l.strip():
                r = json.loads(l)
                rows.setdefault(r["fight"], r)
    return list(rows.values())


def cluster_boot(names, vals, B=2000, seed=0):
    match = np.array([re.sub(r"_e\d+(\.npz)?$", "", n) for n in names])
    um, inv = np.unique(match, return_inverse=True)
    rng = np.random.default_rng(seed)
    v = np.asarray(vals, float)
    bs = []
    for _ in range(B):
        wgt = np.bincount(rng.integers(len(um), size=len(um)), minlength=len(um))[inv]
        bs.append((wgt * v).sum() / wgt.sum())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _agg(rows, B=2000):
    if not rows:
        return dict(n=0)
    names = [r["fight"] for r in rows]
    g = lambda k, rs: float(np.mean([r[k] for r in rs]))
    fr = [r for r in rows if "f_U" in r]
    out = dict(n=len(rows), dRa=g("dRa", rows), dRo=g("dRo", rows), U=g("U", rows), improved=g("improved", rows),
               dRa_ci=cluster_boot(names, [r["dRa"] for r in rows], B), dRo_ci=cluster_boot(names, [r["dRo"] for r in rows], B),
               best_is_form=g("best_is_form", rows), pool_form_rate=g("form_rate", rows), n_form=len(fr))
    if fr:
        fn = [r["fight"] for r in fr]
        out["team_scale_only"] = dict(n=len(fr), dRa=g("f_dRa", fr), dRo=g("f_dRo", fr), U=g("f_U", fr), rank=g("f_rank", fr),
                                      dRa_ci=cluster_boot(fn, [r["f_dRa"] for r in fr], B), dRo_ci=cluster_boot(fn, [r["f_dRo"] for r in fr], B))
    if rows and "presets" in rows[0]:
        out["presets"] = {name: dict(dRa=float(np.mean([r["presets"][name]["dRa"] for r in rows if name in r.get("presets", {})])),
                                     dRo=float(np.mean([r["presets"][name]["dRo"] for r in rows if name in r.get("presets", {})])))
                          for name in rows[0]["presets"]}
    return out


def summarize(out_d, B=2000):
    rows = load_rows(out_d)
    res = dict(source=str(out_d), n_rows=len(rows), note="pp values are fractions; interval = match-clustered percentile bootstrap",
               all=_agg(rows, B), aligned=_agg([r for r in rows if r.get("kind", "aligned") == "aligned"], B),
               recovered=_agg([r for r in rows if r.get("kind") == "recovered"], B))
    io.save_json(res, Path(out_d) / "summary.json")
    return res
