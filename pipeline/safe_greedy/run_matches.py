"""Head-to-head games between baseline agents, both sides, fixed seeds, with ending / blame diagnostics.

    PYTHONPATH=<repo>/third_party/ts-env \
      python run_matches.py --a safe_greedy --b greedy \
      --games 200 --seed 5000 --workers 12 --out results/safe_greedy_vs_greedy.jsonl

--games is per side (A plays USSR on seeds seed..seed+games-1, then USA on the same seeds).
Agents: greedy, safe_random, random (ts-env), and this directory's safe_greedy, safe_greedy_nopunish,
safe_greedy_static, safe_greedy_static_nopunish; keyword overrides as ``safe_greedy:milops=0,clone_defcon=3``.
Runs on whatever `twilight` the interpreter imports (check the printed path). Rows are appended as games
finish; a cut run resumes.

Every row records how the game ended and who caused it (``end``): the loser, whether the loss was the
loser's own doing under the rules (``self_inflicted``), a category, and for those the last decisions and
log lines. It also records per-turn military operations and how each side used its cards.
"""
from __future__ import annotations

import argparse, collections, json, multiprocessing as mp, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make(spec, seed):
    from twilight.baselines import AGENTS
    import safe_greedy as sg
    name, _, kw = spec.partition(":")
    kwargs = {}
    for item in filter(None, kw.split(",")):
        k, v = item.split("=")
        kwargs[k] = int(v) if v.lstrip("-").isdigit() else (v == "True" if v in ("True", "False") else v)
    local = {"safe_greedy": sg.SafeGreedyAgent, "safe_greedy_nopunish": sg.SafeGreedyNoPunish,
             "safe_greedy_static": sg.SafeGreedyStatic, "safe_greedy_static_nopunish": sg.SafeGreedyStaticNoPunish}
    if name in local:
        a = local[name](seed=seed, **kwargs)
        a.name = spec
        return a
    return AGENTS[name](seed=seed)


ARGS = None


def _init(args):
    global ARGS
    ARGS = args


SCORED_RE = re.compile(r"^scored .*-> net ([+-]\d+) VP to USSR")
USE_RE = re.compile(r"^plays (.+?) for (\d) ops \((\w+)\)")


def card_usage(log, names):
    """Per side (A/B): how cards were used, from the game log."""
    from twilight.data import CARDS
    out = {w: collections.Counter() for w in ("A", "B")}
    scorer = None
    for e in log:
        sm = SCORED_RE.match(e.text)
        if sm and scorer is not None:
            net = int(sm.group(1))
            mine = net if scorer[1] == "USSR" else -net
            out[scorer[0]]["scoring_net_sum"] += mine
            out[scorer[0]]["scoring_neg"] += mine < 0
            scorer = None
            continue
        if e.player is None:
            continue
        who = names[e.player]
        t = e.text
        m = USE_RE.match(t)
        if m:
            out[who]["ops_" + m.group(3)] += 1
            if CARDS[m.group(1)].side is e.player.opponent:
                out[who]["opp_card_for_ops"] += 1
            continue
        if t.startswith("plays ") and t.endswith("for its event"):
            out[who]["event"] += 1
        elif t.startswith("plays ") and t.endswith("(scoring)"):
            out[who]["scoring_played"] += 1
            scorer = (who, e.player.label)
        elif t.startswith("space race "):
            out[who]["space"] += 1
            if "success" in t:
                out[who]["space_success"] += 1
        elif t.startswith("headline resolves: "):
            card = t[len("headline resolves: "):].split(" (")[0]
            c = CARDS[card]
            out[who]["headline"] += 1
            if c.is_scoring:
                scorer = (who, e.player.label)
            out[who]["headline_" + ("scoring" if c.is_scoring else "own" if c.side is e.player
                                    else "neutral" if c.side is None else "opp")] += 1
        elif t.startswith(("Quagmire:", "Bear Trap:")):
            out[who]["trap_round"] += 1
            if "escaped" in t:
                out[who]["trap_escape"] += 1
        elif t == "passes the action round":
            out[who]["pass"] += 1
        elif t.startswith("coup in "):
            out[who]["coup"] += 1
        elif t.startswith("realign"):
            out[who]["realign_roll"] += 1
        elif t.startswith("discards ") and "with no effect" in t:
            out[who]["discard_no_effect"] += 1
    return {w: dict(c) for w, c in out.items()}


MIL_RE = re.compile(r"military ops: USSR (\d+), US (\d+), required (\d+) -> (?:(USSR|US) \+(\d+) VP|no VP)")


def milops(log, names):
    """Per turn: military ops, requirement and VP awarded, by side (A/B)."""
    from twilight import Side
    rows = []
    for e in log:
        m = MIL_RE.match(e.text)
        if not m:
            continue
        u, a, req = int(m.group(1)), int(m.group(2)), int(m.group(3))
        gain_side = {"USSR": Side.USSR, "US": Side.USA}.get(m.group(4))
        vp = int(m.group(5) or 0)
        r = {"turn": e.turn, "required": req}
        for side, ops in ((Side.USSR, u), (Side.USA, a)):
            w = names[side]
            r["ops_" + w] = ops
            r["short_" + w] = max(0, req - ops)
            r["penalty_" + w] = vp if (gain_side is not None and gain_side is side.opponent) else 0
        rows.append(r)
    return rows


def _after_game_over(log) -> str:
    """The log line written right after "game over": what ended the game (the note comes first)."""
    idx = [i for i, e in enumerate(log) if e.text.startswith("game over")]
    if idx and idx[-1] + 1 < len(log):
        return log[idx[-1] + 1].text
    return ""


def classify_end(game, names, trail, last_card=None):
    """How the game ended and who caused it."""
    from twilight import Side
    from twilight.enums import Phase, WinReason
    st = game.state
    reason = st.win_reason
    w = st.winner
    loser_side = None if w is None else w.opponent
    loser = None if loser_side is None else names[loser_side]
    phasing = st.phasing_player
    info = {"loser": loser, "phasing": None if phasing is None else names[phasing],
            "headline": st.phase is Phase.HEADLINE or (trail and trail[-1][5] == "headline"),
            "playing_card": st.playing_card, "self_inflicted": False, "category": "normal"}
    if reason is None or w is None:
        return info
    last_decider = trail[-1][0] if trail else None
    log = st.log
    if reason is WinReason.DEFCON:
        info["self_inflicted"] = True
        info["category"] = "defcon_own_move" if last_decider == loser else "defcon_opponent_move"
    elif reason is WinReason.CUBAN_MISSILE_CRISIS:
        info["self_inflicted"] = True
        info["category"] = "cmc_coup"
    elif reason is WinReason.WARGAMES:
        res = [e for e in log if e.text.startswith("Wargames:") and "the game ends" in e.text]
        resolver = names[res[-1].player] if res and res[-1].player is not None else None
        if resolver == loser:
            info["self_inflicted"], info["category"] = True, "wargames_own"
        elif phasing is not None and names[phasing] == loser:
            info["self_inflicted"], info["category"] = True, "wargames_handed"
        else:
            info["category"] = "wargames_win"
    elif reason is WinReason.HELD_SCORING_CARD:
        info["self_inflicted"], info["category"] = True, "held_scoring"
        # a dilemma when the held card would have lost the game on the spot had it been played
        from twilight.data import CARDS
        from twilight.observe import observe
        obs = observe(st, loser_side)
        # judged on the VP before this turn end's military operations award (the last card decision's view)
        vp = st.vp
        mil = [e for e in log if e.text.startswith("military ops") and e.turn == st.turn]
        m = MIL_RE.match(mil[-1].text) if mil else None
        if m and m.group(4):
            vp += -int(m.group(5)) if m.group(4) == "USSR" else int(m.group(5))
        vp_for = vp if loser_side is Side.USSR else -vp
        for n in st.hand(loser_side):
            c = CARDS[n]
            if c.is_scoring and c.scoring_region is not None:
                net = obs.region(c.scoring_region).net_vp_for_observer
                if net <= -500 or vp_for + net <= -20:
                    info["dilemma"] = "held scoring card would have lost if played"
    elif reason is WinReason.EUROPE_CONTROL:
        pl = [e for e in log if e.text in ("plays Europe Scoring (scoring)", "headline resolves: Europe Scoring")]
        if st.final_scoring:
            info["category"] = "europe_final"
        elif pl and names.get(pl[-1].player) == loser:
            info["self_inflicted"], info["category"] = True, "europe_own_scoring"
        else:
            info["category"] = "europe_win"
    elif reason is WinReason.VICTORY_POINTS and _after_game_over(log).startswith("We Will Bury You resolves"):
        pl = [e for e in log if e.text.startswith("plays We Will Bury You")
              or e.text == "headline resolves: We Will Bury You"]
        if pl and names.get(pl[-1].player) == loser:
            info["self_inflicted"], info["category"] = True, "vp_wwby_own"  # the US played it for operations
        else:
            info["category"] = "vp_wwby"  # the USSR's event: only UN Intervention stops it
    elif reason is WinReason.VICTORY_POINTS:
        if st.phase is Phase.TURN_END or any("military ops" in e.text for e in log[-3:]):
            mil = [e for e in log if e.text.startswith("military ops")]
            if mil and "+" in mil[-1].text and mil[-1].turn == st.turn:
                info["self_inflicted"], info["category"] = True, "vp_milops_penalty"
            else:
                info["category"] = "vp_turn_end"
        elif phasing is not None and names[phasing] == loser:
            info["self_inflicted"], info["category"] = True, "vp_in_own_round"
        else:
            info["category"] = "vp_win"
    else:
        info["category"] = reason.value
    if reason is WinReason.HELD_SCORING_CARD and "dilemma" not in info:
        mine = [t for t in trail if t[0] == loser and t[1] == "play_card"]
        if last_card and "play_" + loser in last_card:
            mine = [last_card["play_" + loser]]
        if mine and mine[-1][8].startswith("lethal scoring held") and mine[-1][6] == st.turn:
            info["dilemma"] = "the held scoring card would have lost if played at the last card decision"
    if info["self_inflicted"] and "dilemma" not in info:
        # forced: the loser's last card decision in the final action round had only losing options
        mine = [t for t in trail if t[0] == loser and t[1] in ("play_card", "card_use", "headline")]
        if last_card and loser in last_card:
            mine = [last_card[loser]]
        if mine and "all options look losing" in mine[-1][8] and mine[-1][6] == st.turn:
            info["dilemma"] = "every option of the last card decision lost"
    return info


def one_game(job):
    from twilight import Game, Side
    from twilight.decisions import DecisionType
    seed, a_side = job
    a_side = Side.from_label(a_side)
    agents = {a_side: make(ARGS.a, seed), a_side.opponent: make(ARGS.b, seed + 9999)}
    names = {a_side: "A", a_side.opponent: "B"}
    tsum = {"A": 0.0, "B": 0.0}; nd = {"A": 0, "B": 0}
    game = Game(seed=seed); steps = 0
    trail = []
    last_card = {}  # per side: its latest play_card / card_use / headline entry
    t0 = time.perf_counter()
    while game.decision is not None and steps < ARGS.max_steps:
        d = game.decision
        who = names[d.player]
        t = time.perf_counter()
        r = agents[d.player].act(game, d)
        tsum[who] += time.perf_counter() - t; nd[who] += 1
        a = r[0] if isinstance(r, tuple) else r
        note = r[1] if isinstance(r, tuple) else ""
        if d.type is DecisionType.PLAY_CARD and hasattr(agents[d.player], "last_scores"):
            from twilight.data import CARDS
            lethal_sc = [x.value for v, x in agents[d.player].last_scores
                         if x.kind.value == "card" and CARDS[x.value].is_scoring and v <= -205]
            if lethal_sc:
                note = "lethal scoring held: " + ",".join(lethal_sc) + "; " + note
        trail.append((who, d.type.value, a.key, game.state.defcon, game.state.playing_card,
                      game.state.phase.value, game.state.turn, game.state.action_round, note[:200]))
        if d.type.value in ("play_card", "card_use", "headline"):
            last_card[who] = trail[-1]
        if d.type.value == "play_card":
            last_card["play_" + who] = trail[-1]
        trail = trail[-10:]
        game.step(a); steps += 1
    st = game.state
    aborted = game.decision is not None
    w = st.winner
    winner = None if aborted else ("draw" if w is None else names[w])
    reason = "aborted" if aborted else (st.win_reason.value if st.win_reason else "draw")
    row = {"seed": seed, "a_side": a_side.label, "a": ARGS.a, "b": ARGS.b, "winner": winner, "reason": reason,
           "final_turn": st.turn, "final_ar": st.action_round, "final_vp": st.vp, "defcon": st.defcon,
           "steps": steps, "aborted": aborted, "seconds": round(time.perf_counter() - t0, 2),
           "t_A": round(tsum["A"], 4), "n_A": nd["A"], "t_B": round(tsum["B"], 4), "n_B": nd["B"]}
    for who, side in (("A", a_side), ("B", a_side.opponent)):
        s = getattr(agents[side], "stats", None)
        if s:
            row["stats_" + who] = dict(s)
    if not aborted:
        row["end"] = classify_end(game, names, trail, last_card)
        if row["end"]["self_inflicted"]:
            row["trail"] = trail
            row["log"] = [str(e) for e in st.log[-14:]]
    row["milops"] = milops(st.log, names)
    row["usage"] = card_usage(st.log, names)
    return row


def wilson(k, n, z=1.96):
    import math
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--games", type=int, default=100, help="per side")
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import twilight
    print("twilight from", twilight.__file__, flush=True)
    jobs = [(args.seed + i, s) for s in ("USSR", "USA") for i in range(args.games)]
    done = set()
    try:
        for l in open(args.out):
            r = json.loads(l); done.add((r["seed"], r["a_side"]))
    except FileNotFoundError:
        pass
    jobs = [j for j in jobs if j not in done]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"{args.a} vs {args.b}: {len(jobs)} games to play ({len(done)} done)", flush=True)
    t0 = time.perf_counter()
    with open(args.out, "a") as f, mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, r in enumerate(pool.imap_unordered(one_game, jobs), 1):
            f.write(json.dumps(r) + "\n"); f.flush()
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)} games, {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    rows = [json.loads(l) for l in open(args.out)]
    n = len(rows); w = sum(r["winner"] == "A" for r in rows); lo, hi = wilson(w, n)
    print(f"{args.a} vs {args.b}: n={n} A wins {w} ({w/n:.1%}, {lo:.1%}-{hi:.1%})")


if __name__ == "__main__":
    main()
