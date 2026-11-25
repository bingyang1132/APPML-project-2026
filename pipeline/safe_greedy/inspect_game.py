"""Replay one run_matches.py game and print the last decisions of one side with hands and option scores.

    python inspect_game.py --a safe_greedy --b greedy --seed 5013 --a-side USA [--last 12] [--who A]
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_matches import make  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--a-side", required=True)
    ap.add_argument("--last", type=int, default=12); ap.add_argument("--who", default="A")
    ap.add_argument("--types", default="", help="comma list of decision types to show (default all)")
    args = ap.parse_args()
    from twilight import Game, Side
    from twilight.observe import observe
    a_side = Side.from_label(args.a_side)
    agents = {a_side: make(args.a, args.seed), a_side.opponent: make(args.b, args.seed + 9999)}
    names = {a_side: "A", a_side.opponent: "B"}
    game = Game(seed=args.seed)
    rec = []
    while game.decision is not None:
        d = game.decision
        st = game.state
        ag = agents[d.player]
        r = ag.act(game, d)
        a = r[0] if isinstance(r, tuple) else r
        if names[d.player] == args.who and (not args.types or d.type.value in args.types.split(",")):
            scores = []
            if hasattr(ag, "_value"):
                obs = observe(st, d.player, d)
                scores = [(round(ag._value(game, d, d.player, o, obs), 2), o.key) for o in d.options]
            rec.append(f"T{st.turn}/AR{st.action_round} DEFCON {st.defcon} VP {st.vp:+d} mil {st.military_ops} "
                       f"{d.type.value} '{d.prompt[:70]}' hand={sorted(st.hand(d.player))} -> {a.key}\n"
                       f"      {r[1] if isinstance(r, tuple) else ''}\n      {scores}")
        game.step(a)
    for line in rec[-args.last:]:
        print(line)
    print(game.state.winner, game.state.win_reason)
    for e in game.state.log[-10:]:
        print("   ", e)


if __name__ == "__main__":
    main()
