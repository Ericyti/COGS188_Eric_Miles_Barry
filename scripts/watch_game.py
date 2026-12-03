"""Play one game and print the boards at the end of each Age, then the final scores.

  python scripts/watch_game.py
  python scripts/watch_game.py --agents mc:n_sims=50 greedy random --seed 7
"""
import argparse

from SevenWonEnv.envs.SevenWonderEnv import SevenWonderEnv
from wonders.agents import make_agent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", nargs="+", default=["mc:n_sims=50", "greedy", "random"],
                        help="one agent spec per seat (the number of agents = number of players)")
    parser.add_argument("--seed", type=int, default=42, help="change for a different deal")
    args = parser.parse_args(argv)

    env = SevenWonderEnv(player=len(args.agents), seed=args.seed)
    env.setPersonality([make_agent(spec) for spec in args.agents])
    while not env.done:
        env.play_turn()
        if env.turn == 0 or env.done:  # end of an Age
            print("--- end of Age {} ---".format(3 if env.done else env.age - 1))
            env.render()
            print()

    print("Final scores:")
    for seat, r in env.results().items():
        print("  P{} {:<14} {:>3} VP  margin {:+d}{}".format(
            seat, args.agents[seat - 1], r["score"], r["margin"], "  <- winner" if r["won"] else ""))


if __name__ == "__main__":
    main()
