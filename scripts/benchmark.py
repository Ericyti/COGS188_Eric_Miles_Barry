"""How fast is the engine and each agent? Use this to size experiments (games, simulations per move, players).

  python scripts/benchmark.py --budgets 25 50 100 200
"""
import argparse
import time

from SevenWonEnv.envs.SevenWonderEnv import SevenWonderEnv
from SevenWonEnv.envs.mainGameEnv.Personality import RandomAI
from wonders.simulate import play_game


def ms_per_random_game(n, games):
    start = time.perf_counter()
    for seed in range(games):
        env = SevenWonderEnv(player=n, seed=seed)
        env.setPersonality([RandomAI] * n)
        env.play_game()
    return (time.perf_counter() - start) / games * 1000


def seconds_per_move(spec, n, games):
    per_move = []
    for seed in range(games):
        players, _ = play_game([spec] + ["random"] * (n - 1), seed=seed)
        per_move.append(players[0]["seconds_per_move"])
    return sum(per_move) / len(per_move)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--players", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    parser.add_argument("--budgets", type=int, nargs="+", default=[25, 50, 100, 200])
    parser.add_argument("--games", type=int, default=3, help="games per search-agent measurement")
    args = parser.parse_args(argv)

    print("Random self-play (one process):")
    for n in args.players:
        print("  {} players: {:6.2f} ms/game".format(n, ms_per_random_game(n, 200)))

    print("\nDecision time with the agent in seat 1 and random opponents (one process):")
    print("  {:<16} {:>8} {:>12} {:>14}".format("agent", "players", "s/move", "s/game (x18)"))
    for n in sorted({min(args.players), max(args.players)}):
        for spec in ["greedy"] + ["mc:n_sims={}".format(b) for b in args.budgets]:
            s = seconds_per_move(spec, n, 20 if spec == "greedy" else args.games)
            print("  {:<16} {:>8} {:>12.4f} {:>14.2f}".format(spec, n, s, s * 18))


if __name__ == "__main__":
    main()
