# Town Hall cost sensitivity check (4-player mixed table)

`town_hall_mixed_4p_paired.csv` comes from the project review of December 7, 2026, not from
`scripts/run_experiments.py`, and the code that produced it is not in this repository.

The engine's card data (`card_list.json`) gives Town Hall a cost of two stone, one ore and one papyrus; the
first-edition card uses glass instead of papyrus. The review replayed 40 of the held-out mixed-table deals
(seeds between 5,000,000 and 5,000,195) in all four seat rotations, 160 games, once with the recorded cost
(`*_old`, identical to `results/final/mixed_4p/players.csv`) and once with the corrected cost (`*_new`).
One row per player per game: seed, rotation, seat, agent, win share, margin and score under each cost.

It covers only the four-player mixed lineup and does not replace a full rerun with corrected card data.
