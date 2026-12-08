"""Hidden information: what one seat knows, worlds consistent with it, and checks that a world is possible.

A *world* is a complete record of the game so far: for every Age, the 7 cards dealt in each hand ("packet",
named by the seat it was dealt to) and which card every move took out of it. The real game is one world.
``sampleWorld`` draws another world that a given seat cannot tell apart from the real one, using only that
seat's observations:

* every hand it has held and every move it made (perfect recall);
* who held which packet when (passing is fixed by the rules) and the kind of every move: a build shows the
  card, a wonder stage or a discard only shows that a card was used;
* every card Halicarnassus built from the discard pile and when, and if the seat *is* Halicarnassus the whole
  pile it looked through each time (a look that found nothing to build is public too);
* the public cities, the hand sizes and the size of the discard pile.

The seat's knowledge splits the hidden cards into groups whose contents it knows as a set: the cards that
left a packet between two times the seat held it; the cards that left it after the seat last held it, plus
the hand still being played; and, per Age, the "pool" of cards it never saw (in Age III with a random draw of
the guilds it has not seen). Public facts that tie groups together are imposed first, by a randomized
depth-first search: a card Halicarnassus took must have been discarded before that; Halicarnassus' own looks
fix exactly which cards were discarded between them; a look that found nothing buildable means every card
in the pile was one Halicarnassus had already built. The rest of each group is shuffled into its remaining
places. Worlds are therefore valid but only approximately uniform over all consistent worlds.

Every sample is checked before use (``determinize`` in the env): ``checkWorld`` must find no physical problem
(7 cards per packet, deck contents and guild count, passing direction, each move's card was in the hand,
discard pile history, cities match their moves, total card count) and ``seatView`` - everything the seat
has observed - must be identical for the sample and the real game. A failure raises InconsistentWorld.
"""
from collections import Counter

from SevenWonEnv.envs.mainGameEnv.PlayerClass import BUILD, BUILD_FREE, DISCARD, WONDER

PUBLIC = (BUILD, BUILD_FREE)
TURNS_PER_AGE = 6
HAND = "hand"
SEARCH_LIMIT = 200000


class InconsistentWorld(RuntimeError):
    """A game record or a sampled world breaks the rules or contradicts what a seat saw."""


def moveTime(age, index):
    """Order of the `index`-th move of an Age: turns are (age, turn, 0); the end-of-Age card is (age, 6, 1)."""
    return (age, index + 1, 0) if index < TURNS_PER_AGE else (age, TURNS_PER_AGE, 1)


def lookTime(entry):
    """Halicarnassus looks through the pile after the turn's moves and after any end-of-Age discards."""
    return (entry["age"], entry["turn"], 2)


def ageSteps(env, age):
    """(records, final): the turn records of `age`, plus the end-of-Age record once the Age is over."""
    rec = env.history[age]
    final = rec["end"] is not None
    return list(rec["turns"]) + ([rec["end"]] if final else []), final


def recordComplete(env):
    """True if every Age so far has a full record (false only for hand-made test positions)."""
    for age in range(1, env.age + 1):
        rec = env.history.get(age)
        if rec is None:
            return False
        final = rec["end"] is not None
        if age < env.age and not final:
            return False
        if len(rec["turns"]) != (TURNS_PER_AGE if final else env.turn):
            return False
    return True


def _holders(packets):
    return {packet: seat for seat, packet in packets.items()}


def _sub(a, b, what):
    """Multiset a - b, raising if b is not contained in a."""
    out = Counter(a)
    for name in sorted(b):
        k = b[name]
        if k <= 0:
            continue
        if out[name] < k:
            raise InconsistentWorld("{}: {!r} x{} is not available".format(what, name, k))
        out[name] -= k
        if not out[name]:
            del out[name]
    return out


def deckInfo(env, age):
    """(non-guild name counts, guild candidates (sorted names, Age III only), name -> Card) for `age`."""
    cards, guilds = env._deckCards(age)
    byName = {}
    for c in cards + guilds:
        byName.setdefault(c.name, c)
    return Counter(c.name for c in cards), sorted({g.name for g in guilds}), byName


def guildsPerGame(n):
    """Guilds in an Age III deck for `n` players."""
    return n + 2


class Slot:
    """A hidden card: a move whose card `seat` did not see, or a card in an opponent's current hand."""

    __slots__ = ("age", "packet", "index", "time", "kind", "group", "owner")

    def __init__(self, age, packet, index, time, kind, group, owner):
        self.age, self.packet, self.index, self.time = age, packet, index, time
        self.kind, self.group, self.owner = kind, group, owner


class Knowledge:
    """What `seat` knows about the hidden cards, organised for sampling."""

    def __init__(self, env, seat):
        self.seat = seat
        self.n = env.player
        self.age = env.age
        self.decks = {age: deckInfo(env, age) for age in range(1, 4)}
        self.slots = []  # [Slot]
        self.groups = []  # [{"age", "names": Counter, "slots": [slot ids], "pool": bool}]
        self.knownDiscards = []  # [(time, age, name)]: discards whose card the seat saw (its own)
        self.packets = {}  # age -> packet -> (moves [(holder, action, name or None)], views {index: names}, hand)
        self.placedGuilds = []
        self.requiredGuilds = []
        self.looks = []
        self.windows = None
        for age in range(1, env.age + 1):
            self._readAge(env, age)
        self._readLooks(env)

    # -------------------------------------------------------------- structure
    def _slot(self, age, packet, index, kind, group, owner):
        time = moveTime(age, index) if index is not None else None
        self.slots.append(Slot(age, packet, index, time, kind, group, owner))
        return len(self.slots) - 1

    def _group(self, age, names, slotIds, pool=False):
        gid = len(self.groups)
        self.groups.append({"age": age, "names": Counter(names), "slots": slotIds, "pool": pool})
        for sid in slotIds:
            self.slots[sid].group = gid
        return gid

    def _readAge(self, env, age):
        seat = self.seat
        steps, final = ageSteps(env, age)
        current = _holders(env.packet) if not final else None
        placed, poolSlots = Counter(), []
        self.packets[age] = {}
        for packet in range(1, self.n + 1):
            moves, views = [], {}
            for i, rec in enumerate(steps):
                holder = _holders(rec["packets"])[packet]
                action, card = rec["events"][holder]
                name = card.name if holder == seat or action in PUBLIC else None
                moves.append((holder, action, name))
                if holder == seat:
                    views[i] = [c.name for c in rec["hands"][seat]]
            hand = None  # (holder now, hand size) while the Age is being played
            if not final:
                holderNow = current[packet]
                hand = (holderNow, len(env.playerList[holderNow].hand))
                if holderNow == seat:
                    views[len(moves)] = [c.name for c in env.playerList[seat].hand]
            self.packets[age][packet] = (moves, views, hand)

            def hidden(i, owner):
                return self._slot(age, packet, i, moves[i][1], None, owner)

            def handSlots():
                return [self._slot(age, packet, None, HAND, None, hand[0]) for _ in range(hand[1])]

            order = sorted(views)
            for i in range(order[0] if order else len(moves)):  # before the seat first held it
                if moves[i][2] is not None:
                    placed[moves[i][2]] += 1
                else:
                    poolSlots.append(hidden(i, moves[i][0]))
            if not order:
                if hand is not None:
                    poolSlots.extend(handSlots())
                continue
            placed.update(views[order[0]])
            ends = order[1:] + ([None] if order[-1] < len(moves) else [])
            for a, b in zip(order, ends):  # between two views, or after the last one
                rest = _sub(Counter(views[a]), Counter([moves[a][2]]), "own move")
                if moves[a][1] == DISCARD:
                    self.knownDiscards.append((moveTime(age, a), age, moves[a][2]))
                if b is not None:
                    rest = _sub(rest, Counter(views[b]), "hand seen again")
                slots = []
                for i in range(a + 1, len(moves) if b is None else b):
                    if moves[i][2] is not None:
                        rest = _sub(rest, Counter([moves[i][2]]), "public move")
                    else:
                        slots.append(hidden(i, moves[i][0]))
                if b is None and hand is not None:
                    slots.extend(handSlots())
                if sum(rest.values()) != len(slots):
                    raise InconsistentWorld("group size mismatch in Age {}".format(age))
                self._group(age, rest, slots)
        names, guilds, _ = self.decks[age]
        placedGuilds = sorted(g for g in placed if g in guilds)
        if any(placed[g] != 1 for g in placedGuilds):
            raise InconsistentWorld("a guild was seen twice")
        pool = _sub(names, Counter({k: v for k, v in placed.items() if k not in guilds}), "Age {} deck".format(age))
        size = sum(pool.values()) + (guildsPerGame(self.n) - len(placedGuilds) if age == 3 else 0)
        if size != len(poolSlots):
            raise InconsistentWorld("Age {} pool has {} cards for {} places".format(age, size, len(poolSlots)))
        self._group(age, pool, poolSlots, pool=(age == 3))
        if age == 3:
            self.placedGuilds = placedGuilds

    def _readLooks(self, env):
        for entry in env.discardBuilds:
            look = {
                "time": lookTime(entry),
                "seat": entry["seat"],
                "name": entry["card"].name if entry["card"] is not None else None,
                "built": frozenset(entry["built"]),
                "pile": Counter(entry["pile"]) if entry["seat"] == self.seat else None,
            }
            self.looks.append(look)
        guilds = self.decks[3][1]
        need = set()
        for look in self.looks:
            if look["name"] in guilds:
                need.add(look["name"])
            if look["pile"] is not None:
                need.update(g for g in look["pile"] if g in guilds)
        self.requiredGuilds = sorted(need - set(self.placedGuilds))
        if self.age == 3 and len(self.placedGuilds) + len(self.requiredGuilds) > guildsPerGame(self.n):
            raise InconsistentWorld("too many guilds")
        mine = [look for look in self.looks if look["pile"] is not None]
        if mine:  # the seat is Halicarnassus: it saw the whole pile each time
            targets, before = [], Counter()
            for look in mine:
                targets.append(_sub(look["pile"], before, "pile seen by Halicarnassus"))
                before = look["pile"] - Counter([look["name"]] if look["name"] else [])
            self.windows = {"times": [look["time"] for look in mine], "targets": targets}

    def window(self, time):
        """Index of the gap between Halicarnassus' looks that `time` falls in (None: after the last look)."""
        for w, t in enumerate(self.windows["times"]):
            if time < t:
                return w
        return None

    def allowed(self, time):
        """Names a card discarded at `time` may have: looks that found nothing buildable restrict it."""
        out = None
        for look in self.looks:
            if look["name"] is None and look["pile"] is None and time < look["time"]:
                out = look["built"] if out is None else out & look["built"]
        return out


# ------------------------------------------------------------------ sampling
ATTEMPTS = 50


class _Retry(Exception):
    pass


def sampleWorld(kn, rng):
    """A world consistent with `kn`: {"moves": {age: {packet: [names]}}, "hands": {age: {packet: [names]}}}."""
    for _ in range(ATTEMPTS):
        avail = []
        for group in kn.groups:
            names = Counter(group["names"])
            if group["pool"]:  # Age III: which guilds are in the game
                guilds = kn.decks[3][1]
                need = guildsPerGame(kn.n) - len(kn.placedGuilds) - len(kn.requiredGuilds)
                spare = [g for g in guilds if g not in kn.placedGuilds and g not in kn.requiredGuilds]
                names.update(kn.requiredGuilds + rng.sample(spare, need))
            avail.append(names)
        assign = {}
        try:
            if kn.windows is not None:
                _pinWindows(kn, avail, assign, rng)
            else:
                _pinPublic(kn, avail, assign, rng)
        except _Retry:
            continue
        for gid, group in enumerate(kn.groups):
            free = [sid for sid in group["slots"] if sid not in assign]
            names = sorted(avail[gid].elements())
            if len(names) != len(free):
                raise InconsistentWorld("group fill mismatch")
            rng.shuffle(names)
            for sid, name in zip(free, names):
                assign[sid] = name
        return _assemble(kn, assign)
    raise InconsistentWorld("no world found that matches what seat {} saw".format(kn.seat))


def _flow(supply, capacity, rng):
    """Integer flow that uses all of `supply` {left: units} along edges `capacity` {(left, right): cap} without
    exceeding `capacity` or the right nodes' limits `capacity[(None, right)]`. Returns {(left, right): units}
    or None if impossible. Augmenting paths are tried in random order, so calls differ from each other."""
    lefts = sorted(supply)
    rights = sorted({r for l, r in capacity if l is not None})
    limit = {r: capacity.get((None, r)) for r in rights}
    edges = {l: [r for r in rights if capacity.get((l, r), 0) > 0] for l in lefts}
    flow, into = Counter(), Counter()

    def augment(l, seen):
        order = list(edges[l])
        rng.shuffle(order)
        for r in order:
            if r in seen or flow[(l, r)] >= capacity[(l, r)]:
                continue
            seen.add(r)
            if limit[r] is None or into[r] < limit[r]:
                flow[(l, r)] += 1
                into[r] += 1
                return True
            for l2 in lefts:  # r is full: move one of its units from l2 elsewhere
                if flow[(l2, r)] > 0 and augment(l2, seen):
                    flow[(l2, r)] -= 1
                    flow[(l, r)] += 1
                    return True
        return False

    units = [l for l in lefts for _ in range(supply[l])]
    rng.shuffle(units)
    for l in units:
        if not augment(l, set()):
            return None
    return {k: v for k, v in flow.items() if v > 0}


def _place(kn, slotIds, flow, left, avail, assign, rng):
    """Give `slotIds` (one left node's slots) the names `flow` sends from `left`."""
    names = sorted(x for (l, x), k in flow.items() if l == left for _ in range(k))
    rng.shuffle(names)
    for sid, x in zip(slotIds, names):
        assign[sid] = x
        avail[kn.slots[sid].group][x] -= 1


def _pinWindows(kn, avail, assign, rng):
    """Halicarnassus' own view: the discards made between its looks are exactly the cards it saw arrive."""
    remaining = [Counter(t) for t in kn.windows["targets"]]
    for time, _, name in kn.knownDiscards:
        w = kn.window(time)
        if w is not None:
            remaining[w] = _sub(remaining[w], Counter([name]), "own discard vs pile seen")
    for w, target in enumerate(remaining):
        byGroup = {}
        for sid, s in enumerate(kn.slots):
            if s.kind == DISCARD and kn.window(s.time) == w:
                byGroup.setdefault(s.group, []).append(sid)
        if sum(len(v) for v in byGroup.values()) != sum(target.values()):
            raise InconsistentWorld("pile seen by Halicarnassus has the wrong size")
        capacity = {(g, x): avail[g][x] for g in byGroup for x in avail[g] if avail[g][x] > 0 and target[x] > 0}
        capacity.update({(None, x): k for x, k in target.items()})
        flow = _flow({g: len(v) for g, v in byGroup.items()}, capacity, rng)
        if flow is None:
            raise _Retry
        for g in sorted(byGroup):
            _place(kn, byGroup[g], flow, g, avail, assign, rng)


def _pinPublic(kn, avail, assign, rng):
    """Every card Halicarnassus took must have been discarded before; every discard before a look that found
    nothing buildable must be a card Halicarnassus already had."""
    discardSlots = [sid for sid, s in enumerate(kn.slots) if s.kind == DISCARD]
    recoveries = [(look["time"], look["name"]) for look in kn.looks if look["name"] is not None]
    budget = [SEARCH_LIMIT]

    def restrictedFits():
        trial = {}
        for sid in discardSlots:
            s = kn.slots[sid]
            allowed = kn.allowed(s.time)
            if allowed is not None and sid not in assign:
                trial.setdefault(s.group, {}).setdefault(allowed, []).append(sid)
        plans = []
        for g in sorted(trial):
            classes = sorted(trial[g], key=lambda a: sorted(a))
            capacity = {(None, x): avail[g][x] for x in avail[g] if avail[g][x] > 0}
            for c, allowed in enumerate(classes):
                capacity.update({(c, x): len(trial[g][allowed]) for x in avail[g] if avail[g][x] > 0 and x in allowed})
            flow = _flow({c: len(trial[g][a]) for c, a in enumerate(classes)}, capacity, rng)
            if flow is None:
                return None
            plans.append((g, classes, flow))
        return plans, trial

    def search(todo):
        budget[0] -= 1
        if budget[0] < 0:
            raise _Retry
        if not todo:
            return restrictedFits()
        (time, name), rest = todo[0], todo[1:]
        if any(t < time and x == name for t, _, x in kn.knownDiscards) or any(
            kn.slots[sid].time < time and assign.get(sid) == name for sid in discardSlots
        ):
            return search(rest)
        options = []
        for sid in discardSlots:
            s = kn.slots[sid]
            allowed = kn.allowed(s.time)
            if sid not in assign and s.time < time and avail[s.group][name] > 0 and (allowed is None or name in allowed):
                options.append(sid)
        rng.shuffle(options)
        for sid in options:
            avail[kn.slots[sid].group][name] -= 1
            assign[sid] = name
            found = search(rest)
            if found is not None:
                return found
            avail[kn.slots[sid].group][name] += 1
            del assign[sid]
        return None

    found = search(recoveries)
    if found is None:
        raise _Retry
    plans, trial = found
    for g, classes, flow in plans:
        for c, allowed in enumerate(classes):
            _place(kn, trial[g][allowed], flow, c, avail, assign, rng)


def _assemble(kn, assign):
    moves, hands = {}, {}
    bySlot = {}
    for sid, s in enumerate(kn.slots):
        bySlot.setdefault((s.age, s.packet), []).append(sid)
    for age, packets in kn.packets.items():
        moves[age], hands[age] = {}, {}
        for packet, (seen, views, hand) in packets.items():
            names = [name for _, _, name in seen]
            held = []
            for sid in bySlot.get((age, packet), []):
                s = kn.slots[sid]
                if s.index is None:
                    held.append(assign[sid])
                else:
                    names[s.index] = assign[sid]
            if hand is not None and hand[0] == kn.seat:
                held = list(kn.packets[age][packet][1][len(seen)])
            moves[age][packet] = names
            hands[age][packet] = held
    return {"moves": moves, "hands": hands}


# ------------------------------------------------------------------ worlds
def replayPile(discards, looks):
    """Replay discards [(time, age, name)] and Halicarnassus' looks [(time, name or None)] in time order.

    Returns (final pile [(age, name)] in discard order, [pile names at each look]). The card taken is the
    earliest-discarded copy of that name, as in the engine. Raises if a taken card is not in the pile.
    """
    events = sorted([(t, 0, i) for i, (t, _, _) in enumerate(discards)] + [(t, 1, i) for i, (t, _) in enumerate(looks)])
    pile, seen = [], [None] * len(looks)
    for _, kind, i in events:
        if kind == 0:
            pile.append(discards[i][1:])
            continue
        seen[i] = [name for _, name in pile]
        name = looks[i][1]
        if name is not None:
            k = next((j for j, (_, x) in enumerate(pile) if x == name), None)
            if k is None:
                raise InconsistentWorld("Halicarnassus took {!r}, which was not in the pile".format(name))
            del pile[k]
    return pile, seen


def worldDiscards(env, moves=None):
    """[(time, age, name)] of every discard so far (from `moves` if given, else from the records)."""
    out = []
    for age in range(1, env.age + 1):
        steps, _ = ageSteps(env, age)
        for i, rec in enumerate(steps):
            for seat, packet in rec["packets"].items():
                action, card = rec["events"][seat]
                if action == DISCARD:
                    out.append((moveTime(age, i), age, moves[age][packet][i] if moves else card.name))
    return out


def applyWorld(env, sim, kn, world):
    """Write `world` into `sim` (a clone of `env`): hands, records, dealt decks, discard pile, looks."""
    seat = kn.seat
    cardOf = {age: kn.decks[age][2] for age in kn.decks}
    history = {}
    for age in range(1, env.age + 1):
        steps, final = ageSteps(env, age)
        moves, held = world["moves"][age], world["hands"][age]
        records = []
        for i, rec in enumerate(steps):
            hands, events = {}, {}
            for s, packet in rec["packets"].items():
                action, card = rec["events"][s]
                if s == seat:
                    hands[s] = list(rec["hands"][s])
                else:
                    hands[s] = [cardOf[age][x] for x in moves[packet][i:] + held[packet]]
                if s != seat and action not in PUBLIC:
                    card = cardOf[age][moves[packet][i]]
                events[s] = (action, card)
            records.append({"packets": dict(rec["packets"]), "hands": hands, "events": events})
        turns = len(env.history[age]["turns"])
        history[age] = {"turns": records[:turns], "end": records[turns] if final else None}
        sim.cardShuffled[age - 1] = [[cardOf[age][x] for x in moves[p] + held[p]] for p in range(1, kn.n + 1)]
        if not final:
            for packet, s in _holders(env.packet).items():
                if s != seat:
                    sim.playerList[s].assignHand([cardOf[age][x] for x in held[packet]])
    sim.history = history
    looks = [(lookTime(e), e["card"].name if e["card"] is not None else None) for e in env.discardBuilds]
    pile, seen = replayPile(worldDiscards(env, world["moves"]), looks)
    sim.discarded = [cardOf[age][name] for age, name in pile]
    sim.discardBuilds = [dict(entry, pile=names) for entry, names in zip(env.discardBuilds, seen)]


def sampleFallback(env, seat, rng):
    """Hand-made positions without a full record: the seat is assumed to know only its hand and the cities.

    Opponents' hands and the discard pile are drawn from the current Age's deck minus every card the seat can
    see. Never used for recorded games (recordComplete is true for every position reached by play_turn).
    """
    names, guilds, byName = deckInfo(env, env.age)
    seen = Counter(c.name for c in env.playerList[seat].hand)
    for s in env.seats():
        seen.update(c.name for c in env.playerList[s].card if c.name in byName)
    pool = Counter(names)
    if env.age == 3:
        known = sorted(g for g in guilds if seen[g])
        spare = [g for g in guilds if g not in known]
        pool.update(known + rng.sample(spare, max(0, guildsPerGame(env.player) - len(known))))
    pool = sorted((pool - seen).elements())
    rng.shuffle(pool)
    hands = {}
    for s in env.seats():
        if s != seat:
            size = len(env.playerList[s].hand)
            hands[s], pool = [byName[x] for x in pool[:size]], pool[size:]
    if len(pool) < len(env.discarded):
        raise InconsistentWorld("hand-made position: not enough unseen cards for the discard pile")
    return hands, [byName[x] for x in pool[: len(env.discarded)]]


# ------------------------------------------------------------------ checks
def _passTo(env, holder, age):
    """Who receives `holder`'s hand: the left neighbour in Ages I and III, the right one in Age II."""
    p = env.playerList[holder]
    return (p.left if age % 2 == 1 else p.right).player


def checkWorld(env):
    """Physical problems with a game record (real or sampled). [] if the world is possible."""
    problems = []
    if not recordComplete(env):
        return ["the record is incomplete"]
    n = env.player
    seats = list(env.seats())
    built = {s: [] for s in seats}  # (time, name)
    stages = Counter()
    for age in range(1, env.age + 1):
        steps, final = ageSteps(env, age)
        names, guilds, _ = deckInfo(env, age)
        if steps:
            mapping = steps[0]["packets"]
            initial = {p: Counter(c.name for c in steps[0]["hands"][_holders(mapping)[p]]) for p in seats}
        else:
            mapping = env.packet
            initial = {p: Counter(c.name for c in env.playerList[_holders(mapping)[p]].hand) for p in seats}
        if mapping != {s: s for s in seats}:
            problems.append("Age {}: hands not dealt to their own seats".format(age))
        total = Counter()
        for p in seats:
            if sum(initial[p].values()) != 7:
                problems.append("Age {} packet {} has {} cards".format(age, p, sum(initial[p].values())))
            total += initial[p]
            if Counter(c.name for c in env.cardShuffled[age - 1][p - 1]) != initial[p]:
                problems.append("Age {} packet {} differs from the dealt deck".format(age, p))
        guildCount = Counter({k: v for k, v in total.items() if k in guilds})
        if Counter({k: v for k, v in total.items() if k not in guilds}) != names:
            problems.append("Age {}: dealt cards are not the deck".format(age))
        if any(v > 1 for v in guildCount.values()) or sum(guildCount.values()) != (n + 2 if age == 3 else 0):
            problems.append("Age {}: wrong guilds".format(age))
        content = {p: Counter(initial[p]) for p in seats}
        for i, rec in enumerate(steps):
            if i and i < TURNS_PER_AGE:
                prev = steps[i - 1]["packets"]
                if rec["packets"] != {_passTo(env, s, age): q for s, q in prev.items()}:
                    problems.append("Age {} turn {}: hands passed the wrong way".format(age, i + 1))
            if i == TURNS_PER_AGE and rec["packets"] != steps[i - 1]["packets"]:
                problems.append("Age {}: end-of-Age cards moved".format(age))
            for s, p in rec["packets"].items():
                if Counter(c.name for c in rec["hands"][s]) != content[p]:
                    problems.append("Age {} move {}: seat {} hand is not what was left".format(age, i + 1, s))
                action, card = rec["events"][s]
                if content[p][card.name] <= 0:
                    problems.append("Age {} move {}: seat {} used a card it did not hold".format(age, i + 1, s))
                    continue
                content[p][card.name] -= 1
                if action in PUBLIC:
                    built[s].append((moveTime(age, i), card.name))
                elif action == WONDER:
                    stages[s] += 1
        if final:
            if any(sum(c.values()) for c in content.values()):
                problems.append("Age {}: cards left after the end of the Age".format(age))
        else:
            mapping = steps[-1]["packets"] if steps else env.packet
            if steps and env.phase != "resolve":
                mapping = {_passTo(env, s, age): q for s, q in mapping.items()}
            if env.packet != mapping:
                problems.append("Age {}: current holders are wrong".format(age))
            for s, p in env.packet.items():
                if Counter(c.name for c in env.playerList[s].hand) != content[p]:
                    problems.append("Age {}: seat {} hand is not what was left".format(age, s))
    looks = [(lookTime(e), e["card"].name if e["card"] is not None else None) for e in env.discardBuilds]
    try:
        pile, seen = replayPile(worldDiscards(env), looks)
    except InconsistentWorld as exc:
        problems.append(str(exc))
        pile, seen = [], [entry["pile"] for entry in env.discardBuilds]
    for entry, names, (time, name) in zip(env.discardBuilds, seen, looks):
        if Counter(entry["pile"]) != Counter(names):
            problems.append("pile recorded at {} differs from the replay".format(time))
        had = sorted(x for t, x in built[entry["seat"]] if t < time)
        if sorted(entry["built"]) != had:
            problems.append("Halicarnassus' city recorded at {} is wrong".format(time))
        if name is None and any(x not in entry["built"] for x in names):
            problems.append("Halicarnassus found nothing to build at {} but could have".format(time))
        if name is not None:
            if name in entry["built"]:
                problems.append("Halicarnassus built a duplicate at {}".format(time))
            built[entry["seat"]].append((time, name))
    if Counter(name for _, name in pile) != Counter(c.name for c in env.discarded):
        problems.append("discard pile differs from the replay")
    for s in seats:
        p = env.playerList[s]
        if Counter(c.name for c in p.card) != Counter(x for _, x in built[s]):
            problems.append("seat {}: city differs from its moves".format(s))
        if len({c.name for c in p.card}) != len(p.card):
            problems.append("seat {}: duplicate structure".format(s))
        if p.wonders.stage != stages[s]:
            problems.append("seat {}: wonder stages differ from its moves".format(s))
    cards = sum(len(p.hand) + len(p.card) + p.wonders.stage for p in env.playerList.values()) + len(env.discarded)
    if cards != 7 * n * env.age:
        problems.append("{} cards in play, {} dealt".format(cards, 7 * n * env.age))
    return problems


def seatView(env, seat):
    """Everything `seat` has observed, as a comparable value."""
    view = {
        "n": env.player,
        "age": env.age,
        "turn": env.turn,
        "done": env.done,
        "phase": env.phase,
        "packet": dict(env.packet),
        "hand": [c.name for c in env.playerList[seat].hand],
        "sizes": {s: len(env.playerList[s].hand) for s in env.seats()},
        "pile": len(env.discarded),
        "boards": {s: env.public_board(s) for s in env.seats()},
        "records": [],
        "looks": [],
    }
    for age in sorted(env.history):
        steps, final = ageSteps(env, age)
        for rec in steps:
            moves = {}
            for s, (action, card) in sorted(rec["events"].items()):
                moves[s] = (action, card.name if s == seat or action in PUBLIC else None)
            own = sorted(c.name for c in rec["hands"][seat])
            view["records"].append((age, sorted(rec["packets"].items()), moves, own))
        view["records"].append((age, "final" if final else "open"))
    for e in env.discardBuilds:
        view["looks"].append((
            e["age"], e["turn"], e["seat"], e["card"].name if e["card"] is not None else None,
            sorted(e["built"]), sorted(e["pile"]) if e["seat"] == seat else None,
        ))
    return view
