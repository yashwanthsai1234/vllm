# The bug in issue 70538, explained with what you now know

## Part 1: The story

A person runs a 27-billion-number model on one GPU. A drafter guesses 7 tokens ahead in each round. The person sets the drafter to **lucky mode**. In lucky mode, the drafter adds a little luck before it picks each guess.

Within one day, one answer breaks. The model writes "... She", then several hundred "!". Token ID 0 is "!". For two months before, in **top-guess mode**, this never happened. In top-guess mode, the drafter always picks its best candidate.

So the problem lives somewhere that only lucky mode uses.

## Part 2: The parts, and the words we use

| Word | Meaning |
| --- | --- |
| **request** | one question that a person sends; vLLM answers many at the same time |
| **round** | one pass of the main model; it checks the guesses of every request |
| **drafter** | the small model that guesses the next tokens |
| **place** | the position of a token in the text (1, 2, 3, ...) |
| **candidate** | one of 3 options that the drafter considers for a place |
| **score** | a number for each candidate; higher means a better fit |
| **walk** | the drafter's way to pick one candidate per place, place after place |
| **guess** | the candidate that the walk picks for a place |
| **guess list** | the drafter's chances for its candidates, saved for the check (lucky mode only) |
| **check** | the main model's test: keep each guess, or throw it away |
| **repair step** | after a throw-away, the main model picks its own token for that place |
| **slot** | the memory box that holds one guess |

```text
+------------------+     +------------------+     +------------------+
|  DRAFTER         |     |  GUESS LIST      |     |  MAIN MODEL      |
|  3 candidates    |     |  (lucky mode)    |     |  one round, one  |
|  and scores for  | --> |  the drafter's   | --> |  row per place,  |
|  each place      |     |  chances, saved  |     |  a chance list   |
+------------------+     +------------------+     |  for each row    |
        |                                         +------------------+
        v                                                  |
+------------------+                                       v
|  WALK            |                              +------------------+
|  picks one guess |  -- guesses into slots -->   |  CHECK, then     |
|  per place       |                              |  REPAIR STEP     |
+------------------+                              +------------------+
```

## Part 3: The walk, a small table at each place

At each place, the drafter has 3 candidates. Their scores depend on the guess at the place before. So the drafter makes a 3×3 table for each place:

- Each row is "what the walk picked at the place before".
- Each column is one candidate for this place.

The walk reads only the row of its last pick. Then it picks one column. At the first guessed place, there is no earlier pick. So the walk reads row 1 there.

```text
place 3 table             candidates at place 3
                          "the"   "her"   "a"
if place 2 = "opened"  →  [ 0.5    1.5    0.0 ]   ← the walk reads this row
if place 2 = "walked"  →  [ ...    ...    ... ]
if place 2 = "ran"     →  [ ...    ...    ... ]
```

The walk turns the row into chances with softmax, the same math as attention shares. In lucky mode, it adds luck and picks. Then it writes two things:

1. the guess, into the slot for this place;
2. in lucky mode only, the chances of the 3 candidates, into the guess list.

The guess list has room for all 151,936 tokens. Only the 3 candidates get a real chance. All other tokens get 0%. (Inside, vLLM stores the mask value −∞ for them.)

## Part 4: The flow of one round

```text
drafter makes a 3×3 score table for each place
   │
   ▼
walk: for each place, read one row, softmax, add luck, pick a guess
   │                 │
   │                 └─► lucky mode: save the 3 chances in the guess list
   ▼
guesses go into their slots
   │
   ▼
main model: one round, one row per place → a chance list per place
   │
   ▼
check each guess: keep if a random number < main chance ÷ guess chance
   │
   ▼
first throw-away → repair step picks a token from the leftover → round ends
```

## Part 5: Who talks to whom

```text
 drafter          walk           guess list        main model        repair step
    │──3×3 tables──►│                 │                 │                  │
    │               │──3 chances─────►│                 │                  │
    │               │──guesses (slots)─────────────────►│                  │
    │               │                 │◄─"guess chance?"│                  │
    │               │                 │──guess chance──►│                  │
    │               │                 │                 │──throw-away─────►│
    │               │                 │                 │◄──new token──────│
```

## Part 6: Worked example 1, a normal round

The text so far is "She" (place 1). The drafter guesses from place 2.

**Place 2.** This is the first guessed place, so the walk reads row 1 of the place 2 table.

| Candidate | Score | e^score | Guess chance | Main chance |
| --- | --- | --- | --- | --- |
| "opened" | 2.0 | 7.389 | 66.5% | 60% |
| "walked" | 1.0 | 2.718 | 24.5% | 25% |
| "ran" | 0.0 | 1 | 9.0% | 10% |
| all other tokens | −∞ | 0 | 0% | 5% together |

The row total is 11.107. The walk adds luck and picks "opened". The check runs:

- 60 ÷ 66.5 = 0.902.
- The random number is 0.4. It is below 0.902.
- The check keeps "opened".

**Place 3.** The walk reads the "opened" row.

| Candidate | Score | Guess chance | Main chance | Main − guess (negative → 0) |
| --- | --- | --- | --- | --- |
| "the" | 0.5 | 23.1% | 70% | 46.9 |
| "her" | 1.5 | 62.9% | 20% | 0 |
| "a" | 0.0 | 14.0% | 5% | 0 |
| all other tokens | −∞ | 0% | 5% together | 5 |

The walk picks "her".

- 20 ÷ 62.9 = 0.318.
- The random number is 0.7. It is not below 0.318.
- The check throws "her" away.

The repair step uses the last column. The total is 46.9 + 5 = 51.9. The repair step divides each number by this total. "the" gets 46.9 ÷ 51.9 = 90.4%. All other tokens get 5 ÷ 51.9 = 9.6%. The repair step picks "the".

Result: "She opened the". The round gives 2 tokens. Nothing is wrong.

## Part 7: Worked example 2, the bug

The text is "She". The place 2 row is broken. There are two ways to break it.

**Case A: one score is broken.** The row is "broken, 1.0, 0.0". A broken score carries the "not a real number" mark. Any math with it gives a broken result.

**Case B: all three scores are −∞.** Softmax takes e^score: e^−∞ = 0 for all three. The row total is 0. Each chance is 0 ÷ 0. 0 ÷ 0 is also "not a real number".

We checked both cases on the Mac. Both give a broken row total. Here is what happens next:

```text
 STEP                      WHAT HAPPENS                              RESULT
 1. guess list         broken total → every chance is broken     all 151,936 chances broken
 2. walk               still picks one candidate; say "opened"    "opened" in the slot
 3. check              "is 0.4 below 60 ÷ broken?" → "no"         throw "opened" away
 4. repair step        rule: count a token only if its guess      every token fails the rule
                       chance is below its main chance;           → every token gets 0%
                       broken chances fail the rule
 5. repair pick        luck cannot raise a 0% chance;             token ID 0 = "!"
                       all tokens tie; the first token wins
```

The text is now "She!". The person saw several hundred "!". We do not know yet why it repeats. One idea: the scores stay broken for that request.

**Why top-guess mode is safe.** In top-guess mode, the walk saves no guess list. The check treats each guess as 100% sure. The repair step uses only the main model's chances. No broken number can enter the check.

**Compare with the mask.** In attention, the mask puts −∞ in some cells of a row. Other cells in the row stay real, so softmax still works. In Case B, every cell of the row is −∞. Softmax then has nothing to share out. The same −∞ that hides the future on purpose breaks the math when it fills a whole row.

## Part 8: Worked example 3, the slot problem

Each request has 7 slots in a round, one per guessed place. The walk examines only the first slot: "does this slot belong to a real request?" It then trusts the other 6 slots.

Suppose the slot for place 6 belongs to no request in this round. The walk writes nothing into it. So that slot keeps the guess from an earlier round, for example "door".

```text
 place:     2         3        4        5        6          7        8
 slot:   "opened"  "her"   "door"   "and"    "door"      ...      ...
                                               ▲
                                     old guess from an earlier round
```

The check has a "no guess here" sign for such slots. The walk never writes this sign today.

We do not know yet whether this case really happens. The way vLLM fills the slots suggests that all 7 slots of a request belong together. The fix guards against it anyway.

## Part 9: The fix, and why it works

A vLLM team member wrote a fix on 19 August 2026. The team never added it to vLLM. It has four parts:

| Part | What it changes | Which problem |
| --- | --- | --- |
| A | Before the pick: a broken score becomes −∞ (0%). If the whole row is then 0%, the first candidate gets 100%. | example 2 |
| B | The walk examines every slot, not only the first. | example 3 |
| C | A slot that fails part B gets the "no guess here" sign. | example 3 |
| D | The guess list gets the same examination as in part B. | example 3 |

**Case A again, with part A.** The row "broken, 1.0, 0.0" becomes "−∞, 1.0, 0.0". The chances are now real: "opened" 0%, "walked" 73.1%, "ran" 26.9%. The check works as in example 1.

**Case B again, with part A.** The row becomes "opened" 100%, "walked" 0%, "ran" 0%.

- The check: 60 ÷ 100 = 0.6.
- Random number 0.4: keep "opened".
- Random number 0.8: throw "opened" away. The repair step takes main minus guess: "opened" 60 − 100 → 0, "walked" 25, "ran" 10, all other tokens 5. The total is 40. So "walked" gets 25 ÷ 40 = 62.5%, "ran" 25%, all other tokens 12.5%. The repair step picks from real chances.

```text
BEFORE                                  AFTER (part A)
broken row                              broken row
   │                                       │
   ▼                                       ▼
guess list: every chance broken         real chances (or first candidate 100%)
   │                                       │
   ▼                                       ▼
check: "no" → repair: all 0%            check works normally
   │                                       │
   ▼                                       ▼
first token wins: "!"                   a pick from real chances
```

## Part 10: What we still have to find

1. **Prove the tie on a GPU.** The Mac shows that the first token wins a tie. The GPU program must show the same. We rent one GPU for 1 to 2 hours to test this.
2. **Find why the scores break.** The fix stops the "!", but it does not explain the broken row. A 100% guess is also a poor guess, so the check throws it away more often. The reviewer of the August fix had a concern about this.

## Summary

In lucky mode, the drafter saves the chances of its 3 candidates for the check. If one score is broken, or all three are −∞, every saved chance becomes "not a real number". The check then throws the guess away. The repair step gives every token 0%. So the first token wins: ID 0, "!".
