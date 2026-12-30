# Folio test plan: AGREED (30 Dec 2026, about 10:05 AM CT)


## What changed from v1
- Checkpoints are chosen on a dev half of the held-out set and reported on the test half (old numbers re-scored, free).
- Every checkpoint is temperature-scaled before comparing (separates real gains from calibration, free).
- Seeds: 3 per arm at d6; a pass needs > 3 standard deviations of the paired seed difference.
- Controls added: label smoothing 0.1/0.2; a bigger untaught model at equal GPU dollars (teacher cost counted).
- Gains are reported as an effective-data multiplier D'/D (taught on D equals untaught on D'), as in Kim et al. 2025.
- Scale model matched on scaling parameters: Folio ~10 unique tokens per scaling parameter per pass
  (d20 = 435M scaling params, ~4.5B tokens); d8 (~42M) on a ~440M-token slice.
- Teachers mimic Folio's condition: trained on part of the data, then continued one pass over the rest.
- WSD schedule (constant LR, then cooldown branches) gives several pass counts from one run.
- Teacher outputs cached as sampled sparse logits (about 12 tokens per position, 3 bytes each; Anshumann et al. 2025).
- Default teacher weight alpha = 0.5 constant (as in E1/E3/W3); fade only if it wins.
- Dropped: ten teachers; same-size rehearsal; the "capacity gap" and "more teachers beat fewer" claims (single-seed noise;
  ensembles already published).

## Tests (order and gates)
| # | Test | Cost |
|---|---|---|
| A | Dev/test split; temperature-scale and re-score all checkpoints | $0 |
| B | d6 noise floor: 3 seeds untaught 3p + 3 seeds taught | $1.0 |
| C | Fair tutor (teacher read only the same 50M), 3 seeds, 3p and 8p | $1.5 |
| D | d6 8p: label smoothing 0.1 / 0.2; d8 untaught at equal dollars | $1.5 |
| E | Cache arms: live / one fixed 12-token cache / two caches alternated by pass / 16 cached, 8 per pass | $1.0 |
| F | Untaught d8 data curve (225M / 450M / 900M) for D'/D | $4 |
| G | Scale teachers (d8 x2, d6, d4) on 1/3 of the slice, then one pass over the rest | $5 |
| H | d8 student, WSD 16p, branches at 7/10/13/16: untaught; taught by 1/3-data teachers; taught by continued teachers; continued + fade | $16 |
| H2 | d10 untaught at equal dollars (WSD 16p) | $5 |
| I | Second seed of H's winner and of untaught | $8 |
| J | W3 (small teaching big) with 2 more seeds of both arms | $22 |
| K-T | Continue the existing d12 trio one pass over the rest of the library | $9 |
| K | d12 whole library, 7p WSD branch, winning recipe vs untaught (gated) | $25 |
| L | 1,000-item period cloze set (frozen, hashed, test split only) + 50-prompt blind generation check (sanity only) | $0.5 |
| | Total | about $99.5 |
Gates: A-E first (about $5). Then F, G, H, H2 (about $30). Then J and I. K-T and K only if the taught d8 beats the untaught d8
AND the untaught d10 at equal dollars, by > 3 SD after temperature scaling. Fallback if over budget: K stops at 5 passes.
Free code needed first: dev/test split scorer, temperature scaling, WSD branch resume, sampled-logit cache writer and reader,
label smoothing flag, cloze set builder.

## Folio (final design, decided after the tests)
0.9B d20, library + scan80 (~4.5B tokens), FP8, weight decay 1.4, WSD with cooldown branches at 7/10/13 passes (pass count
picked on dev afterwards), about $145 at 10 passes. Teachers: two Octavo branches + Duodecimo, each continued one pass over
the scans (about $23), so teachers read only text Folio reads. Cached sampled teacher outputs (~160 GB). Alpha 0.5 constant.
Sextodecimo and tiny models only if H shows they help. A 2B Folio is not justified at 4.5B unique tokens.

## Claims to earn
(a) Smaller teachers lift a bigger student on the same data over many passes (W3 with 3 seeds).
(b) Teachers extend the number of useful passes (H).
(c) One fixed soft-target cache can be reused across passes (E); Kim et al. advise never to repeat teacher data.
All as D'/D against a tuned weight-decay baseline and a bigger untaught model at equal dollars.
Sources: Kim et al. 2025 arXiv 2509.14786; Anshumann et al. 2025 arXiv 2503.16870; Hagele et al. 2024 (WSD);
Muennighoff et al. 2023; Furlanello et al. 2018; Burns et al. 2023; Yuan et al. 2020; Stanton et al. 2021.
