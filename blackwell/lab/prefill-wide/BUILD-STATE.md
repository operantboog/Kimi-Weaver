# Wide grouped prefill: campaign state (2026-12-25T02:08Z)

Phase: engine window run 2026-12-25 (rules in PLAN.md). VERDICT: wide kernel alone gives nothing; with the prefill CPU lane off it is worth 5-6%, and lane plus kernel is +33%/+36%. See window 2.
Branch lab/prefill-wide, uncommitted. Ledger: DISCOVERY-LEDGER.jsonl (H1-H6).

## Window 2: CPU expert lane x wide kernel (PLAN.md amendment 2): PRIMARY PASS
One process, float sums, served v0.15 profile, context 139,264. 96 scored runs. Means; gains are medians over prompts.
| Prefill arm | 4,096 tok (8 prompts) | 2,400 tok (4 prompts) |
|---|---|---|
| served | 18.71 s, 218.9 tok/s | 12.26 s, 195.8 tok/s |
| wide kernel only | 18.64 s, +0.36% | 12.26 s, +0.02% |
| no CPU experts | 15.02 s, +24.7% (23.4..25.7) | 9.46 s, +29.5% (28.6..30.5) |
| both | 14.13 s, 289.9 tok/s, +32.7% (30.9..33.5) | 9.02 s, 266.2 tok/s, +35.7% (35.3..37.1) |
| both vs no CPU experts | +6.3% (5.8..7.2) | +5.0% (4.6..5.1) |

Repeat noise 0.1-0.3%. Mechanism held: in the served arm every card had finished before the CPU in 91 of 92 layers, with
4.6 s of a 4,096 chunk spent in the CPU join (5.4 s with the wide kernel). CPU took ~7,400 of 45,400 cold experts.
The scheduler assumes default costs of 0.5 us (GPU) and 100 us (CPU) per tile-stripe, which over-feeds the CPU.
Lowest card free 1,116 MiB, lowest host available 57.1 GiB, zero swap. All runs with a lab build; per-pass toggle.
Not tested: decode speed (its CPU share is untouched by the toggle), output quality, prompts over 8,192, warm-cache turns.

## Engine window 1 (served v0.15 profile, context 139,264, both arms in one process, ABBA)
| Prompt | Median gain | Per-prompt gains % | A/A | B/B |
|---|---|---|---|---|
| 8,192 tokens x 6 | +0.32% | 1.24 -1.28 0.68 0.73 -3.13 -0.04 | 3.46% | 1.94% |
| 2,400 tokens x 4 | +0.05% | -0.12 0.54 -0.02 0.11 | 0.23% | 0.48% |

The predicted +4% was wrong. Pass counts confirm the toggle worked (26/26 full chunks per arm).
Identity (EXACT_SUM=1, GPU_EXPERTS_ONLY=1): PASS. All 92 layers x 4 prompt sizes x 2 on-runs match off in digest and routing;
the off/off control matches too. Zero swap, lowest card free 1,056 MiB, lowest host available 56.7 GiB (timing boot).

LEAD, NOT A RESULT (post hoc, one prompt each, in the identity boot): 4,096 tokens 18,971 -> 17,768 ms (+6.8%), 2,400 tokens
11,481 -> 11,234 ms (+2.2%). That boot differs by GPU_EXPERTS_ONLY and EXACT_SUM. Hypothesis: the CPU expert lane sets the
pace in the served profile and hides the kernel gain. Test: 2x2 of CPU lane on/off and wide on/off with float sums.

## What exists
- csrc/k31_prefill_wide.cuh: kernels, host packer pack(), launch(). SM120 = all-async (H5), SM86 = fragment-staged (H4).
- patches/kimi-prefill-wide.patch: engine wiring, default off, switch K31_STRATA_PREFILL_WIDE=1 (0/1 only, else abort).
  Apply last: cold-bw-scale-gpu3, enq-fusion, prefill-overlap, prefill-chunked-ar, prefill-wide.
  Inactive with MXFP4 Down or non-Matryoshka layers. Extra memory when on: ~160 KiB host + ~160 KiB VRAM per card.
- tests/test_prefill_wide.py; bench.cu, build.sh, judge.sh here (build with -DENGINE for the exact engine path).

## Micro-lab result (synthetic weights/routes, cold L2, 1,654 assignments over 16 experts, medians of 15 pairs)
| Regime | SM120 chain v1 -> wide us | x | SM86 (3090) x |
|---|---|---|---|
| shallow schedule | 1133.6 -> 448.5 | 2.53 | 2.44 |
| deep schedule | 1526.8 -> 559.1 | 2.73 | 2.50 |
| full width | 1937.4 -> 712.7 | 2.71 | 2.51 |
| thin (1-33 tok/expert), shallow / full | 268.3 -> 208.9 / 299.0 -> 282.7 | 1.28 / 1.06 | 1.40 / 1.17 |

Bit-identical Q8, scales and EXACT_SUM cells; 6/6 mutants caught; 20/20 repeats; memcheck, racecheck, synccheck clean.
0 spills. All 109 existing kernels per arch have identical SASS with the patch applied.

## Limits
- ncu blocked (RmProfilingAdminOnly=1); diagnosis used stage-removal ablation.
- The per-arm clock/watt lines are averaged across both arms, not separated. 3090 ran power capped at 1.0-1.3 GHz.
- FP32 mode (EXACT_SUM off) uses order-dependent atomicAdd in v1 too: judge live output by closeness, or run EXACT_SUM=1 for identity.
- Real expert popularity and hot/cold mix not sampled.

## Pre-registered engine window (write UTC amendment before running)
Same build, same boot flags, only K31_STRATA_PREFILL_WIDE 0/1, ABBA, >=128K context, all services stopped by the owner.
1. Identity: EXACT_SUM=1, fixed prompts, token-for-token. 2. Cold and cached 4,096-token chunk tok/s. 3. Decode unchanged.
Adopt only if gain > max(1.8%, A/A spread). ESTIMATE: expert arithmetic is ~2-3 s of ~19 s per 4K chunk if perfectly
balanced and partly hidden behind DMA, so expect at most ~8% cold prefill, possibly inside noise.

## Next hypotheses
- GU still 457 us vs 344 us weight-free floor. - 8-token tail items waste the last wave. - Table decode ~20% of GU.

## Overnight log 2026-12-26
Amendment 3 PASS: clean build + CPU prefill cost 1e9 vs untouched served library: 4,096 +32.9%, 16,384 +27.5%, first turn
+24.9%, cached follow-up +11.9%, decode 19.8 vs 19.3 tok/s (6 prompts x 320, no real change).
Stage timeline (4,096 tokens, ms): dense 7,100 on ONE card, expert waves 3,750, reduction 1,750, routing 400, other 700.
Decode: dense_shared_io 52 of 96 ms at 3 rows. The same Q6_K matmul is 2.2 ms on SM120 and 8-10 ms on the 3090s, and
-ts 12,12,13,63 puts 35 layers there. -ub 8192 alone: no gain (dense scales with tokens).
A 4,096-token pass touches ~605 of 616 experts in every layer, so cold uploads can start before routing.
S1 (all dense on SM120, -ts 0,0,0,1) KEEP: same prompts, 4,096 tokens 411-416 vs 294-297 tok/s; 2,400 tokens 350 vs 269; decode
mean of 4 prompts 20.45 vs 18.16 tok/s (separate boots, one run each: screening only). Hot slots 12,523 vs 10,339 because the 3090s
no longer hold dense weights. Stage ms: dense 4,215, routing 410, waves 3,350, reduce 1,745.
S2 (S1 + next-layer prefetch, 128 slots) KEEP: 4,096 tokens 484 / 525 vs 411 / 416 tok/s (first pass after boot has no history: 392);
2,400 tokens 445 vs 350. Prefill text identical on all prompts; 2 of 4 decode texts differ (exact-sum check still required). Decode unchanged.
Stage ms at 525 tok/s: dense 4,250, routing 390, waves 1,150, reduce 1,900 (includes waiting for expert compute).
S3 (S2 + widest-seen widths + island reduce + weighted split) KEEP: 4,096 tokens 591 / 639 / 648 / 660 (prompts 1,2,5,6); 2,400 tokens
463-468 (SM120 upload is the limit there: too many slots for a 25 ms dense stage); 16,384 tokens 487. Reduce 1,900 -> 585 ms.
Island reduce micro-bench: 15.4 -> 4.15 ms at 4,096 rows, bit-identical at 4096/2400/1025/37/2/1 rows.
H14 residual-mix split (micro-lab, sm_120a + sm_86): bit-identical in 46 cases per arch (norm/raw, K 1-16, W 1-8, NaN, Inf, overflow);
5/5 broken variants rejected after adding the finite-overflow case (variant 3 first survived). SM120 W=3: K=7 19.0 -> 8.7 us, K=16 32.4 -> 8.8 us.
SM86 W=3: K=7 26.8 -> 9.2 us. Engine effect not measured yet.
S4 "ovl" (S3 + shared-expert overlap, SM120 share 1.4, slots 120/150) KEEP by its rule: 3-row pass 78.1 ms vs 84.9 (pipe) and 87.4 (solo);
5-row 98.2 vs 109.1 / 102.9. Prefill 4,096: 385 (first after boot) / 651 / 709 / 711 (isl: 344 / 591 / 639 / 648); 2,400: 499 (isl 468).
Share and slot counts changed together with the overlap, so the prefill gain is not attributed to the overlap alone. Single boot, rc=0.
S5 "par" (S4 + parallel card launch + residual-mix split), single boot, rc=0. Stage rules met: enqueue 13.2 -> 6.2 ms, dense wait 31.6 -> 29.0 ms
(3 rows). But the 3-row pass only fell 78.1 -> 76.5 ms: the card wait rose 23.8 -> 30.4, so most launch time was already hidden behind card work.
The stage rule for the launch was a poor proxy; its end-to-end effect is at most about 1 ms and unproven. Decode mean 21.68 -> 22.64, but most of that
is one prompt (21.72 -> 24.89), which acceptance differences can explain. Prefill unchanged (657/708/709; 2,400: 499).
Limit now: in the sampled 3-row pass the last card was finishing cold experts in 83 of 92 layers. Next lever = fewer or earlier cold uploads.
X1 exact identity vs served engine: FAIL (rule: every token and logprob). Detail: the first token's logprobs are bit-equal on all 12 prompts
(37 to 8,192 tokens), so the prefill stack shows no difference in what was recorded. Every decode differs from the second record on (0.1 to 1+ in
logprob; text forks after 2-40 tokens). Not known yet: whether the served engine reproduces its own decode across boots or repeats. Earlier
identity runs recorded only the first token, so they never tested decode. No decode change may be called correct until this is resolved.
Cause found for X1's reference problem: in served decode, routing adds 0.07 to experts already on a card, and hot experts run at 12 stripes while cold ones run
at the scheduled width. Decode output therefore depends on cache contents by design, and two boots cannot be expected to match. X1's decode
result says nothing for or against the lab switches.
X2 VOID (counts as INCONCLUSIVE): the test-only per-stripe patch ignored tok_map, which the original prefill path uses, so the reference boot xa
produced wrong output from the first token. xb's first-token logprobs equal those of the served engine in X1. Also neither boot repeats
its own decodes; draft length changes between repeats are suspected, not shown.
S6 "slice": FAILS its rule (needed >= 4 ms). 3-row pass 76.5 -> 73.5 ms, 5-row 97.7 -> 93.9, 7-row 125.0 -> 119.2; prefill unchanged (655/713/710).
Decode mean 22.64 -> 23.33 (single boot). Not adopted alone. Experts admitted to the cache were still copied whole over one link.
X3 INCONCLUSIVE: the test build changes rounding in the original prefill kernel but not in the wide one, so the two boots differed before decode.
S7 first try VOID for the fill (deferred_fills=0: the served settings turn on the mixed arena, which my condition excluded). It is a second "slice"
boot: 3-row 74.2 (first 73.5), 5-row 93.9 (93.9), 7-row 118.4 (119.2); decode mean 22.43 (23.33). So the per-boot decode mean moves about 1 tok/s with no code difference.
X4 FAIL by its rule (bit equality): all tokens equal in 8 decodes x 128 and all prompts, but 48-66% of decode records differ slightly in logprob
(first ones about 1e-5). Cause not known yet.
S7 "fill2" (deferred fills ran: 30,967): FAILS. 3-row 74.4 ms (needed <= 72.5), 5-row 92.3, 7-row 124.7; decode mean 21.86. Idle card time fell to 25.8 ms
but the dense wait rose 1.3-1.8 ms. Slicing (H15) and deferred fill (H16) are both dropped, as registered.
X5 FAIL (bit equality): za vs zc 583 of 1,056 records differ, max |dlogprob| 8.5e-4, no token differs. zb vs zc: 0 of 1,056 differ, so slicing and
deferred fill are bit-exact in this mode. The difference comes from overlap, parallel launch or residual split. Bisecting: zd = overlap + parallel launch only.
Bisect: zc vs zd PASS (1,056 records bit-equal), so the residual split is bit-exact in the engine. za vs zd differ, so the difference comes from overlap or
parallel launch. Fused-kernel hit counts are the same in zc and zd and differ from za, as the X6 hypothesis predicts.
X6 PASS: e0 vs e1 bit-equal with both fused kernels off. Overlap and parallel launch are bit-exact in that mode. This supports the explanation that the
small za/zc differences come from which layers use a fused kernel or its generic fallback.
W1 final comparison (A1 B1 B2 A2, served / new / new / served; means, all four boots rc=0, swap 0, min free 964 MiB, no error match):
  4,096 prefill 221.5 -> 687.6 tok/s (+210.5%, spread 0.1%); first pass after boot 206.4 -> 445.0 (+115.6%); 16,384 191.7 -> 535.4 (+179.2%, spread 4.6%)
  turn1 +138.5%; turn2 +107.1% (spread 14.7%); decode 18.88 -> 24.20 tok/s (+28.2%, spread 0.8%); passes/s +21.1%; accepted drafts per pass +11.3%
  All metrics GAIN by the W1 rule. The +50% decode target is NOT met. No served-mode quality evaluation was run.

## Q1 quality check of build B
- Kept in the local lab folder only. No task fell; one task could not run, so the check is formally incomplete.

## H18 dense multiply, Q4_K result: NOT KEPT as built
- 12,288 x 7,168 x 4,096 on sm_120, cold: ggml 2.950 ms (122 TMAC/s). Six variants 4.297 to 16.258 ms, x0.69 at best. All bit-equal (0 of 50,331,648 differ).
- Ceilings on the same card: INT8 tensor-core loop 436 TMAC/s, cuBLAS FP16 180 TMAC/s at 303 to 326 W. So the headroom is real but this tile layout does not reach it.
- Q6_K: no result, the first variant stopped with a misaligned address.
## T1 routing trace and H19 replay (8 prompts, 2,180 passes, report on held-out half)
- Engine actually streamed 2,483 stripes per pass. The simulator's like-for-like 11,429-slot policies give 2,670 (half-life 8) and 2,700 (32), so it reads 7 to 9% high.
- Mixed half-width layouts are no better than full width at 11,429 slots at the same half-life 32 (2,556 vs 2,700, 5% less) and worse at 13,000 (2,177 vs 2,144). Below the 15% rule: REJECTED.
- 13,000 full-width slots: 2,144 vs 2,700 (half-life 32, 21% less), 2,223 vs 2,670 (half-life 8, 17% less). PASSES the replay rule. Not yet proven in the engine.
## H17 graph slots: NOT KEPT (speed rule missed)
- Paired run off, on, on, off: 90.26, 89.10, 87.85, 89.40 ms per pass; mean 89.83 to 88.47, 1.35 ms less. The rule asked for at least 2 ms.
- decode tok/s rose 3.7%, but most of it is 4.2% more accepted drafts per pass, which graph reuse should not change. Do not credit it to this switch.
- Exactness by the written rule: INCONCLUSIVE, the switch-off run does not repeat itself when the same prompts are sent twice in one boot.
- Free memory fell to 752 to 818 MiB on the tightest card, from 964. No errors, no swap. Patch stays in the lab, default off.
- H17 cross-check: in exact mode, switch off and on give the same tokens, text, draft and accept counts in all 8 generations. The repeat inside one boot differs at the same token in both. The written verdict stays INCONCLUSIVE; the direct match is supporting evidence.
## H18 dense multiply, Q6_K result: REJECTED
- Three shapes, six variants each, all bit-equal, cold x0.58 to x0.83 of ggml. Slower on Q4_K and Q6_K, so the kernel is dropped.
## Compute buffer use in decode (graph slots on)
- Target decode graphs of 1 to 7 tokens touch 10 to 23 MiB of the 12,260 MiB buffer on the Blackwell card; draft graphs up to 13 MiB of their own 328 MiB.
- Prompt graphs touch 10.1 to 10.9 GiB, also a 101-token prompt, because they reuse the worst-case layout. So any batch above 8 tokens must first drop borrowed slots.
- Room for about 1,430 full-width slots above a 64 MiB floor. Borrowing depends on K31_GRAPH_SLOTS=1. Gate is H20.
## H20 extra slots: FAIL, dropped
- 1,281 more slots on the Blackwell card: 90.19 to 89.66 ms per pass (0.6%, spread 1.8%). The rule asked for 4%. No borrowing code will be built.
- Trace of 2,180 decode passes: slowest card 40.5 ms per pass, average card 30.2. 27% of layer calls stream nothing on any card and take 0.225 ms;
  46% stream 12 to 17 stripes on the busiest card and take 0.464 ms. Next target is balance between cards, not cache size.
- Correction, same day: K31_STRATA_COLD_BALANCE=1 is already on in the served setup, and in nearly all calls the busiest card has no more misses than an even
  split. Better balancing of misses is not a lever.
## H21 two-chunk prefill pipeline: exactness X7 PASS
- Overlapped (p1) and same cut run serially (p2): all records bit-equal. 5 pairs overlapped, 0 serial, order check passed (92 expert calls, 394 shared state tensors).
- Exact mode, 4,096 tokens: 7,067 and 6,965 ms overlapped, 9,600 and 9,705 serial. 8,192 tokens: 16,088 against 22,717 ms. Not a speed claim against build B.
- Found: 2,400 tokens cut to 2,048 + 352 and did not overlap (7,530 ms, build B exact mode earlier 4,916). Now cut into even halves from 2,048 tokens up. Needs a new exactness run.
## H21 share screen (one boot, 4,096 tokens, 8 runs per arm)
- Blackwell expert share 1.4: 675.4 tok/s; 0.7: 702.6; 0.35: 689.4; 0.15: 697.2; 0.05: 697.3; 0.01: 697.7. Best is 0.7.
- That is about 2% above build B in recent boots (684 to 688), not the predicted 800 to 850. Blackwell expert share is not the main limit. W2 is on hold until a profile explains it.
## H21 profile (one 4,096-token prompt each, nsys, overlap at share 0.7 against build B)
- Time with no Blackwell dense kernel running: overlap 2,911 of 6,868 ms, build B 1,930 of 6,057 ms. Of it, loading with no kernel at all: 1,713 and 991 ms.
- Expert loads 435 and 411 GB. If all loads and all Blackwell dense work overlapped fully: 4,263 ms (961 tok/s) and 4,127 ms (992 tok/s). These are ceilings, not predictions.
- Overlap build is slower under the profiler (589 against 664 tok/s); the profiler costs it more kernels and events, so only the shares are used.
## H22 decode bundle (slicing + graph slots): exactness X8 PASS, speed FAIL, not kept
- ms per pass, off on on off: 91.08, 87.01, 91.68, 92.58. Fall 2.7%, spread 5.2% (rule: 3% and more than spread). Decode tok/s +5.5% came mostly from more accepted drafts
  (1.10 to 1.16 per pass), so it is not evidence. Prompt speed moved the wrong way in the same runs (16,384 tokens -10.4%, short warm prompt -7.1%).
## H23 two-layer preloading screen: FAIL, not kept. H21 overlap: dropped before W2
- Overlap boot: depth 1 best 694.9, depth 2 best 697.8 tok/s (+0.4%). Boot without overlap: 708.9 and 709.2 (0.0%). Rule was 5%. Prediction of 750 to 850 was wrong.
- The overlap boot was slower than the boot without it (695 against 709), so H21 cannot meet its 10% rule; no W2 run. Exactness X7 passed, the code works but does not pay.
- Open question: why loading alone (991 ms in the build B profile) did not shrink. Next: count preload misses by cause and profile depth 1 and 2 in one boot (diagnosis, no adoption).
## H24 next-layer router prediction, offline screen: GO
- 480 decode passes, layers 8-11, 44-47, 80-83. Own-router check 0.9987. Chosen on prompts 1-3 (top 24 per token), judged on prompts 4-6: 81.1% of missed experts named one layer
  early, 0.84 useless loads per useful one, 5.0 misses per layer. Top 16 on the training prompts: 74% and 0.47. Works in early, middle and late layers. Ceiling for speed stays 14% of a pass.
## Preload misses and depth, one boot, profiler on (diagnosis)
- Late loads by prompt after boot: 333.8 GB (nothing learned yet), 57.8, 25.5, 24.1, 13.7, 9.4, 5.0 GB. Prompt speed over the same prompts: 369, 599, 682, 680, 702, 705, 704 tok/s.
  Once the widths are learned late loads are about 1% of 410 GB, so topping up narrow experts is not worth building. Losing the learned table at every restart is the real cost.
- Depth 1 against 2: loading alone 762 to 609 ms, total 5,848 to 5,769 ms. The rest is one chain: 4,130 ms Blackwell dense, then about 1,000 ms expert kernels. Without overlap the floor is near 4.9 s.
- The earlier overlap profile (prof3) was taken after two prompts, still learning, so its loading numbers are too high. Repeat it on a warmed-up server.
## H25 predictive loading in the engine: exactness X9 PASS, speed screen FAIL, not kept
- ms per pass in one boot (10 runs of 240 tokens per arm): off 87.51, top 8 cap 3 84.93 (-3.0%), top 12 cap 3 85.60, top 16 cap 3 86.68, top 16 cap 6 88.80. Rule was 5%.
- About 60% of misses used a guess, 46% of guessed loads were used. More guesses made it worse, so wasted loads and copies eat the gain. The graph part was on in the off arm too.
## H26 saved preload table: KEEP (switch K31_STRATA_PREFILL_SEEN_FILE=path, default off)
- 4,096-token prompts in order after boot. Empty file: 396, 644, 703, 698, 711, 719 tok/s. File from that boot, other prompts: 635, 704, 725, 714, 721, 720. First prompt +60%
  (rule 25%), later ones not slower. One boot each and different prompts per boot, so the first-prompt gain is approximate. No swap, 1,054 MiB free. Output is not touched by design;
  the preload path itself passed exactness earlier, the file path has no exactness run of its own.
- Patch: kimi-prefill-seen-table.patch, goes on top of the engine with the wide, dense-on-Blackwell and overlap patches. Round trip checked.
## H21 overlap, profile after warm-up (share 0.7): stays dropped
- 5,937 ms at depth 1 and 5,895 ms at depth 2. Blackwell dense 3,962 ms, its expert kernels about 690 ms, so about 4.65 s (880 tok/s) is the best this layout could do and it reaches 700.
  Blackwell dense and any expert kernel overlap for only about 0.5 s.
- H26 loader checked alone (address and undefined sanitizers): round trip equal; missing, empty, short, long, wrong-magic, wrong-shape and out-of-range files are refused and leave the table empty.
## Dense decode work on Blackwell: about 3.5 ms per pass of room (replaces two earlier, wrong versions of this note)
- Checked per shape: calls match the tensor counts at exactly 42.0 multi-row passes in the build B node-level profile (single-row passes use another kernel).
- 36.0 GB in 29.7 ms per pass, 1.21 TB/s. By shape in TB/s: attention q,k,v,g 1.40; attention output 1.23; attention gate 1.34; routed up and down 1.1; shared experts 0.9 to 1.1.
  Shared experts do run in these kernels, but they already overlap the routed experts, so speeding them up may not shorten a pass.
- The output matrix reaches 1.57 TB/s with the same kernel. If every non-shared shape did, a pass would drop 3.5 ms, about 4% of 87 to 91 ms. That is an upper estimate for this path.
## H27 armed dense launch: NOT BUILT
- Light profile: idle between experts and dense work is 736 of 8,809 ms (8.4%), but 306 ms of it is gaps of 1 ms or more where one ordinary CUDA call hangs. A trace of 200,560 expert calls without
  the profiler has 0.01 ms per pass in calls of 5 ms or more, so those hangs are taken as profiler effects. Without them 4.9%, under the 5% rule (that exclusion was decided after seeing the data),
  and graph launch time, the part this idea hides, is 167 ms (1.9%).
## H28 drafting sweep, first try: INCONCLUSIVE
- Stopped by the memory guard on the second prompt (510 MiB free, limit 512; earlier build B boots kept 1,054). Graph slots with odd lengths are the likely user of that memory, not measured apart.
  The n-gram arm was also unfair: its memory carries over between requests, so repeats of one prompt helped it.
## H28 redo: FAIL, settings unchanged
- Eight prompts, equal weight: today 26.42 tok/s, cost 0.10 26.32 (-0.4%), n-gram while thinking 26.24 (-0.7%, won 3 of 8).
- Card 3 of 4 in this boot fell from 1,098 to 814 MiB free without graph slots, so memory drift there is not caused by graph slots alone.
## Final acceptance: v0.16 PASSES every registered rule
- 4,096 prompts 628 to 727 tok/s against 202 to 219. Writing 24.5 against 20.1 tok/s (12 prompts) and 22.9 against 19.3 (4 prompts, server sampling); faster on 16 of 16.
- At 163,840: image right, 155,000 tokens read at 441 tok/s, 856 MiB free. No swap anywhere. Not met: a consistent 30 tok/s (0 of 16 prompts).
