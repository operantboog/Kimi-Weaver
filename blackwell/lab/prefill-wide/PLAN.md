# Engine window plan, written before any engine data (2026-12-26T06:56:57Z)

Amends the window in BUILD-STATE.md. Owner freed the GPUs on 2026-12-25.
Baseline = the served v0.15 engine: its source is byte-identical to the base of patches/kimi-prefill-wide.patch.
Settings: the served v0.15 profile, context 139,264, -ub 4096, prefill overlap and chunked AR on, zero swap.

Change from the earlier plan: a boot is slow, so both arms run in ONE process. A lab-only build reads the arm once per
pass; buffers exist in both arms, so slots and placement are the same. The shipped patch has no such toggle.

1. Timing (float sums, as served): fresh prompts, cache_prompt off. 6 prompts x 8,192 tokens and 4 x 2,400, each run
   ABBA or BAAB. Per prompt gain = mean(A ms) / mean(B ms) - 1. Report median and range. A/A spread = median |A1-A2|/mean.
   ADOPT if the 8,192 median gain > max(1.8%, A/A spread) and the 2,400 median is not below -1.8%.
2. Identity (separate boot: EXACT_SUM=1, GPU_EXPERTS_ONLY=1, output digests): every layer digest and routing hash of
   off and on must match for 4 prompts of 37 to 4,096 tokens. The off/off repeat is the control; if it differs, INCONCLUSIVE.
3. Decode rate is recorded only; the patch does not touch decode passes of up to 8 rows.
4. Stop on: any swap, host available < 19 GiB, any card < 512 MiB free, Xid, or engine FATAL.
Prediction: +2% to +8% on 8,192-token prompts; nearest single guess +4%.

# Amendment 2: CPU expert lane x wide kernel, before any data (2026-12-26T07:50:43Z)

One boot, served v0.15 profile, float sums. Arm chosen per pass: 0 served, 1 wide, 2 no CPU experts in prefill, 3 both.
Only the prefill CPU branch is switched; the decode CPU share stays as served. 8 prompts x 4,096 and 4 x 2,400 tokens, each
run as a palindrome of the four arms with Latin-square order, cache_prompt off. Gain = mean(arm 0 ms)/mean(arm X ms)-1 per prompt.
PRIMARY: arm 3 vs 0. Pass if the 4,096 median > max(1.8%, arm-0 A/A median) and the 2,400 median >= -1.8%.
SECONDARY: 2 vs 0 (setting alone), 3 vs 2 (kernel once the lane is off), 1 vs 0 (expected null).
MECHANISM: lab counters of CPU experts, join wait, and layers where every card had finished before the CPU did. The
"CPU sets the pace" hypothesis needs that in most joined layers of arm 1. Same stop rules as above.
Prediction: arm 3 +5%; arm 2 about 0% to -3%; arm 1 about 0%.

# Amendment 3: shipping-candidate check, before any data (2026-12-26T08:28:45Z)

Two boots, same prompts: clean patched build (no lab toggle) with wide kernel and CPU prefill cost 1e9, then the untouched
served library. Pass: 4,096 and 16,384-token prefill and the cached follow-up turn each gain > 10%; mean decode over 6
prompts x 320 tokens not more than 5% slower (boot-to-boot decode noise is unmeasured, so this is a coarse guard).
Then autonomous work toward the owner's targets: +50% decode, +200% prefill against the served profile.

## Amendment 4 (2026-12-26, before any data)
Screening boots only; nothing here is an adoption claim. Each boot: wide kernel on, no CPU prefill experts, 139,264 context.
- S1 "solo": all dense layers on the SM120 card (-ts 0,0,0,1). Continue with it if 4,096-token prefill beats 294 tok/s and decode
  is not below 19.3 tok/s.
- S2 "pipe": S1 (if kept) plus next-layer prefetch, 128 extra slots per card. Continue if prefill gains at least 10% over S1.
Before any claim: exact-sum identity check (prefetch must not change one bit of layer output), then a same-prompt comparison against
the untouched served profile. Both must also hold zero swap and at least 512 MiB free on every card.
- S3 "isl" (before data): S2 + widest-seen width guess + island reduce + SM120 takes experts at 1.85x a 3090's rate (112 / 160 slots).
  Continue if at least 10% over S2 on the same prompts (S2: 484 / 525 tok/s for prompts 1 / 2).
- S4 "ovl" (before data): S3 + K31_STRATA_SHEXP_OVERLAP=1 (private libllama), SM120 share 1.4x because it now also runs the shared
  experts during the expert stage. Compare decode with "solo"/"pipe" (4 prompts x 256) and prefill with "isl". Keep if decode gains
  at least 5% on the mean pass time at 3 rows and prefill does not lose more than 2%.
- S5 "par" (before data): S4 settings (S3 settings if S4 fails its rule) + K31_STRATA_PARALLEL_LAUNCH=1 + K31_RES_MIX_SPLIT=1 (private
  libggml-cuda). Both change scheduling or block layout only, so results should be bit-identical. Two switches share one boot; attribute by trace: launch by
  enqueue time per layer (was ~128 us), split by the dense wait. Keep each only if its own stage falls by at least 2 ms per 3-row pass,
  and only if mean decode does not fall. Predicted together: 5-8 ms of ~83 ms. This screen cannot support an adoption claim.
- X1 exact identity (before data): two boots with EXACT_SUM=1, GPU_EXPERTS_ONLY=1, TENSOR_SPLIT=0,0,0,1, same prompts and order. Reference =
  the served plugin and served llama.cpp, no lab switch. Candidate = every switch kept so far. PASS only if generated tokens and all
  reported logprobs are equal bit for bit on all prompts (4,096 x2, 2,400, 300, 37, 8,192, 64 tokens; four 192-token decodes) and no sum
  was clamped. Any difference is a FAIL to be explained; a missing record is INCONCLUSIVE.
- S6 "slice" (before data): S5 settings + K31_STRATA_COLD_SLICE=1. Keep if the mean 3-row pass falls by at least 4 ms against "par" and
  prefill does not lose more than 2%. Slicing changes float summation order inside one expert, so ordinary runs may round differently.
  Correctness (X2): a test-only build (per-stripe fixed-point sum in the final kernel, hot experts through the same kernel) run twice in
  exact mode, slicing off and on; PASS only if judge_exact.py reports bit equality.
- X2 revised after X1 failed (before data). Test-only build pipe5x in both boots, so hot and cold experts use one kernel and every stripe is
  summed in fixed point. Boot xa: served llama.cpp, no lab switch. Boot xb: every switch on, including slicing. Each boot runs the four decodes twice.
  1) If xa's repeats differ from each other, the reference is not reproducible and the comparison is INCONCLUSIVE. 2) If xa repeats itself
  and xa = xb: PASS. 3) If xa repeats itself and xa != xb: a lab switch changes decode; bisect and drop the culprit.
- X2 final form (before data): both boots also use routing bonus 0 and MATCH_REQUEST_WIDTH=1, so routes and widths do not depend on the cache.
  PASS = every token and logprob equal between xa and xb. If they differ, boot the reference again (xa2) before blaming a switch: xa != xa2 means
  INCONCLUSIVE, xa = xa2 means a switch changes decode. This proves arithmetic equality in that mode only, not equal text in the served mode.
- S7 "fill" (before data): S6 + K31_STRATA_COLD_FILL=1. Keep slicing and fill together only if the 3-row pass is at least 4 ms below "par" (76.5) and
  at least 2 ms below "slice" (73.5), with prefill within 2%. Otherwise drop both.
- X3 replaces X2 (before data): fixed test-only build. Each boot runs four decodes without drafting twice, then four with drafting. PASS = all equal between
  the reference and the full stack. A mismatch needs a second reference boot before any verdict.
- X3 correction (before data): the server ignores per-request drafting settings, so both boots keep drafting on and send the same request sequence
  (mode exact2). PASS = every record equal across boots; repeats inside one boot are reported but not required to match.
- X4 (before data): test-only build in both boots, with the same prefill switches in both (X1 already matched their first-token output to the served engine).
  za = decode switches off; zb = shared-expert overlap, parallel launch, residual split, slicing and deferred fill on. PASS = every record
  equal and deferred_fills > 0 in zb. A mismatch needs a second za before any verdict. S7 speed rule unchanged; it also needs deferred_fills > 0.
- X5 (before data): boot zc = za's settings plus only the decode switches still kept (overlap, parallel launch, residual split). PASS = bit-equal to za.
  If it differs, bisect overlap against residual split.
- W1 final comparison (before data): boots in the order A B B A. A = served plugin, served llama.cpp, served split, no new switch. B = clean build
  (no lab code) with the kept switches. Drive mode "final": 4,096 x3 after one warm-up, 16,384, two-turn chat, six 320-token decodes. All tracing off.
  Report each boot. Prefill gain: paired per prompt, mean over boots. Decode gain: total tokens / total time over the six prompts, and
  ms per target pass (generated minus accepted drafts), which is less sensitive to draft luck. A gain counts only if it exceeds max(1.8%, the larger A/A or
  B/B spread). Fail if swap > 0, any card has < 512 MiB free, an error or Xid appears, or any metric falls by more than 1.8%.
  Four boots on one night are a recommendation for the owner, not an adoption.
- X6 (before data): hypothesis = overlap changes tensor memory reuse, so a few layers switch between the served fused kernels and their generic
  fallback, which round differently (za/zc: residual mix 9,812/9,858 hits, replay conv 8,934/8,478). Test: overlap+parallel off (e0) vs on (e1) with
  K31_RES_MIX_FUSED=0 and K31_KDA_REPLAY_CONV_FUSED=0 in both. Bit-equal supports it and clears overlap and parallel launch. Any
  difference refutes it. The residual split is cleared separately only if zd = zc.
- Q1 quality check: rule and records kept in the local lab folder only.
- Workload note: W1's six prompts accept about 1.1 drafts per pass; recorded real sessions on v0.15 average about 21-23 tok/s and the release canary 25-32.
  Use Q1's committed decode speed as the realistic number.
- T1 routing trace: one boot of build B with K31_STRATA_DEMAND_TRACE on, prompts written for this lab. Used only to replay cache layouts offline.
  Any layout must beat the replayed current layout by at least 15% in streamed stripes per pass, on held-out prompts, before engine code is written.
- H17 graph slots (before data): K31_GRAPH_SLOTS=1 keeps one graph per small batch shape. Predicts 3 to 5 ms less per decode pass outside the expert layers.
  Keep if exact mode is bit-equal to the switch-off run and ms per pass falls by at least 2 ms in a paired run.
- H18 dense multiply for sm_120 (before data): half-superblock tiles, two blocks per SM, ggml's operation order. Keep if every output bit equals ggml's on
  Q4_K and Q6_K at the engine's shapes and the cold time is at least 1.3x better. Predicts about 0.8 s less per 4,096-token chunk at 1.6x.
- H19 cache layout (before data): as T1; also replay with 13,000 slots, the size reached if decode borrows the idle prefill compute buffer.
- H17 test detail (before data): the older exact mode asks for probabilities, which turns drafting off, so it cannot test graph slots. Use the new draft mode
  (greedy, drafting on, exact expert sum, both fused dense kernels off): tokens, text, draft and accept counts must match between switch off and on, and
  each run must repeat itself, otherwise INCONCLUSIVE. Greedy tokens can hide very small logit changes, so a pass is weaker than bit-equal logits.
- H20 value of extra slots (before data): boot build B with UBATCH_SIZE=512, so the engine fills the freed prefill buffer on the Blackwell card with full-width
  slots. This measures the decode value only; prefill will be slower and is not judged. Order 4096, 512, 512, 4096. Predicts 5 to 7% fewer ms per pass.
  Build the borrowing code only if ms per pass falls by at least 4% and by more than the spread between equal boots. Judge ms per pass, not tok/s, since
  draft acceptance moves by itself. Needs at least 1,000 extra slots at boot, otherwise INCONCLUSIVE.
- H21 two-chunk prefill pipeline (proposal, before data): run chunk B's experts for layer L while the Blackwell card runs chunk A's dense work for layer L+1.
  Per 4,096 tokens the budget is about 3.6 s dense, 0.4 s routing, 1.6 s expert waves and reduce, nearly serial today. Full overlap would be bounded by the
  Blackwell card: dense plus its own expert share, roughly 4.2 s, so about 970 tok/s at the very best and only for prompts of 8,192 tokens or more.
  First step is a cost model from the existing stage tables and the profile, plus activation memory for two chunks. No engine code before that shows at least 20% gain.
- H21 build and test rule (before data; the owner asked for the build, so it replaces the "cost model first" step): K31_PREFILL_PIPE=1 with UBATCH_SIZE=2048 and
  AMENDED before any overlap result: the server cuts prompts at n_ubatch for checkpoints, which split the pair. The server keeps 4096; the model code cuts to 2048.
  a 4096 batch. Two 2,048-token chunks, two threads, strictly alternating expert calls, second chunk reuses the experts loaded for the first.
  Exactness X7: exact mode, pipe off (p0) and on (p1), both at 2048, both fused dense kernels off: all logprobs must be bit-equal. The log must show the
  order check passed, overlapped pairs > 0 and 0 serial pairs, otherwise INCONCLUSIVE.
  Speed W2: order B, P, P, B with B = build B at 4096. Keep if 4,096-token prefill rises by at least 10% beyond the spread, decode does not fall by more than 1.8%,
  no swap, no errors, at least 512 MiB free. Prediction: 800 to 850 tok/s from about 688.
- H22 decode bundle (before data): K31_STRATA_COLD_SLICE=1 with K31_GRAPH_SLOTS=1. Each missed its own bar (about 3 ms and 1.35 ms per pass). Deferred fill (H16)
  stays out, it added nothing on top of slicing. Exactness X8: draft mode, exact sum, fused dense kernels off: tokens, text, draft and accept counts equal between
  bundle off (q0) and on (q1) for the same request order. Repeats inside one boot are not required to match, H17 showed the served path does not repeat itself;
  this replaces the H17 repeat rule from here on. Speed: order off, on, on, off; keep if ms per pass falls by at least 3% and by more than the spread.
  Prediction 4 to 5%. Free memory must stay at or above 512 MiB.
  The exactness reference is K31_PREFILL_PIPE=2 (same cut, run serially, p2) instead of pipe off (p0).
- H21 amendment (seen: first two overlapped prompts in exact mode, 580 tok/s; Blackwell expert time 4.8 s, 3090s 1.8 s). Before W2, screen the Blackwell expert share in
  one boot: 1.4, 0.7, 0.35, 0.15, 0.05, 0.01, four prompts, each arm twice per prompt in mirrored order. Take the fastest mean; if two arms are within 1.5%, take the larger share.
  W2 then uses that value for the overlap arms on fresh boots, with the same keep rule. The screen itself decides nothing else.
- H23 two-layer preloading (before data): K31_STRATA_PREFILL_PREFETCH_DEPTH=2 (default 1) gives each card two banks of prefetch slots; when layer L is finished its bank loads layer
  L+2 while L+1 is already queued, so the links do not sit idle. Costs 510 more slots of card memory (H20: 1,281 extra resident slots were worth 0.6% decode).
  Screen, one boot with the chunk overlap and one without: depth 1 and 2, Blackwell share 1.4 and 0.7, four prompts, each arm twice per prompt in mirrored order.
  Depth 2 goes on if its best share beats the best depth 1 arm of the same boot by at least 5% in mean and on at least 3 of 4 prompts. The faster of the two boots goes on to
  exactness (depth 2 against depth 1, all logprobs bit-equal) and then W2 against build B on fresh boots with the unchanged keep rule (10% and more than spread, decode not
  down more than 1.8%, 512 MiB free, no swap). If the overlap boot wins by less than 3%, take the build without it. Prediction: 780 to 850 tok/s with overlap, 750 to 800 without.
- H24 predictive loading for decode (before data): apply layer L+1's own router to layer L's router input and load the predicted experts that are not resident while Blackwell does
  dense work. Profile of build B decode: 14% of the span is loading alone and the links are almost idle during dense work (33%), so 14% fewer ms per pass is the ceiling here.
  Offline screen first, no engine change: the built-in route probe (layers 8-11, 44-47, 80-83), about 480 passes over six prompts. Validity: the same calculation with layer L's own
  router must reproduce layer L's logits (top 16 equal on at least 99% of tokens), else INCONCLUSIVE. Predictor parameters are chosen on prompts 1-3 and judged on prompts 4-6.
  Go on to build only if, on the judged prompts, at least 50% of the missed experts are predicted with at most 1.5 useless loads per useful one. Otherwise REJECT.
- H25 predictive loading, engine build (before data): K31_NEXT_LOGITS=1 (graph: layer L+1's router on layer L's input, decode only) and K31_STRATA_DECODE_GUESS=k (top k per token,
  0 = off). Guesses go to the prefill prefetch slots, never into the expert cache, behind the layer's own copies; a guessed expert is then used as an already loaded prefix.
  Wrong guesses can only cost time. Exactness X9: as X8, switch off against on, draft mode, exact sum: tokens, text, draft and accept counts equal.
  Tuning screen in one boot (guess setting switched per request, graph part on in every arm): off, 8, 12, 16 with at most 3 per card, and 16 with at most 6. Judge ms per pass.
  Go on to fresh boots if the best setting is at least 5% faster than off in the screen. Final: off, on, on, off on fresh boots against build B (graph part off too); keep if ms per
  pass falls by at least 3% and by more than the spread, prefill does not fall by more than its spread, at least 512 MiB free, no swap. Prediction 6 to 10%.
- H26 keep the learned preload table (before data): K31_STRATA_PREFILL_SEEN_FILE=path saves the widest width seen per expert after a prompt that changed it and loads it at start.
  It only chooses what to load early, never what is computed. Test: boot 1 with an empty file (off case for its first prompt), boot 2 with the file from boot 1. Prompts for boot 2 differ
  from those that filled the file. Keep if the first 4,096-token prompt after boot is at least 25% faster and the later ones are not more than 1.8% slower. Prediction: 370-450 to 600+.
- H21 second look (diagnosis only, no adoption): profile the overlap build at share 0.7, depth 1 and 2, after seven warm-up prompts.
- H27 armed dense launch for decode (idea, before data): queue the next dense step behind a memory flag while the experts still run; a helper thread sums the cards' results and sets
  the flag, so the launch cost is hidden. Node-level profile shows 843 of 7,246 ms idle between experts and dense work, but that profiler setting makes launches 2 to 4 times
  slower. Decide on a light profile: build only if that idle time is at least 5% of the span.
- H28 drafting settings for the faster engine (before data; the owner on 2026-12-26: focus on decode only). Fit over earlier runs: a draft token costs 0.13 (+-0.06) of a pass, setting is 0.15.
  Draft lengths are limited to 2, 4, 6 and n-gram drafting is off while thinking. One boot, live switch, graph slots on in every arm (odd lengths need more graph shapes):
  a0 even 0.15 (today), a1 odd allowed 0.13, a2 even 0.10, a3 odd 0.10, a4 even 0.15 with n-gram drafts while thinking, a5 odd 0.13 with n-gram while thinking.
  Eight prompts (two are code edits with the code in the prompt), 320 tokens, each arm twice per prompt in mirrored order. Judge total tokens per second. An arm goes on to fresh boots if
  it is at least 4% faster than a0 and faster on at least 6 of 8 prompts. Draft length is a scheduling choice: verification still decides every token. Prediction: 1 to 4%.
- Final acceptance for v0.16 (before data; the owner on 2026-12-26: settle for a consistent 30 tok/s, evaluate drafting, package, update the engine, stop). Real installed launchers: v0.16 then v0.15 at
  139,264 context (six 4,096-token prompts, 12 everyday prompts of up to 400 tokens, 4 with the server's own sampling), then v0.16 at 163,840 with an image and a 155,000-token prompt.
  v0.16 becomes the default only if it is faster than v0.15 in both prompt reading and writing, names both shapes, finishes the long prompt, uses no swap and keeps 512 MiB free on every card.
- H28 redo (before data): odd lengths dropped because of memory. In the v0.16 boot, no graph slots: n-gram drafts while thinking (run once, first on each prompt, so it cannot learn from repeats),
  then today, cost 0.10, cost 0.10, today. Eight prompts, 400 tokens. Pass: at least 4% faster (equal weight per prompt) and faster on at least 6 of 8.
