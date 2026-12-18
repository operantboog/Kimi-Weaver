# Where the Kimi embedding table and output head live

**Finding.** `token_embd.weight` is already in system RAM. Moving it frees no VRAM and no hot expert slots. The output head, `output.weight`, is on the last card (CUDA3 with `-ts 12,12,13,63`). Keep it there.

## What was checked

The check used a stage boot log from the 4-card layout with the 616-expert Kimi K3.1 Pro GGUF, and the GGUF tensor headers of the first shard, the last shard, the draft and the projector. It read headers only, on the CPU.

| Tensor | Shard | Shape | Type | Size | Placement |
| --- | --- | --- | --- | --- | --- |
| `token_embd.weight` | 1 of 47 | 7168 x 163840 | Q6_K | 963,379,200 B (918.75 MiB) | CPU (`CPU_Mapped`) |
| `output.weight` | 1 of 47 | 7168 x 163840 | Q6_K | 963,379,200 B (918.75 MiB) | CUDA3 |
| `output_norm.weight` | 1 of 47 | 7168 | F32 | 28 KiB | CUDA3 |

The last shard holds no embedding or head tensors. The DSpark draft GGUF has no `token_embd.weight` and no `output.weight`. It shares the target's tensors through the target context. Its own vocabulary-sized tensors are the two Markov-head matrices, 85 MiB each at Q8_0, inside its 2,513.15 MiB CUDA3 buffer. The vision projector has no vocabulary-sized tensors.

## Why the log proves it

1. The log has 277 `CPU_Mapped` buffers. 276 of them are 1,667.53 MiB. Those are the routed-expert tensors (92 layers x gate, up, down) that `-ot ".ffn_.*_exps.=CPU"` keeps in RAM. One buffer is 918.75 MiB. That equals 163840 x 7168 elements at Q6_K, 210 B per 256 elements.
2. Both the table and the head have that size, so the size alone cannot say which one it is. The loader decides. In `llama_model::load_tensors` the input layer is always assigned to the CPU device, with the comment that offloading it brings little benefit. `token_embd` belongs to the input layer, so it is the CPU buffer.
3. The log says `offloading output layer to GPU` and `offloaded 94/94 layers`. Under `-sm layer` the output layer is layer index 93 of 94. 93/94 = 0.989 lies past the third split point (0.37) of `12,12,13,63`, so the head is on CUDA3. Its 918.75 MiB is part of the 24,330.15 MiB CUDA3 model buffer.

The input layer stays cheap on the CPU. The model reads one row per token (`GET_ROWS`), 7,168 x 210/256 B = 5.9 KB, and copies the row to the first card.

## Slot arithmetic

One hot expert slot holds gate, up and down of one expert: 3 x 3584 x 3072 elements at IQ2_XXS = 8,515,584 B (8.1211 MiB). A 918.75 MiB tensor equals 113 slots.

- **token_embd.weight.** 0 slots, because it is not on a GPU.
- **output.weight.** Moving it to the CPU would free 113 slots on CUDA3. The cost is a full 7168 x 163840 matmul on the CPU for every target call, and the draft uses the same head. That reads 963 MB of weights a call. At tens of GB/s of CPU read bandwidth that is roughly 10 to 30 ms a call. This is an estimate and was not measured. It is far more than 113 extra slots can return. Do not move the head.

## Checking a log

```bash
python3 kimi-strata-direct/scripts/check_embd_placement.py server.log --tensor-split 12,12,13,63
```

The script reads the boot log only. It reports the `token_embd.weight` placement, its type and size, and the slots that moving it would free. It also reports the output layer's card. Use `--json` for machine output and `--slot-bytes` for a different expert layout. Exit status 0 means the placement was found. Exit status 2 means unknown.

## If a future build offloads the table

A fork that offloads the input layer, or a layout where the table shares a mapped buffer with experts, will not show a clean 918.75 MiB host buffer. Add this override to pin the table in RAM:

```bash
-ot "token_embd\.weight=CPU"
```

On the current build it changes nothing. At debug verbosity it makes the loader print `tensor token_embd.weight (918 MiB q6_K) buffer type overridden to CPU`. The script reads that line before it uses buffer sizes. Put the pattern next to the existing expert override, `-ot "token_embd\.weight=CPU,.ffn_.*_exps.=CPU"`. The first matching pattern wins. Neither pattern matches the other's tensors.
