# HY4 Flash paged IndexPool validation

Tested with vLLM `65ada0c40e18d1100deee9c3deb351326a309e82` and vLLM-Ascend base `0ca0aed567bb229a0e01e9ce59359217457d3e5b`.

## Normal disaggregated performance

| Concurrency | Corrected baseline output token/s | Batched IndexPool output token/s | Change | Mean TPOT, baseline → batched |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 3114.25 | 3381.06 | +8.57% | 20.35 → 18.40 ms |
| 128 | 3045.86 | 3436.91 | +12.84% | 35.45 → 31.75 ms |

These are two-round arithmetic means of AISBench stable_stage measurements on eight Ascend950DT cards: four Prefill and four Decode instances, one card per instance, TP1/DP4/EP4 per side, LMHeadTP=4 and DFly-5. The draft follows the main LMHeadTP setting. Input/output lengths were 131072/1024 tokens, with 512 requests per C64 run and 1024 per C128 run. All four ranks were warmed before formal measurement. P prefix caching was enabled and D prefix caching disabled. Requests used live Mooncake transfer; no replay, profiling, or model observation hooks were active.

The comparison isolates batching: both arms include receive-side derived-page refresh and the same precise Decode router/mean fixes. P retains the original base source. Order was A1/B1/B2/A2, with a fresh D process for every arm; each arm ran C64 then C128. The claim is for this warmed-P online PD workload, not cold Prefill throughput or other hardware.

All 6144 formal requests succeeded and produced exactly 1024 output tokens each. The server recorded 805306368 external KV input tokens, 0 locally computed input tokens and 0 local-cache hits on D. C128 reached 108 actual running D requests and includes normal KV-capacity queuing. The shortest stable window was 134.96 seconds.

Individual stable windows:

| Arm | Round | C | Stable requests | Output token/s | TPOT ms | DFly acceptance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed-baseline | 1 | 64 | 448 | 3123.6275 | 20.3 | 67.518% |
| fixed-baseline | 1 | 128 | 896 | 3059.6555 | 35.3 | 68.914% |
| fixed-baseline | 2 | 64 | 448 | 3104.8821 | 20.4 | 68.129% |
| fixed-baseline | 2 | 128 | 896 | 3032.0576 | 35.6 | 68.681% |
| fixed-indexpool | 1 | 64 | 448 | 3399.2480 | 18.4 | 67.545% |
| fixed-indexpool | 1 | 128 | 896 | 3419.6406 | 31.9 | 67.953% |
| fixed-indexpool | 2 | 64 | 448 | 3362.8737 | 18.4 | 68.634% |
| fixed-indexpool | 2 | 128 | 896 | 3454.1792 | 31.6 | 68.587% |

## Accuracy and failure reproduction

- AIME2026: all 30 examples, native AISBench MATHEvaluator v2 prompt/grading, temperature 0.9, top_p=1, top_k=-1, seed=42+case index, output budget 131072 minus prompt length, C16, natural EOS. To isolate D, each arm prefills prompts serially before Decode submission, using real producer allocations and Mooncake transfer. All 1260 layer/request KV hashes matched. Corrected baseline and batching both scored 29/30; the same Q15 was wrong in both. There were no new wrong answers. Complete replies matched in 29/30 cases; Q29 diverged after 30067 common characters, with both final answers correct. This is a measured regression check, not a claim of universal bitwise generation invariance.
- Initial uncontrolled online C16 evaluation gave original baseline 29/30 versus batching 28/30, then corrected baseline 30/30 versus corrected batching 28/30. P co-batches and received KV differed across those runs. They are retained as failed/uncontrolled observations and are not treated as an isolated IndexPool accuracy delta. The matched real-KV experiment above is the accuracy comparison used here.
- Long retrieval: eight unique codes distributed through 131072-token prompts, greedy decoding. Original transferred packed KV had zero/uninitialized independent IndexPool pages and scored 0/8. Rebuilding the derived pages after successful native receives restored 8/8; both corrected arms passed 8/8. Final-answer extraction respects the HY4 end-of-thought delimiter.
- Controlled Decode prefix: fixed P/rank/prefix exposed shape-dependent FP32 router GEMM and iHC ReduceMean. Canonical router/mean shapes made all 2645 recorded activations and the tested next-token log probabilities identical across the compared batches.
- Component validation: 191 CPU contracts cover ordered shared-page writes, empty/incomplete histories, positions, transfer success/failure, buffer identity, router tiles and precise-mean tails. Sixty NPU cases using one real checkpoint Indexer weight set (layer 37) produced bitwise-equal packed caches and page tensors for scalar versus batched updates. Other Indexer weight sets and hardware were not individually qualified.
- Full `bash format.sh ci` passed using ShellCheck 0.11.0 and gitleaks 8.30.1 on ARM64. Initial tool download/architecture failures were resolved before this run.

## Source and workload boundaries

The batching fast path only applies when paged Decode IndexPool storage is present. It gathers rows in request-major order, invokes the existing encoder once, and writes requests back in their original order. The explicit-score fallback remains scalar, and the existing LightningIndexer request chunking is unchanged. Transfer completion refreshes derived pages in place before the scheduler can use received KV.

The base Prefill implementation also has batch-sensitive numerical paths: BF16 DP ReduceScatter changes rounding with message shape, and total batch size switches between absorbed and expanded SWA evaluation. Separate diagnostic runs reproduced both causes and eliminated one Q15 reproduction by FP32 reduction plus a consistent SWA path. Those temporary P changes are excluded from this PR and the performance measurements. The matched-KV accuracy comparison avoids confounding IndexPool batching with upstream P changes.

The earlier performance figures taken before derived-page restoration are superseded by the table above. Full-model qualification remains limited to the datasets, settings and hardware stated here.
