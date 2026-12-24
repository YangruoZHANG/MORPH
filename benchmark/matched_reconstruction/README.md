# Matched reconstruction benchmark

The manuscript compares MORPH and Root-MSF on 240 simulated datasets using identical supplied roots and common inputs. The deposited tables include all cases, the two methods' per-case and per-root results, and the overall and regime summaries. Pseudotime is estimable for 239 paired cases. Run `python docs/verify_manuscript_results.py` from the repository root to replay the headline contrasts from the saved case tables.

The saved generator and protocol document the origin of the cases. Full method reruns also require the archived native-method runtime and are outside the deposited numerical replay. The 630-cell fixed example and shared-state sensitivity study are separate from this 240-case cohort.

To reproduce a deposited simulation input, install `requirements.txt` and run:

```sh
python benchmark/matched_reconstruction/generate_input.py A_sep_K2_00 --output outputs/A_sep_K2_00
```

The command checks the frozen generator, verifies the entire roster and compares the generated observations with the archived input digest. The seed roster also includes the 80 distinct shared-state stress cases.
