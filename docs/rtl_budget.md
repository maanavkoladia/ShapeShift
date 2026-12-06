# RTL timing break-even check

Use this check when fixed and adaptive implementation reports are available.
It re-optimizes the existing measured memory profiles with the supplied
control costs. The original simulation results and the chip agents' RTL
remain independent.

## What to bring back from RTL

| Measurement | What to enter |
|---|---|
| Fixed and adaptive timing-closed clocks | The highest tested routed MHz meeting setup and hold for each version. |
| Mode change | Extra cycles after the previous wave and its outputs have drained. The workload model already counts that drain. |
| Multicast | Extra cycles per split K step attributable to shared delivery. The calculator taxes all split K steps in a multicast plan, including any without shared inputs. |
| Supported memory modes | Which tested policies the implementation supports. Repeat `--memory-policy` to restrict both architectures to the same set. |

To check a set of measured values, replace the example inputs below:

    python -m scripts.analysis.analyze_rtl_budget --fixed-mhz 200 --adaptive-mhz 185 --switch-cycles 64 --multicast-cycles 16

Run the checks for a prototype with only serial operand service and no reuse
or multicast:

    python -m scripts.analysis.analyze_rtl_budget --memory-policy cold --fixed-mhz 200 --adaptive-mhz 185

The program writes CSV to standard output, or to a path passed with
`--output`. Use `--planning-ms` for extra adaptive host time charged once per
reported workload. With clock inputs, it reports fixed and adaptive modeled
time and the minimum adaptive clock needed to tie. Without frequency inputs,
it reports the allowable clock loss. For example, a ratio of 0.90 gives a
10% clock-loss budget before extra planning time.

## Sensitivity before the RTL results

Run `python -m scripts.analysis.analyze_rtl_budget --sweep` to examine all three memory
scenarios. At 32 backing and 128 on-chip words per cycle, the maximum clock
loss at break-even is:

| Workload | 16 switch cycles, 0 multicast cycles/step | 64 switch, 16 multicast | 256 switch, 64 multicast |
|---|---:|---:|---:|
| ResNet-50, batch 1 | 16.63% | 15.23% | 11.27% |
| VGG-16, batch 1 | 16.80% | 15.60% | 12.37% |
| Decoder prefill | 16.98% | 15.28% | 10.36% |
| Decoder decode | 11.78% | 11.18% | 11.12% |

These are budgets for the 128×128 memory-model workloads, assuming their
service times in array cycles stay the same as frequency changes. An
independently clocked memory system requires converting its bandwidth and
latency to cycles at each array frequency and reprofiling. Compute the
small FPGA prototype's measured latency separately using its own accepted-job
cycle count and board frequency. Use the workload budgets to interpret
the potential importance of the observed switch and routing costs.

[Memory profiles and method](memory_experiments.md) ·
[RTL implementation handoff](rtl_handoff.md)
