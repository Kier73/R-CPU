# Passive Thermal Memory Experiment

**Status:** Stage 1 capture/replay protocol and exploratory baseline  
**Scope:** passive host-reported thermal readings, aggregate CPU utilization context, replayable logs, PSA feature windows, and a first-order thermal response baseline.  
**Non-goals:** workload generation, fan/clock/power control, hardware attestation, calibrated thermometry by assumption, or claims of universal physical computation.

## 1. Experimental question

How much short-term thermal state is predictable from the immediately preceding thermal state and the recent host-wide CPU busy fraction?

The initial model is deliberately simple. It tests whether a one-time-constant thermal response has explanatory value over a persistence baseline. It does not establish that thermal state is an independently useful computer.

## 2. Passive capture

On a Linux host, run:

```sh
rcpu-thermal-capture thermal-session.jsonl --samples 180 --interval 1
```

Each sample records:

- sequence number;
- host monotonic timestamp and UTC wall-clock timestamp;
- each readable `/sys/class/thermal/thermal_zone*/temp` value and reported zone type;
- aggregate system CPU busy fraction from `/proc/stat`, when available.

The aggregate CPU busy fraction is computed from deltas in the Linux aggregate CPU counters. Idle and I/O-wait time are excluded from busy time. Guest and guest-nice counters are not added a second time because Linux includes them in user/nice accounting.

The utilization value in sample \(k\) summarizes the interval between the prior and current CPU-counter reads. It is therefore paired with the temperature transition ending at sample \(k\). The first sample has no preceding interval and stores a missing CPU utilization value.

No workload is generated. No processor control, fan control, firmware setting or power limit is changed. CPU busy fraction is system-wide and does not identify which process caused the load.

Sensor read timestamps are host read times, not the sensor's internal conversion times. Host thermal-zone readings may represent package, core, ACPI, GPU or other reported sensors; the zone name/type must be retained when interpreting results.

## 3. Capture file and replay integrity

The capture is newline-delimited JSON with a header, ordered sample records and a required footer. Every record is SHA-256 chained to its predecessor. The file is written to a temporary sibling and atomically renamed on completion.

Replay rejects:
- invalid JSON or schema;
- missing footer or sample-count mismatch;
- broken predecessor links or digest mismatches;
- non-contiguous sample sequence;
- non-increasing monotonic timestamps;
- invalid sensor/time values.

The digest chain detects accidental edits, corruption and truncation. It is not a digital signature, hardware attestation, or protection against an actor who can rewrite the file and recompute the chain. Session IDs and host metadata are identifiers, not trusted identities.

## 4. PSA feature replay

To encode thermal readings into PSA feature windows:

```sh
rcpu-thermal-analyze thermal-session.jsonl \
  --zone thermal_zone0 \
  --uncertainty-c 0.5 \
  --window-size 5
```

The `--uncertainty-c` argument is mandatory. It must be an absolute temperature error bound justified by the sensor specification or an independent calibration. The program does not infer a sensor accuracy from decimal formatting or from the Linux interface. A number typed at the command line is an operator assertion; it does not become hardware calibration merely by being recorded.

Missing zone readings remain missing. Windows with fewer than two valid temperature samples are skipped and counted. Other incomplete windows produce PSA missing-sample flags and sample-coverage confidence. PSA feature uncertainty is propagated through level, actual-time slope and mean-square energy.

The current reference model uses the snapshot host timestamp for cross-channel alignment and preserves the sensor's individual read timestamp as provenance. It does not resample independent sensors onto a common physical clock.

## 5. First-order thermal RC baseline

For consecutive temperature samples \(T_k,T_{k+1}\), elapsed time \(\Delta t_k\), and interval-ending host CPU busy fraction \(u_{k+1}\), use:

\[
T_{k+1}=a_k T_k+(1-a_k)(\beta_0+\beta_1u_{k+1})
\]

\[
a_k=e^{-\Delta t_k/\tau}.
\]

Interpretation:

- \(\tau>0\) is the fitted thermal time constant;
- \(\beta_0\) is the modelled equilibrium temperature at zero host CPU busy fraction;
- \(\beta_1\) is the modelled equilibrium-temperature change from zero to full host CPU busy fraction.

For each candidate \(\tau\), the transformed equation is linear in \(\beta_0,\beta_1\). The implementation searches a logarithmic grid of \(\tau\) candidates and solves the two-parameter least-squares problem. It chooses the candidate with minimum training squared error.

Transitions are created only from adjacent samples with both temperatures and an interval-ending CPU busy fraction. Missing values are not filled and gaps are not bridged. The first 70% of complete transitions, in time order, is the training partition; the final 30% is the held-out test partition. The held-out one-step prediction RMSE is compared to persistence:

\[
\hat T_{k+1}^{persist}=T_k.
\]

A fitted \(\tau\) on the search boundary is a warning that the chosen interval did not identify a well-contained optimum. A low test RMSE is predictive evidence within this capture only. It is not causal proof: ambient temperature, GPU activity, fan policy, background processes and sensor selection may confound the relationship.

## 6. Recommended protocol

1. Use a stable host placement and avoid moving the laptop during the capture.
2. Begin with passive observation during ordinary use; note unusual ambient changes or task switches externally.
3. Prefer longer captures than the model's likely thermal time constant. Short sessions may not identify \(\tau\).
4. Preserve the raw capture and analyze a copy. Never modify the source log.
5. Select the sensor zone deliberately. Do not merge different physical sensors merely because their values share degrees Celsius.
6. Supply an uncertainty bound only when supported by a sensor specification or calibration. Otherwise retain the raw capture and defer PSA numeric encoding.
7. Compare first-order RC against persistence on the chronological held-out segment. Record when the RC model fails to beat persistence.
8. Repeat across sessions and host states before generalizing. Adjacent windows from one session are not independent experiments.

## 7. Evidence and limits

This software path has synthetic regression tests for capture integrity, sample gaps, uncertainty hand-off, CPU counter arithmetic and model fitting. Those tests establish software behaviour only. They are not a measurement of any particular laptop.

No live thermal capture, hardware calibration or physical result is included with this code change. A successful run means the pipeline processed the supplied observations; it does not validate the sensor or prove physical memory usefulness.

The next meaningful evidence step is to collect multiple real passive sessions, document the chosen sensor's measurement accuracy and compare the same model against persistence on held-out sessions, not merely later points from the same recording.
