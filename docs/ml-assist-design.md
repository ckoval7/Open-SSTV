# ML-assisted receive: design

Branch `feat/ml-assist`, cut from `feat/weak-signal-dsp` (483e75f), with the
uncommitted deep-search work (`deep_search.py`, `restore.py`, the
`sync_detect.py` changes) carried over.

## Ground rules

1. **Steer, never paint.** No model writes pixels. Models output decode
   parameters: line timing, frequency bias, line weights and denoise
   strength. The models also score candidates. Every pixel still comes from
   the audio through the existing DSP (`baseband_frequency`, `sample_pixels`,
   `restore_image`). A wrong model output can make the image worse, but it
   can't invent a callsign.
2. **NumPy inference.** The app gets no new runtime dependency. Weights ship
   as `.npz` files, about 8 MB FP32 in total (about 2M parameters), small
   enough to stay in L2/L3 cache. Ops are limited to ones that are cheap and
   exact in NumPy: conv1d/conv2d (im2col + matmul), depthwise conv, linear,
   ReLU/GELU, LayerNorm/GroupNorm (BatchNorm folded at export), pooling and
   a small GRU. Training uses PyTorch on the 4080 Super. Training code lives
   outside the package and is never imported by the app.
3. **Non-ML first.** The classical stages below come first: they're useful
   on their own, they become input features for the models, and they set the
   baseline each model has to beat.
4. **Score on hfchannel.** Every change is scored on the `~/hf-channel-sim`
   corpus (fading, QRN, QRM, drift), not just AWGN. The fixed corpus is never
   used for training.

## Inputs: audio + RGBL, aligned per line

Both models work line by line, so the two inputs share a coordinate system.

**Audio features** (per image line, the line's samples ± a margin, resampled
to a fixed `T` = 4 × pixels-per-line):

| channel | source |
|---|---|
| instantaneous frequency, normalized to the 1500–2300 Hz pixel range | `baseband_frequency`, unclipped |
| log envelope | magnitude of the analytic signal |
| local noise | discriminator variance in a sliding window |
| sync matched-filter response | `sync_tracker.sync_score` |
| in-band vs. out-of-band energy | catches QRM and crashes |

**Image features**: the current decode as R, G, B and L (luma), unclipped
floats from `restore.py`'s reader, as a strip of ±k lines around the target
line. Also two per-row values: the noise level measured from the sync pulses
and the sync-fit residual.

## Classical stages (phase 1)

These use the same "text is mostly vertical strokes" observation, done with
correlation instead of learning.

1. **Image-domain line alignment.** Cross-correlate each line's horizontal
   luma gradient with its neighbours' (upsampled, so offsets are sub-pixel).
   Vertical edges, which text is full of, give sharp peaks. Each line's
   offset is weighted by peak sharpness and fused with the sync tracker's
   timing in one robust fit. This repairs lines whose sync pulse was hit by
   a crash or a fade but whose picture content still lines up.
2. **Cross-channel alignment.** Martin and Scottie send G, B and R in
   separate scans, and PD sends Y and chroma in separate scans, so a timing
   error inside a line shows up as colour fringing. The same
   gradient-correlation estimates a per-scan shift against the luma edges.
3. **Vertical-consistency line weights.** Predict each row from the rows
   above and below (edge-directed, so diagonals survive). A row with a large
   residual relative to its noise level gets a low weight. The weights feed
   `restore_image`'s per-row noise, so bad lines are rebuilt from cleaner
   neighbours.
4. **Text-region map.** Mark regions with dense, roughly periodic vertical
   strokes and consistent stroke widths (a cheap stroke-width transform).
   Inside them, stages 1 and 3 use tighter windows. The map also seeds the
   OCR detector.
5. **Callsign grammar.** An ITU prefix table plus regexes for callsigns,
   Maidenhead grids, RST/SNR reports and the usual "CQ", "DE", "TNX" and
   "73". OCR decodes against it (phase 4) and the legibility critic uses it.

## Models

### LineNet: decode steering (two 723k-param models, 5.8 MB)

As built in phase 3 (`src/open_sstv/ml/linenet.py`). It steers timing only;
the quality head is trained but not yet used, and Δf and denoise strength
are left for later. Two models with the same architecture ship as an
ensemble: `linenet.npz`, trained on the line-dominant label, and
`linenet_sync.npz`, trained on the sync-dominant label. Their offset
distributions are averaged before the offset is chosen.

- **Input per line:** the audio around the tracked sync (instantaneous
  frequency and log envelope, in a window at the sync's leading edge and
  one at its trailing edge, 4 × 256 at 12 kHz, from 6 ms before each edge);
  the decoded row as R, G, B, L (4 × 128, unclipped); six scalars (colour
  family, sync length, pixel length, SNR).
- **Architecture:** a 1-D conv encoder over the audio (3 layers, flattened
  to 128), a 1-D conv encoder over the row (2 layers, to 64), a mixing
  layer, then four residual dilated convolutions *across lines* (dilations
  1, 2, 4, 8: a 61-line receptive field), since the dominant path changes
  slowly from line to line.
- **Outputs per line:** 97 logits for Δt from −3 to +9 ms in 0.125 ms bins;
  a quality estimate, log(1 + luma RMSE).
- **Decoding Δt:** the most likely bin, refined over its ±2 neighbours.
  Taking the mode rather than the mean keeps the choice on one path when two
  are plausible. Corrections under 0.1 ms are dropped (`DEADBAND_MS`): the
  labels are only good to about one 16 kHz sample, and on a clean signal
  the tracker is already exact.
- **Labels:** the start of the dominant path minus the tracked start.
  `linenet.npz` learns the path that carries the most power across each
  line's duration (`line_starts_dominant_line`); `linenet_sync.npz` the path
  strongest at the sync pulse (`line_starts_dominant`). See the phase 3
  results for why both.
- **Where it runs:** `restore_image(..., steer=True)` and
  `deep_search(..., steer=True)`, after the first demodulation and before
  the scan planes are read for denoising. Forward pass: about 0.4 s per
  model per 256-line image in NumPy, against several seconds for the
  restore itself.

### TextNet: detect, fit line edges, and read

- **Detector:** the finder uses RGB, luma, and any available audio planes
  to estimate the probability of text in each 4 × 4 cell.
- **Line edges:** a second network uses the same inputs to estimate the
  distances from each cell centre to the four edges of a line. TextNet
  separates lines by height on the page and joins nearby words on each row.
- **Recognizer:** TextNet pads each box and scales it to 32 rows. Six
  convolutions and a series of dilated 1-D convolutions produce one
  output column per four input pixels. The character set includes
  `A–Z 0–9 / - . : space` and `Ø` for a slashed zero. TextNet averages
  two recognizers (760k parameters and 3.0 MB each).
- **Decoding:** CTC prefix beam search (beam 12) ranks candidate lines
  with the callsign grammar (`callsign.score`). Station IDs and known
  callsigns can help resolve uncertain readings.
- **Confidence:** a station ID match or a prior match is enough to mark
  a line as confident. Otherwise, the line needs at least four non-space
  characters. With audio, the estimated probability of an exact reading
  must reach 0.90 (`CONFIDENT_LINE`). The estimate combines three reads
  of the same box, one with all planes, one with the picture planes
  blanked, and one with the audio planes blanked. Without audio, as when
  you open an image file, the reading's own score must reach 0.90
  (`CONFIDENT`). Before either check, TextNet caps the score of a
  replacement from an alternate crop below `CONFIDENT` if it scored
  less than 0.98 (`REREAD_CONFIDENT`). Question marks indicate uncertain
  characters (see "Phase 5").
- **Critic (experimental):** ranking decodes by text likelihood gave the same
  exact line score as always steering on the simulated
  card (see "Phase 4 results"). `deep_search` omits this step.
- **Output to the user (phase 5):** confident lines outlined on the RX
  preview and listed under it, the sender's call in the gallery and the
  log form (`ml/text_reading.py`). See "Phase 5".

## Training data

There are two sources: our own on-air captures in `meme_sources/`, and a
large generated set passed through the HF simulator. Neither goes into git.

### meme_sources and the on-air recordings (real, small)

17 folders (`manifest.csv` describes each). Each pairs the original web
image (`source/`) with 1–4 of our own on-air decodes (`received/`, 320×256,
Robot 36, Martin and Scottie, from both `test` and `upstream_main` builds).
The source of each decode is known, but the transmission differs: other
crops, mirroring, padding, and captions the sender added.

**Audio.** The `test` build autosaves RX audio next to its images in
the configured `images_save_dir`: 196 WAVs (1.1 GB, 16–17 Dec,
Martin M1/M2, Scottie S1/S2, Robot 36) beside 587 PNGs. Matching by
timestamp gives 19 distinct WAVs that cover 16 of the 17 folders. Only
`homer_arms_up` has no recording. The `upstream_main` decodes have no WAV of
their own, but each falls 0–19 s from a `test` WAV of the same mode, so both
builds decoded the same transmission. Phase 0 confirms each match by
decoding the WAV. The other 177 WAVs are unlabelled on-air audio.

**Where it lives.** Training reads from a local data directory set by
`OPEN_SSTV_DATA`, outside both checkouts, with `meme_sources/` and a copy
of the on-air WAVs. It doesn't read straight from the Windows folder, because WSL's
`/mnt/c` is slow. A `pairs.json` index records folder, received PNG, WAV,
source, time offset, and registration. None of this, and nothing derived
from it, is committed.

How we use it:

1. **Real-world hold-out (audio → image).** These pairs are the only test
   that runs the real path end to end. Register each received decode to its
   source with a similarity transform, a mirror flag and a crop box, from
   feature matching and then ECC refinement. The registered source becomes
   the reference. Then decode the WAV with the baseline and with each new
   stage, and score PSNR and SSIM where sender and source agree (captions
   and second panels are masked). The old PNGs are kept as a third point:
   what each build actually showed on the night.
2. **OCR ground truth from real decodes.** Transcribe the captions and
   overlay text by hand, with boxes, into `labels.json`. These are the only
   labelled examples of text that crossed the air with audio attached, so
   they're test data only, never training data.
3. **Real-channel labels and a noise bank (from all 196 WAVs).**
   - *Timing:* find each recording's line starts with an offline oracle:
     the full sync tracker plus image-domain alignment, cross-checked
     between the two builds' decodes. Keep only lines the methods agree on.
     That gives real timing labels with real sender clock skew and glitches.
   - *Channel residual:* where a recording has a registered source, re-encode
     the source in the recording's mode, align it, and subtract. What's
     left is real noise, QRM, crashes and fading. Cut it into a noise bank
     that the generator can mix into synthetic transmissions next to
     hfchannel's models.
   - *Fine-tuning and calibration:* the unlabelled WAVs, with oracle timing,
     fine-tune LineNet's timing and quality heads and test whether its
     confidences are calibrated on real audio.
4. **Content and style for generation.** The source images become base
   content for the generator (random crops, scales and mirrors, as the
   senders did). The captions in the received images set the text styles
   the generator imitates: top and bottom meme captions in a heavy sans
   with an outline, text on a white card, and text over a letterbox.
5. **Degradation reference.** We compare simulated decodes' error
   statistics (streaks, slant, colour fringing, noise texture) against the
   real ones to check that the channel randomization covers what we see on
   air.

Split by transmission, never by file. A `test` WAV and its `upstream_main`
PNG are the same transmission, so they always land in the same split.

### Generated (bulk)

Generated on the fly in a worker pool feeding the GPU. The models are small,
so generation is the bottleneck and the 32 cores do the work. There's
nothing to store except a fixed validation shard, and each epoch sees new
data. A rough estimate is 5–10 transmissions per second, and that needs
measuring in phase 0.

1. **Content.**
   - meme_sources originals, augmented (see 3 above).
   - Procedural images: gradients, shapes, textures, test cards and colour
     bars, so the models see hard vertical edges and flat fields.
   - An openly licensed photo set (for example DIV2K, or a COCO or Open
     Images subset), so natural images aren't limited to 17 sources. This
     is a download and needs your OK.
2. **Text overlays.** Strings: callsigns generated from the ITU prefix
   table, grids, reports, names, "CQ"/"DE"/"73" layouts, and meme-style
   captions. Fonts: openly licensed ones bundled under `training/fonts/`
   (Anton or Oswald for the meme style, and DejaVu, Liberation and Noto for
   templates), at sizes 10–48 px, with outlines, shadows, cards and
   contrast varied. The ground truth is each string and its box.
3. **Encode** with both `open_sstv.core.encoder` and hfchannel's reference
   encoder (`hfchannel.sstv`), which is independent of PySSTV. That way the
   models don't learn one encoder's timing quirks. Modes are weighted
   toward Robot 36, Martin M1/M2, Scottie S1 and PD 120. Sender-side faults
   are injected as well: sample-clock skew (slant) and the line-timing
   glitches that 483e75f handles.
4. **Channel.** Build `hfchannel.ChannelConfig` directly with randomized
   parameters, not the named presets:
   - SNR from −5 to +20 dB;
   - Watterson delay and Doppler spread, Rician K;
   - QSB depth and period;
   - crash rate, crackle and buzz;
   - interferers (CW, RTTY, voice, digital crowd, a second SSTV station);
   - tuning offset and drift;
   - AGC constants.

   The named presets are only sampling anchors, so the fixed corpus's
   exact configurations and seeds are never trained on. A share of samples
   also gets a clip from the real noise bank (see above) on top of, or in
   place of, the simulated noise.
5. **Decode** with the current pipeline and log every intermediate: tracked
   line starts, AFC, per-row noise and unclipped planes. The labels come
   from the generator:
   - true line starts (encoder segment times + `rx_delay_samples` + skew);
   - the true offset and drift;
   - the clean image;
   - the text strings and boxes.

### Hold-outs

- the fixed hfchannel corpus (the memory rule: every decoder change is
  scored on it);
- the meme_sources transmissions: 19 WAVs with registered sources and
  hand-labelled text (real-world image and OCR, audio end to end);
- `onair_compare/`.

## Evaluation

Run against the baseline (current `restore_image` / `deep_search`):

- image: PSNR and SSIM against the reference on the corpus, per preset and
  SNR;
- timing: per-line start error (synthetic only);
- text: character error rate and exact callsign match rate, on the corpus
  (whose test card needs a callsign overlay, which phase 0 adds) and on the
  hand-labelled meme_sources captions;
- real world: PSNR and SSIM of meme_sources decodes against their registered
  sources;
- cost: wall time per image on CPU, and peak memory.

## Layout

```
src/open_sstv/core/text_regions.py   text map (model input)
src/open_sstv/core/callsign.py       grammar: calls, grids, reports, repairs
src/open_sstv/ml/runtime.py          NumPy ops + .npz loader
src/open_sstv/ml/linenet.py          feature extraction + LineNet forward
src/open_sstv/ml/textnet.py          detector, recognizer, CTC beam,
                                     station-ID prior (apply_ids)
src/open_sstv/core/fskid.py          FSK ID: encoder, decoder
src/open_sstv/core/cwid.py           CW ID decoder
src/open_sstv/core/station_id.py     the IDs after a picture, trust
src/open_sstv/ml/weights/*.npz       shipped weights (LineNet: 2 × 2.9 MB;
                                     TextNet: 0.4 MB detector, 0.4 MB edge model,
                                     2 × 3.0 MB recognizers)
training/                            torch models, datagen, train loops,
                                     export, parity checks (not packaged)
training/linenet/                    make_data (features + labels), model,
                                     train (exports linenet.npz)
training/eval_station_ids.py         FSK and CW IDs on every hfchannel
                                     preset
training/textnet/                    make_data (decoded pictures aligned
                                     to the clean ones), synth (degraded
                                     text lines), model, train_rec,
                                     train_det, eval_real, critic_study,
                                     id_prior_study
training/oracle_timing.py            restore PSNR with oracle and LineNet
                                     timing on the validation shard
training/bench.py                    scoring: hfchannel corpus, callsign-card
                                     corpus, on-air pairs
```

Every export checks torch against NumPy (LineNet: max abs difference
8e-6; TextNet: 2e-5). CI runs the NumPy side only (`tests/ml`): the ops
against their definitions, the steer hook with synthetic weights, and
the shipped TextNet weights reading rendered lines.

## Phase 0 status (17 Dec 2026)

- Data lives in `~/sstv-data` (`OPEN_SSTV_DATA`), outside git:
  - `onair/`: 196 WAVs + PNGs;
  - `meme_sources/`;
  - `fonts/`: 49 Windows fonts, used only for local rendering;
  - `photos/`: DIV2K (800), COCO train2017 (about 118k) and 1,765 of the
    user's own pictures (`local/photo`, `local/text`);
  - `derived/`: `onair_index.json`, `pairs.json`, `registration.json`,
    `text_labels.json`, `register/`, `val_shard/` (600 samples) and
    `text_corpus/`.
- **Pairs.** 27 of 33 meme_sources decodes are verified against their WAV
  (shift-tolerant NCC ≥ 0.6, most ≥ 0.95). 26 of 33 have a usable
  registration to the original (NCC ≥ 0.5 and ≥ 30 % agreement).
- **Text labels.** 85 hand-labelled items, 59 of them certain.
- **Generator** (`training/datagen/`): it simulates at 16 kHz and delivers
  48 kHz audio, because the receive filter removes everything above 8 kHz.
  - Timing labels are the decoder's own line grid on the clean, skewed
    audio, carried through padding, glitches and the receive filter's group
    delay at 1200 Hz. They agree with the decoder on clean signals within
    1–5 samples at 48 kHz.
  - Labels reference the first multipath tap; `meta.taps` keeps the
    channel so the centroid convention can be used instead.
- **Generation box** (`$SSTV_REMOTE`: 24 cores, 62 GB, data in
  `~/sstv-ml`): 8.4 samples/s, about 30k transmissions an hour. Locally
  (WSL, 30 GB) it manages 3.5 samples/s.
- **Baseline** (`derived/bench/baseline-483e75f.json`, on the box).
  Failed decodes count as 0 dB, so a variant can't score higher by
  refusing to decode.

  | variant | corpus failures | corpus PSNR | text-box PSNR (awgn 3/8/15 dB) | on-air PSNR (12 tx) | s/decode |
  |---|---|---|---|---|---|
  | `live` (`decode_wav`) | 48 / 644 | lowest | 13.5 / 15.8 / 19.0 | 14.45 | 3.6 |
  | `deep` | 9 / 644 | +0 to +1 dB on `live` | 13.5 / 15.8 / 19.0 | 14.46 | 7.3 |
  | `deep_restore` | 9 / 644 | +1.5 to +4 dB on `deep` | 15.0 / 17.4 / 20.2 | **17.68** | 11.6 |

  `deep_restore` is the bar to beat. Its gain inside text boxes (+1 to
  1.5 dB) is about half its whole-image gain (+2 to 4 dB), so the denoiser
  softens text. That's the gap the text-aware stages target. The hardest
  presets for everything are `contest`, `polar_flutter` and
  `itu_high_disturbed`.
- **Moved to phase 1.** The timing oracle and the real-noise bank both need
  image-domain line alignment, so they come after it.
- **Decoder findings** for the deep-search branch:
  - 52 of the 200 on-air WAVs are watchdog-cut recordings that start after
    the VIS. Both `decode_wav` and `deep_search` find nothing in any of
    them, although the live decoder drew rows from all of them, including
    one full Robot 36 image.
  - After a sender dropout, the tracker stays a full dropout length off for
    several lines.

## Phase 1 results (17 Dec 2026)

Scored with `training/eval_stages.py` (generated shard, exact labels) and
`training/bench.py` (hfchannel corpus, callsign card, on air).

| stage | result | kept? |
|---|---|---|
| Tracker: move each jump boundary back to where the jump began (`LineTracker.backtrack_boundaries`) | glitched samples +1.7 dB; no change elsewhere | yes, always on |
| Row check: a row that disagrees with both neighbours counts as noisier in NLM (`restore._vertical_ratio`) | +0.3 dB on generated data, gains in every SNR band; corpus +0.16, on air +0.18 (12/12 improved), card +0.16 | yes, `row_check=True` by default |
| Image-domain line alignment (gradient correlation against the neighbours' average) | −0.07 dB: the tracker is already sub-pixel (p90 0.4–0.9 px below 20 dB) | removed |
| Text-aware denoising (tall NLM search inside text) | ±0.0 dB | removed |
| Wider demodulator inside text | −0.6 dB: the bandwidth table is already well tuned | removed |
| Text map (`text_regions.text_map`) | 40 % recall, 16 % false positives | kept as a model input |
| Callsign grammar (`callsign.py`) | parses every on-air call and 20,000 generated ones; rejects grids, reports and words | yes; it also caught a generator bug (`KL73BP`) |

**Multipath timing is LineNet's first target.** On two-path channels the
tracker locks to the first-arriving path. FM capture makes the picture
follow whichever path is stronger at that moment. Decoding 453 multipath
samples with oracle timings (`training/oracle_timing.py`):

| second path dominates | n | tracker | first path | centroid | dominant path |
|---|---|---|---|---|---|
| <5 % of lines | 28 | 18.50 | 18.58 | 17.86 | 18.58 |
| 5–30 % | 266 | 17.66 | 17.93 | 17.49 | **18.18** |
| >30 % | 159 | 16.58 | 16.55 | 16.83 | **17.42** |

Per-line dominant-path timing is worth +0.5 to +0.85 dB on multipath
channels, which is most of real HF. The sync pulse (5–20 ms) is longer
than the path spread (0.2–7 ms), so classical peak picking can't separate
the two paths. The generator now writes `line_starts_dominant` (and
`line_starts_centroid`) from the channel's own tap fading, and LineNet's Δt
head is trained on the dominant label.

Text legibility: the denoiser's text-box PSNR runs 4–5 dB below the
whole-image figure. No classical knob helped, so it's left to the models
(per-region bandwidth and denoise strength, and candidate ranking by the
TextNet critic).

Still open: the real-noise bank. Phase 1 changes the plan for real-
recording timing labels: with the tracker sub-pixel and multipath the real
error, an image-based timing oracle adds little, so real WAVs are used for
end-to-end scoring and for fine-tuning against image quality.

## Phase 2–3 results (18 Dec 2026)

**Runtime (phase 2).** `src/open_sstv/ml/runtime.py`: float32 `.npz`
weights with a JSON `__meta__` (format version checked on load) and the ops
LineNet needs (`conv1d` via strided windows and `einsum`, `linear`, `relu`,
`softmax`, `sigmoid`). No batch norm, so nothing to fold. Torch and NumPy
agree to 6e-6 on export.

**Data.** `training/linenet/make_data.py` decodes each generated sample the
way the app does (VIS, line tracker, `restore.demodulate`, scan planes) and
stores LineNet's features with the labels: 12,205 training transmissions
(seeds 20,000,000 onwards, 24 % rejected for a missed VIS or no label),
about 3 per second on the generation box. Validation is `val_shard2` (767
usable). The tracker is within 0.25 ms of the dominant path on 72 % of
lines; LineNet on 92 %.

**What the steer is worth.** Restore PSNR on `val_shard2`
(`training/oracle_timing.py --all`), against the tracker and the oracles:

| channel | n | tracker | LineNet | dominant at sync | dominant over the line |
|---|---|---|---|---|---|
| single path | 309 | 20.45 | 20.46 | 20.45 | 20.45 |
| flutter (≥ 5 Hz spread) | 67 | 17.41 | 17.39 | 17.17 | 17.59 |
| second path dominates 5–30 % | 266 | 17.66 | **18.03** | 18.18 | 18.32 |
| second path dominates >30 % | 159 | 16.58 | **17.21** | 17.42 | 17.45 |

`training/bench.py`, `deep_steer` against phase 1's `deep_restore` on the
same files:

| track | n | ΔPSNR | worst | better / worse by > 0.1 dB |
|---|---|---|---|---|
| hfchannel corpus | 316 | **+0.74** | −0.60 | 222 / 18 |
| callsign card | 316 | +0.47 (text boxes +0.66) | −0.74 | 187 / 14 |
| on air | 12 | −0.00 | −0.42 | 3 / 2 |

Per preset (corpus): `ccir_poor` +2.52, `20m_evening` +2.01,
`ccir_moderate` +1.32, `summer_qrn` +0.97, `14230_busy` +0.76, `ccir_good`
+0.62, `ft8_neighbour` +0.56, `itu_high_disturbed` +0.44, `polar_flutter`
+0.39, `contest` +0.23, `nvis_40m` +0.21, `clean` and `awgn` ±0.00,
`ccir_flutter` −0.20. Decode time is unchanged within noise (two forward
passes add about 0.8 s to a 12 s deep search).

**What was tried on the way:**

| change | result | kept? |
|---|---|---|
| First model, 900 samples, 8 epochs | a third of the oracle's gain; RGBL row input made no difference | led to the full run |
| Audio-only vs. row-only ablation (6k samples) | audio alone matches the full model; row alone learns nothing | row kept as an input (no cost, wanted by later heads) |
| Gating by the model's confidence | every wrong correction it blocks costs about as many good ones | no |
| Median-smoothing Δt across lines | worse on multipath; the model already uses its neighbours | no |
| Deadband on small corrections | clean −0.36 → 0.00 and AWGN −0.34 → 0.00 at 0.1 ms; multipath unchanged | yes, 0.1 ms |
| Label: dominant over the line instead of at the sync | oracle better everywhere, flutter 17.17 → 17.59; the model trained on it fixes flutter on validation but not on the corpus | yes, as one half of the ensemble |
| Ensemble of the sync-label and line-label models | best or tied on every corpus preset; worst case −0.60 against −7.97 for the line model alone | yes |

The labels come from the 16 kHz channel simulation, so they are only good
to about one 16 kHz sample (0.06 ms); the deadband exists because a model
trained on them reproduces that noise on a clean signal, where the
tracker is already exact. Flutter on the corpus (`ccir_flutter`, 10 Hz
spread) is the one preset that still loses. On air the steer is neutral:
the 12 recordings have little multipath, so the real test is more
recordings from a long-path or evening band.

`steer` is off by default (`restore_image` and `deep_search`); phase 5
adds the setting (`rx_ml_steer`, Decode Audio) and `--steer` (CLI).

## Phase 4 results (18 Dec 2026)

**Runtime.** `runtime.py` gains `conv2d` (strided windows and
`tensordot`) and `max_pool2d`. Batch norm is folded into the convolutions
at export. Torch and NumPy agree to 2e-5 (recognizer) and 1.5e-7
(detector). Reading a 320 × 256 picture takes 0.16–0.44 s in NumPy,
depending on how much text it has.

**Data.** `training/textnet/make_data.py` decodes each generated
transmission the way the app does: the deep search on the validation
shard, and on training data a faster path (VIS, line grid,
`restore_image` with the steer) that is within 0–4 grey levels of it.
It then shifts the result into the clean picture's coordinates, so the
generator's text boxes apply. Training: 17,043 transmissions (15,000
from the generation box, 2,043 local), 36,215 usable lines for the
recognizer and 9,096 pictures with labelled text for the detector.
Validation: 977 transmissions, 2,087 lines. On top of the decoded lines,
each recognizer epoch adds 60,000 synthetic ones (`synth.py`: photo or
procedural backgrounds, multipath copies, row jitter, chroma smear, noise
and streaks); they lift exact validation reads from 0.24 to 0.40.

**Validation** (beam search with the grammar):

| model | exact lines | CER | exact by SNR <0 / 0–10 / 10+ dB |
|---|---|---|---|
| recognizer, decoded lines only | 0.24 | | |
| recognizer run 3 (+ synthetic) | 0.420 | 0.352 | 0.13 / 0.33 / 0.55 |
| recognizer run 4 (full data) | 0.425 | 0.351 | 0.15 / 0.33 / 0.55 |
| detector run 3 | box recall 0.57, precision 0.54, cell F1 0.73 at threshold 0.5 | | |

**Confidence.** On validation callsigns, reads at confidence ≥ 0.9 are
right 92 % of the time and keep 80 % of the right ones. Adding the
weakest-column test raised that to 93 % and cost more right reads, so
`CONFIDENT` is the confidence alone.

**Evaluation** (`training/textnet/eval_real.py`). The HF channel simulator
produced 310 recordings of one test card with seven callsigns (3,720
lines). The meme set contains 60 hand-labelled lines from on-air
receptions in `meme_sources`. "Recognizer" reads the labelled box;
"end to end" also finds it.

| | card | meme |
|---|---|---|
| recognizer exact / callsigns | 0.241 / 0.327 | 0.45 / 0.69 |
| end-to-end exact / callsigns | 0.177 / 0.273 | 0.35 / 0.58 |
| lines read confidently | 10.3 % | 28 % |
| of those, exact | 88 % | 100 % |
| confident callsigns right / wrong | 278 / 24 | 10 / 0 |
| confident reads with no text under them | 18 in 310 pictures; 0 with 4+ characters (phase 5) | |

End-to-end exact by preset: `clean` 0.58, `awgn` 0.48, `ccir_good`
0.31, `ft8_neighbour` 0.25, `nvis_40m` 0.24, `ccir_flutter` 0.23,
`20m_evening` 0.18, `ccir_moderate` 0.17, `14230_busy` 0.13,
`summer_qrn` 0.10, `ccir_poor` 0.10; `contest`, `polar_flutter` and
`itu_high_disturbed` 0. On the clean card, 11 of 12 lines are right
(one reads a G as C).

**What was tried on the way:**

| change | result | kept? |
|---|---|---|
| Synthetic lines alongside the decoded ones | val exact 0.24 → 0.40; meme callsigns 0.73 | yes |
| Greedy decoding instead of the grammar beam | fewer false callsigns (346 against 561 on validation), fewer right ones | beam, with the confidence gate doing the filtering |
| Two recognizers averaged | card wrong callsigns 1,193 → 997, meme exact 0.43 against 0.40 and 0.38 alone (runs 2 and 3) | yes (runs 3 and 4) |
| Merging same-row boxes across word gaps | detector precision 0.38 → 0.53 | yes |
| Detector retrained on the full data | end-to-end exact on the card 0.147 → 0.177 | yes |
| Critic: pick steered or unsteered decode by text likelihood | text-box PSNR 12.83 against 12.98 for always steering; exact lines equal (0.207) | no |

The critic study (`critic_study.py`) also measured what the LineNet steer
is worth for reading: exact lines 0.184 without it and 0.207 with it, on
the same 310 recordings. The ceiling for a perfect chooser was 0.208, so
steering every decode is already within a line or two of the best choice.

Where it falls short: the detector misses about 40 % of text boxes,
which is most of the gap between recognizer and end-to-end numbers.
Heavy flutter and impulsive noise (`polar_flutter`, `contest`,
`itu_high_disturbed`) read nothing. Captions in free English (memes)
lean on the ham-vocabulary grammar and read worse than calls and
exchanges.

## Phase 4.5 results: station IDs (18 Dec 2026)

Many senders key their callsign after the picture: an FSK ID (MMSSTV's
format, read by QSSTV), a CW ID, or both, FSK first. Both are decoded
from the audio, and the call feeds the RX log form and TextNet.

**FSK ID** (`core/fskid.py`). The format, from QSSTV's receiver: 22 ms
bits, 1900 Hz = 1 and 2100 Hz = 0; 6-bit characters (ASCII − 0x20), LSB
first; a 1500/2100/1900 Hz leader, start symbol 0x2A, the call, end 0x01,
and an XOR checksum of the call. The decoder computes coherent tone power
over each bit window at 13 tuning offsets (±150 Hz), finds the start
symbol at every timing, and keeps frames whose characters are callsign
characters, whose checksum matches and whose text parses as a callsign.
A frame's score is its mean bit margin minus a quarter of the leader's
(the 2100 Hz leader reads near −1); 0.72 is the floor. On 824 recordings
(corpus, card corpus, on air), picture audio that passes everything else
scores 0.69 at most, and real on-air IDs score 0.77 and up. In white
noise it reads every ID down to −5 dB and 70 % at −8 dB, below where
pictures stop decoding.

**CW ID** (`core/cwid.py`). A whitened spectrogram (each frame divided by
its median across frequency, so crashes cancel) picks the tone that swings
most between key-down and key-up. The envelope, thresholded half way in
amplitude (which keeps mark lengths unbiased at any SNR), gives the
keying's extent and a first Morse unit fitted to the run lengths. Then,
since software keys CW IDs with exact timing, the ID is decoded on one
grid of units: the unit (±4 %) and phase that put the most energy into
whole cells (a mark split over two cells keeps half its energy as the
sum of squares), a log-likelihood ratio per cell from its coherent
amplitude against the key-down level near it (re-estimated from the
decoded marks, three passes), and dynamic programming over valid
characters with 3-unit gaps inside words and 7 or more between them.
A neighbour is not an ID: the tone must start within 2.5 s of the
picture's end, must not stand as a narrow line during the 2 s before it,
and must be within 12 dB of the picture's level.

**Trust** (`core/station_id.py`, scored by `training/eval_station_ids.py`:
the end of a real Martin M1 picture, then both IDs at the picture's
power, through every hfchannel preset at −5 to 20 dB, 8 trials each, plus
the same channels with no ID):

| | read right and trusted | wrong and trusted | trusted with no ID sent |
|---|---|---|---|
| FSK, at most one weak bit | 65 % of 840 | 1 | 0 |
| CW, steady and clean (below) | 11.7 % | 0 | 0 |

The checksum alone let 15 wrong FSK reads through: a deep fade passes a
6-bit XOR about once in 64. All but 27 of the 574 right reads had at most
one bit with a margin under 0.3; all but one of the wrong ones had more.
CW took two rounds. The first decoder cut the envelope into runs and
read their lengths: through fading, chopped marks and merged spaces read
as other letters while still fitting whole units, and its fit score could
not tell (at 0.6, 181 right and 95 wrong; trusted at 0.8, 4 % with 1
wrong). Following the key-down level locally read noise as marks between
words (81 right). The grid decoder reads the call right in 287 of 840
trials against 185 for runs, every one on `awgn` from 0 dB, but its
wrong reads are confident: a mark lost in a fade is read as a space
against the unfaded level, so neither the character margins nor near-zero
cells flag it. The channel does. A call is trusted when its weakest mark
is at least 0.8 of its median mark (`STEADY`), no key-up cell inside it
holds more than 0.25 of one (`MAX_LEAK`, a mark faded part way), and
every other word of the ID is a callsign or a usual ID word (`ID_WORDS`),
since a fade inside a call splits it into a fragment and a stray letter
(N5FIY read as N5FI Y). Steadiness alone at 0.7 trusted 140 right and 11
wrong; with the word rule, 132 and 3; at 0.8, 95 and none. A mark that
vanishes completely is still invisible. On the synthetic set (white noise,
crashes, CW neighbours; 600 IDs and 600 stretches with none), 384 trusted
right reads, no trusted wrong ones and no trusted IDs from a neighbour.
Untrusted reads are hints: not shown as the sender's call, but passed to
TextNet, which only takes a call the pixels support.

Trusted FSK by preset at 10 dB: 1.0 on `awgn`, the quiet and moderate
Watterson paths and most scenarios; 0.75 on `itu_high_moderate`,
`itu_low_disturbed` and `polar_flutter`; 0.62 on `summer_qrn`; 0.12 on
`contest` and `itu_high_disturbed` (impulsive noise, 30 Hz spread).

**On air.** 200 recordings, through `deep_search`: trusted IDs after 15 of
the 166 decoded pictures, from 11 stations; where a station sent both,
FSK and CW agreed. One more FSK read has weak bits and is a
hint. The grid decoder reads one station's CW as "DE" and its call where
the run decoder had "EE" and the call (steadiness 0.80, just under trust;
that station's FSK ID is trusted). FSK IDs were also read in recordings whose picture did not decode,
so the CLI scans the whole recording for them.

**Where IDs are used.**

- `deep_search` reads the IDs after each picture into
  `DeepImage.station_ids` (with `DeepImage.end_s`) before searching the
  rest of the recording for pictures without a header: an ID's tones had
  been decoded as a 42-line Scottie S2 picture.
- The decode CLI prints them (`--deep` after each picture; otherwise, and
  when no picture decodes, a whole-recording FSK scan). Hints are marked
  unconfirmed.
- Live RX: `ImageComplete.end_sample` gives the picture's end in the
  retained recording; `RxWorker` keeps 3 s before it and listens up to
  `LISTEN_S` (20 s) or the next picture, then emits `station_ids`. A
  picture the watchdog cuts short has its recording scanned for FSK. The
  main window shows trusted IDs in the status bar and fills an empty
  callsign in the open log form; it never overwrites a typed one.
- TextNet (`textnet.apply_ids`): a word within 2 edits of an ID's call is
  replaced by the call when the line's CTC likelihood of the result is no
  more than `ID_MARGIN` (4 nats) below the reading's, and such a line
  counts as confident. On 1,115 validation lines with a callsign
  (`training/textnet/id_prior_study.py`):

  | margin (nats) | calls right | lines exact | wrong-ID rewrites |
  |---|---|---|---|
  | no ID | 0.364 | 0.343 | |
  | 2 | 0.439 | 0.401 | 0 |
  | 4 | 0.494 | 0.447 | 1 |
  | 8 | 0.524 | 0.473 | 1 |

  The fixes come from readings within 1–2 edits of the call; most
  remaining misses are lines too garbled to be near it.

**Open:** CW through deeper fading (a vanished mark is invisible; a
decoder could use the fading's continuity, or a callsign grammar inside
the search); filling rows that auto-log writes before the
ID arrives; sending an FSK ID on transmit (`make_fskid` exists).
Decode Audio and the gallery show IDs since phase 5.

## Phase 5: in the app and the CLI (18 Dec 2026)

**Settings** (Settings → Audio → Receive): `rx_read_text` (on) reads the
text on every received image; `rx_ml_steer` (off) passes `steer` to
`deep_search` in Decode Audio. CLI: `--read-text` and `--steer`.

**Reading** (`ml/text_reading.py`, `ui/offline_workers.TextReadWorker`).
A long-lived worker on its own thread reads each image as it completes,
live or from Decode Audio (0.1-0.2 s at 320 × 256), and again when
station IDs arrive, with their calls as hints. Results are keyed by the
image's gallery key, so a late read or ID lands on the right thumbnail
and the right log form.

**Shown:** only `TextRead.confident` lines. Phase 5 adds a length rule:
a confident read needs four characters or more (`MIN_CONFIDENT_CHARS`)
unless an ID confirms it. Of 421 confident reads on the card corpus and
meme_sources, 19 of the 24 two- and three-character ones matched no text
(a mark boxed and read as "73" or "RON"; a PD 120 picture with 48-pixel
text read "73" at 0.93 from a 12 × 8 fragment). With the rule, the card
corpus has no confident read off a text line (18 before); the labelled
line scores are unchanged.

- **Preview:** each confident line outlined, its reading above it, drawn
  on the scaled preview only (saved and transmitted images are as
  received); a line under the preview lists the station ID and the text.
- **Gallery:** the call under the mode (a trusted ID, else the text's
  sender), the ID and text in the tooltip.
- **Log form:** `PictureText.sender_call` offers the call after `DE`, or
  else the only call other than the user's, never a guess between two.
  `LogQsoDialog.suggest_callsign` ranks sources: a station ID replaces a
  text suggestion still in the field; nothing replaces typed text.
  Gallery *Log QSO…* fills it from what was read with that image.

**GPU for evaluation.** `training/textnet/gpu.py` runs TextNet's two
networks in PyTorch from the shipped `.npz` (TF32 off: with it, readings
changed; without, outputs match NumPy to 8e-5 and every reading is the
same). The card + meme score takes 15 s in one process instead of
16 CPU processes.

**Found and fixed on the way:** `restore_image` smeared text on
noiseless Robot 36 audio (an encoder's WAV). The row check
(`_vertical_ratio`) divided each row's disagreement with its neighbours
by the median row's, which a flat background with no noise makes zero, so
text rows counted as up to 233× noisier than the image and were rebuilt
from their neighbours (PSNR 20.6 dB against 28.8 for the plain decoder).
The median is now floored at what white noise of the image's own noise
level gives (`_NOISE_ROW_LEVEL`): noiseless Robot 36 restores at 29.6 dB
and reads its text. On the hfchannel corpus through `--deep` (312 files,
13 presets, 3 SNRs) nothing changes: 99.0 % decoded before and after,
mean PSNR within 0.01 dB in every cell.

## Colour restore and ID-confirmed lines (18 Dec 2026)

**Colour.** Denoised images looked washed out and smeared next to the
noisy live decode, whose colour and detail were sometimes easier to read.
Three changes to `restore.py`, then a lighter NLM:

- **Per-colour scan repair** (RGB modes). A crash or fade often spoils
  one colour scan of a line and not the others. A scan whose row check
  (`_vertical_ratio`) is over 2, over twice either other colour's, and
  at least 6 byte units is rebuilt from that colour's nearest good rows,
  and its row counts as twice as noisy in NLM (`_SCAN_DISTRUST`). Trusted
  as a clean row, the repair's errors spread and it lost up to 1 dB at
  the lighter strength. Borrowing the other colours' line-to-line detail
  (with a fitted sign and scale) gained nothing, so it was dropped. With
  12 synthetic bursts per picture at 4x the noise, it finds 11–12 at 5
  and 15 dB; at the shipped strength it gains 0.5–0.7 dB on the colour
  card at 5 dB and stays within 0.25 dB elsewhere (Martin M1 and
  Scottie S1, card and on-air picture, 5 and 15 dB).
  The absolute floor stops it flagging the clean corpus Martin M1
  (74 false flags without it, -0.8 dB).
- **Colour alignment** (RGB modes, 64+ lines). Each colour pair's
  horizontal gradient magnitudes, smoothed over 15 rows, are correlated
  at lags up to 3 px, refined to a fraction of a pixel, and solved by
  least squares relative to the middle colour. A colour off by a quarter
  pixel or more is read again from the audio at its own time. Synthetic
  shifts of 1.5, -1.0 and 2.0 px measure within 0.1 px. On air it fires
  on 1 of 154 RGB pictures: real senders are aligned.
- **Saturation restore.** After NLM, colour planes are scaled up, over
  5 px neighbourhoods, towards the noisy planes' energy less the
  noise's, never down: at most 1.5x for RGB modes and 1.3x (with 1.5x
  the noise allowed for) for Robot 36 and PD, where the full restore
  cost up to 0.7 dB.
- **Lighter NLM:** h 0.5 luma, 0.7 colour (was 0.8 and 1.5), chosen by
  the user from side-by-side on-air sheets (superseded the next day; see
  "Texture and sharpness").

Card corpus (117 recordings, Martin M1, Scottie S1, Robot 36 at 3, 8
and 15 dB, no steer):

| Variant | PSNR | Saturation kept | Edge NCC | Confident text right / wrong |
| --- | ---: | ---: | ---: | ---: |
| Old strength | 16.54 | 0.863 | 0.543 | 114 / 17 |
| Old strength + the three | 16.53 | 0.902 | 0.544 | 111 / 17 |
| **Shipped (lighter + the three)** | 15.88 | 0.915 | 0.530 | 107 / 19 |
| No denoise | 13.47 | 0.967 | 0.448 | 84 / 19 |

On the hfchannel corpus through `--deep` (312 files) decoding is
unchanged (99.0 %) and PSNR is 0.48 dB lower on average, the price of
the lighter strength. Against the live decoder on the exact grid, Martin
M1 and Scottie S1 keep their gain within 0.5 dB from -5 to 10 dB (+9 dB
rather than +12 at 20 dB); PD 120 and Robot 36 lose 1-1.5 dB of it at
5 dB and below, still gaining 3.4-5 dB.

**Texture and sharpness (19 Dec).** On a weak Robot 36 (about 2 dB) and
a Scottie S2 (10 dB) from the air, the denoised pictures were still
smeared and plastic next to the live decode. The "lighter" h above had
barely changed anything: NLM weighted every patch within the expected
noise distance at 1 (`max(dist - expected, 0)`), so h only shaped the
tail, and most of the smoothing came from that dead band. Changes:

- `_LUMA_FLOOR = 0`: luma weight falls from the first difference;
  colour keeps the dead band.
- `_LUMA_H = 0.65`, chosen from on-air sheets (0.5 and 0.8 tried).
- Live demodulator bandwidth (`_WIDE_BANDWIDTH = False`): the wide one
  needs strong smoothing; with light smoothing it cost 1-5 dB.
- `_DESPOT = 2`: colour more than 2 sigma from its 5x5 median is replaced
  by it. FM clicks in a colour scan leave saturated spots no similar
  patch averages away; they read as content and break up shapes.
- Edge-gated horizontal unsharp mask on luma (amount 1, sigma 1 px),
  full at edges over twice the leftover noise, none below it, and faded
  out from 20 to 30 dB SNR (a noiseless Martin M1 lost 8 dB to it).
  Ungated, or adding back vertically averaged removed detail, lost on
  both PSNR and edge fidelity.

Synthetic grid (Martin M1, Scottie S1, Robot 36, PD 50 at 15, 5, 0 dB;
mean PSNR / edge-gradient NCC): live 17.45 / 0.204, previous default
23.52 / 0.371, h 0.65 unsharpened 22.43 / 0.281, shipped 21.98 / 0.300.
Card corpus: PSNR 14.97 (15.88 before), saturation kept 0.915 (same),
edge NCC 0.499 (0.530), confident text right / wrong 110 / 15 (107 / 19).
On the hfchannel corpus through `--deep` (312 files), decoding is
unchanged (99.0 %) and PSNR is 0.63 dB below the phase 4.5 restore; the
noiseless recordings stay within 0.5 dB of the plain decoder. PSNR and
edge NCC both reward smoothing; the setting was chosen by eye for
texture, at that measured cost.

**ID-confirmed lines.** An ID match made a whole line confident. On air,
the detector boxed a house and KB3RCO as one line; the house read as
"CQ", and the line (confidence 0.60) showed as "CQ KB3RCO" because
KB3RCO matched the FSK ID. Now an ID confirms only its call: on a line
below `CONFIDENT`, the reading becomes the call alone, its box narrowed to
the call's columns (a Viterbi CTC alignment, `textnet.align`), and its
confidence is re-read on that crop.

**ToCall.** Calls read on the preview are clickable, on the picture and in
the line under it, and fill the QSO panel's ToCall.

## Unsure characters (19 Dec 2026)

An on-air Martin M2 image at about −9 dB said "Hi KS4OT JIMMY /
De KA0RG / Op Ron". The reader got most characters right but mistook
the G in KA0RG for a C. All three lines scored 0.68–0.88, below
`CONFIDENT` (0.9), so the preview showed none of them. With doubtful
characters marked, the same picture reads
`? KS4OT J?MMY · DE KA?R? · OP: ??N`.

**Character scores.** For each non-space character, `textnet.char_confidence`
compares the original line with versions that substitute or delete
that character. It tries the 4 highest-scoring alternatives in the
columns aligned with the character. Using CTC forward log likelihoods,
the score is `p = 1 / (1 + Σ exp(ll_rival − ll))`, with each exponent
capped at 50. If the character's peak probability is at least 0.99,
the reader uses that peak and skips the comparison. Spaces score 1.
Scoring took 2–13 ms per line.

**Calibration.** On 2,087 validation lines scored on the GPU, raising
the cutoff improved accuracy but hid more correct characters.

| Cutoff | Accuracy above or at cutoff | Correct characters retained |
| --- | ---: | ---: |
| 0.7 | 97.5 % | 83 % |
| 0.8 | 98.4 % | 72 % |
| 0.9 | 99.2 % | 66 % |

Below 0.7, characters were still correct 90 % of the time in confident
lines and 46 % in other lines. That's why `TextRead.marked` leaves
confident lines alone. In other lines it replaces each character below
`SURE_CHAR` (0.7) with `?`.

**Display.** `TextRead.shown` includes confident lines. For any other
line, at least 4 characters (`MIN_CONFIDENT_CHARS`) and at least 60 %
of the characters (`SHOW_SHARE`) must score 0.7 or higher. Spaces don't
count. `PictureText.shown` collects the lines that qualify.

Across 310 card recordings, the number of lines shown rose from 383 to
991. In 75 % of the displayed lines, every unmarked character was right.
Most remaining errors were insertions or omissions. A `?` can't flag
the missing "i" when the reader sees "H" for "Hi". Of 476 boxes without
text, 3 passed the display threshold.

**Partial callsigns.** A separate 0.8 cutoff for callsign characters
turned KA0RC into `?A???`, leaving too little to click or correct.
We dropped that cutoff. The function `callsign.is_partial_callsign`
allows up to four question marks covering at most half the word.
Some combination of letters or digits in their place must make a valid
callsign. At least one digit must remain visible unless
`callsign.call_words` finds the word immediately after CQ or on either
side of DE. Without that check, `J?MMY` qualified because it could
spell J0MMY.

**Logging.** Clicking a partial callsign copies it to **ToCall**, which
stays outlined in amber while it contains a `?`. Only confident lines
supply sender suggestions from the picture text. If `callsign.has_unsure`
finds a `?`, **Log QSO** blocks saving, silent logging opens the form,
and **External Log** sends nothing over UDP.
`LogbookCoordinator.save_draft` raises `UnsureCallsignError` for the same
case.

**Retraining.** The on-air picture had noise of σ 25–60 per RGB channel.
Fine-tuning recognizer run 3 on synthetic lines with noise up to σ 60
per channel changed the validation exact-match rate from 0.420 to 0.419.
Scores on the card and meme holdouts stayed flat, and the reader still
returned KA0RC. We discarded that model.

Retraining on 20,000 synthetic Martin and Scottie transmissions from
−8 to +6 dB (`make_data --profile rgb_weak`, recognizer run 6) raised
exact reads on that profile's hold-out from 0.24–0.25 to 0.26, but
confident callsigns on the card corpus went from 24 wrong to 38. It was
not shipped; the audio-plane models below replaced it.

## Audio planes in the recognizer (19 Dec 2026)

The decoded picture keeps one value per pixel. The audio carries more:
how the tone moved inside the pixel and how steady the signal was.
`ml/audio_planes.py` cuts that from the same scans the decoder read
(`restore.read_scans`, after colour alignment and steering) and lays it on
the picture's grid, per colour scan (R, G, B or Y, Cr, Cb):

- `hi`: the tone mean over 4 sub-windows per pixel (4× horizontal
  detail);
- `spread`: the tone's standard deviation inside the pixel (FM noise);
- `level`: the envelope against the picture's median (fades, QRN).

The recognizer takes 15 channels: RGBL, the 9 planes and two flags
(RGB or YCC audio). `textnet.fit_crop` drops or zero-pads channels, so a
4-channel model and a picture without audio both still work.
`model.widen_input` starts the new channels at zero weight; training
drops the audio on 20 % of lines (`--drop-audio`) and synthetic lines
have none. Planes cost about 0.27 s per picture. **Decode Audio** and
`open-sstv-decode --deep --read-text` pass them; live receive reads a
restored copy (below).

Data: the same 20,000 `rgb_weak` transmissions regenerated with
`make_data --audio --keep` (19,000 train, 12,781 with planes; seeds
60019000–60019999 held out). `--keep` stores each fast decode's audio and
whole-picture planes on the generation box for a later detector.

Recognizer runs 7a/7b (from runs 3 and 4, 12 epochs, beam + grammar):

| model | tn_val exact / CER | rgb_weak hold-out exact (<0 dB) |
|---|---|---|
| run 3 / run 4 (shipped before) | 0.420 / 0.352, 0.425 / 0.351 | 0.242 (0.149), 0.252 (0.165) |
| run 6 (picture only) | 0.425 / 0.343 | 0.258–0.264 (0.170) |
| run 7, audio withheld | | 0.257–0.260 (0.162–0.171) |
| run 7, with audio | 0.425 / 0.343, 0.423 / 0.346 | 0.273 (0.183–0.186) |

Card corpus, re-decoded with today's decoder (the baseline moved with
it), end to end, ensemble of two:

| | exact | confident lines | of those, exact | confident callsigns right / wrong |
|---|---|---|---|---|
| runs 3 + 4 | 0.183 | 10.9 % | 85 % | 287 / 29 |
| runs 6 | 0.188 | 12.3 % | 86 % | 324 / 34 |
| runs 7, audio withheld | 0.188 | 11.0 % | 85 % | 288 / 30 |
| runs 7, with audio | 0.188 | 10.7 % | 88 % | 284 / 24 |

Memes (picture only): confident callsigns 10 → 11, none wrong. Runs 7
ship as `textnet_rec.npz` / `textnet_rec2.npz`: with audio they make a
fifth fewer confident wrong callsigns (24 against 29) for about the same
number of right ones, and without it they match the old models.


### Live receive reads a restored copy

Planes made for the live picture did not help. The live decoder neither
refits the line grid nor aligns the colours, and its picture is not
restored; the recognizer learned restored pictures with matching audio.
On 293 card recordings fed through the live `Decoder` (end to end,
ensemble):

| live receive | exact | confident callsigns right / wrong |
|---|---|---|
| runs 3 + 4, live picture | 0.148 | 211 / 17 |
| runs 7, live picture | 0.156 | 218 / 19 |
| runs 7, planes on the live picture | 0.152–0.153 | 213–214 / 20–25 |
| **runs 7, restored copy with audio** | **0.197** | **283 / 25** |

So the main window puts the recording on the live picture
(`text_reading.RECORDING_INFO_KEY`). The text worker restores the picture
from it as the fast training path does (`audio_planes.restored_copy`:
VIS, refined grid, `restore_image` with the steer), lays it on the live
picture by the luma shift with the best correlation (`best_shift`, ±16
rows, ±4 columns, at least 0.5), reads the copy with its planes and moves
the boxes onto the live picture. The copy is kept for the re-read when a
station ID arrives, and dropped from the previous image when a new one
comes in. 259 of 293 pictures got a copy; the rest have no VIS in the
recording or don't match, and are read as before. It costs about 4 s per
picture on the text thread. The live picture shown and saved is
unchanged.

### Big text in heavy noise

On a −5 dB-looking Scottie S1 from the air, with "CQ SSTV" about 60 rows
tall, the detector's map stayed under 0.4 over the lettering, though the
recognizer read the hand-drawn box as CQ SSTV at 0.94. Each letter is
wider than the detector sees at once, and the noise is per pixel.
`textnet.detect_boxes` also runs the detector on a half-scale copy
(2 × 2 means) and adds boxes at least 24 rows tall that cover a
full-scale box by no more than 0.3 of the smaller one. On that picture it
finds the line (CQ SSTV, 0.93). On the card corpus confident reads don't
change; unconfident false boxes go from 414 to 464, and none of them is
shown (0 extra lines in `PictureText.shown` over 310 pictures). The card
and meme sets have no big text this noisy, so they don't measure this.

The `big_text` profile in `training/datagen/sample.py` selects one to three
short strings such as a callsign, "CQ SSTV", "DE" followed by a callsign,
or "73". Font sizes range from 1/8 to about 1/3 of the picture height
(upper limit 1/3.2). The profile favors heavy fonts and bold, outlined,
extruded, or rainbow lettering. SNR ranges from −10 to +2 dB in Martin
M1/M2, Scottie S1/S2, Robot 36, and PD 90/120. Of 20,000 recordings from
`training/textnet/make_data.py --profile big_text`, 17,587 decoded.
The held-out set `tn_val_bigtext` covers seeds 61019000–61019999
(1,000 recordings, 1,691 text lines).

Training the detector from scratch with the added data raised end-to-end
exact matches on `tn_val_bigtext` from 20.6% to 24.8%. On the simulated card,
confident callsign counts (right/wrong) changed from 284/24 to 227/48,
and false boxes nearly doubled. Fine-tuning the original detector gave
197/27. Neither version shipped. `train_det --init` loads exported weights
with identity BatchNorm. `train_det` now shuffles validation pictures to
include all validation directories in the per-epoch check.

Fine-tuning the original recognizers with the full training split raised
confidence on the simulated card. At similar misread counts, this pair gave 295/34
against 327/37 for the original pair at a lower threshold. The pair
shipped in `2b96f04` used a quarter of the added training data (4,750
recordings) for 12 epochs of fine-tuning from the original weights with
audio input and a learning rate of 5e-4.

| Test set | Confident callsigns (right/wrong), original → new | End-to-end exact, original → new |
| --- | --- | --- |
| `tn_val_bigtext` | 72/3 → 91/4 | 20.6% → 21.6% |
| `tn_val` (regular synthetic) | 216/5 → 234/7 | 27.2% → 27.1% |
| Simulated card (310 pictures) | 284/24 → 311/28 | |
| Live receive (restored copies, 293 pictures) | 283/25 → 308/27 | |
| Memes | 11/0 → 11/0 | |

At 28 misreads on the simulated card, the original pair gave about 297 correct callsigns.
With `SURE_CHAR` unchanged at 0.7, the share of displayed reads with every
unmarked character correct went from 74.7% to 74.8%. On the Scottie S1
picture, confidence rose from 0.90 to 0.97 for "CQ SSTV" and from 0.56
to 0.62 for the bottom line, "RU3T", still below the 0.9 confidence
threshold. Detection remains the bottleneck for large lettering in heavy
noise. Next steps are to add audio planes to the detector and test
callsign priors and voting across images.

### The detector with audio, and box height (20 Dec 2026)

With `train_det --audio`, `textnet.det_input` stacks 24 planes
(`DET_IN_AUDIO`). R, G, B, and luma come first. `AudioPlanes.dense`
adds 12 `hi` planes (4 sub-windows per pixel for each of 3 channels)
and 6 `lo` planes. Two flags identify RGB and YCrCb modes.
`training/textnet/det_planes.py` aligns the audio planes from
`make_data --audio --keep` recordings with the saved pictures. Across
16,150 training pictures, the planes took about 1 MB per picture
compared with 9 MB for the full recording.

Fine-tuning the shipped detector with audio improved exact matches on
large synthetic text (21.4% → 25.6%) and increased confident callsign
reads on weak signals (83 → 94). On the simulated card, confident callsigns
went from 311 right / 28 wrong to 281 right / 35 wrong. Cell F1 for
the same model was 0.720 with audio and 0.717 without it.

Every retrained detector lost accuracy on the simulated card. Recognition depended
on box height even with labelled boxes. Adding 2 px above and below
each labelled box changed confident callsigns from 530 / 41 to 412 / 23.
The median ratio of box height to text height was 1.08 for the shipped
detector and 1.22 for the retrained detectors. On the 1,623 lines both
detectors found, the recognizer got 310 / 28 with the shipped detector's
boxes and 222 / 29 with the retrained detector's boxes.

During recognizer training, `jitter_crop` rounds half the boxes outward
to the 4-pixel detector grid. It adds one cell above or below the text
in 30% of those boxes. At detection time, `boxes_from_map(edge=...)`
can interpolate between cell centres to locate the top and bottom
where the map crosses `textnet.BOX_EDGE`. The default is `None`.

With both changes and `BOX_EDGE` set to 0.65, the audio detector gave
20.4% exact line matches on the simulated card compared with 18.9% for the shipped
detector. At 28 wrong callsigns, the correct counts were 316 and 311.
Nearby settings shifted the count by ±30. Reading each box again
2 px tighter and keeping the higher-confidence result worked no better
than lowering the confidence threshold.

### Callsign priors (20 Dec 2026)

The app passes all logbook callsigns to `read_text` as `likely_calls`.
It uses an open logbook or opens an existing file. Receiving an image
never creates a logbook. The `recent_calls` argument includes the
operator's callsign and stations heard during the session.

The app tracks the 50 most recently heard callsigns. A station qualifies
for `recent_calls` after two confident reads without help from a prior.
A call read twice on one picture counts once. A trusted station ID
qualifies immediately.

At line confidence ≥ `PRIOR_CONFIDENT` (0.6), a whole word matching
either list sets `TextRead.prior_match`. The app displays the match as
confident. As with a station ID, if the rest of the line is doubtful
and the call can be isolated, only the call appears.

Only `recent_calls` permits a single substitution. The character must
score below `SURE_CHAR` (0.7), and the line's CTC log likelihood may
drop by at most `PRIOR_MARGIN` (1 nat). In the neighbour test, allowing
logbook substitutions turned correct reads into errors and gave
290 right / 184 wrong. Exact matching gave 311 / 94.

The logbook tests counted confident callsigns on 316 recordings of one card.

| Logbook | Right | Wrong |
| --- | ---: | ---: |
| No priors | 311 | 28 |
| 2,000 random calls plus the 7 on the card | 614 | 28 |
| 2,000 random calls excluding the 7 on the card | 311 | 28 |
| All 1,365 one-character neighbours of the 7 calls | 311 | 94 |

With the 7 calls among 2,000 random calls, all matches supported by a
prior at line confidence 0.6 or higher were correct. Of these, 361
scored at least 0.6 but below 0.9.

For voting, each recording used only calls heard earlier in the shuffle.
With two reads required, the two orders gave 627 / 42 and 617 / 56.
With one read required, the same orders gave 633 / 61 and 624 / 69.
Repeating one card with 7 calls overstates the likely gain on a busy
band. The neighbour test gives a worst-case bound on errors for this
card. `training/textnet/prior_study.py` runs the logbook and voting tests.

### Reading while the picture comes in (20 Dec 2026)

With `rx_read_text` on, the live decoder's image is read again each time
1/16 of its rows (at least 8) have arrived since the last read, and only
when the previous read has finished. `read_partial_text` runs TextNet on
the first `rows` rows and drops lines whose bottom edge is within
`LIVE_MARGIN` rows of the cut (4 for a 256-row picture, scaled with
height), because those lines may be only partly painted. One read takes
0.2–0.6 s on a desktop CPU, depending on picture size.

Live reads use the picture as decoded, with no audio planes and no
station IDs, since both arrive after the picture. `likely_calls` and
`recent_calls` are passed as for the full read. Each read is keyed
`-_live_gen`, so a late answer for an earlier picture is dropped. The
live result is outlined on the preview and never fills the log form or
updates the recently heard list. When the picture completes, the live
result stays outlined until the full read (restored copy plus audio)
replaces it.

Card corpus, 316 recordings, confident callsigns right / wrong:

| Rows read | Cut picture | Whole picture, no audio |
| --- | ---: | ---: |
| Top quarter | 139 / 20 | 141 / 25 |
| Top half | 141 / 25 | 141 / 25 |
| Top three quarters | 262 / 30 | 301 / 30 |

The comparison scores the same lines in both columns, so the lines
above the cut read as well as on the whole picture. To choose the
margin, cuts were drawn through text lines (2,912 cuts on 728 lines).
A 4-row margin let 3 wrong calls through, and a 2-row margin let 10
through.

Simulated through the live decoder on 80 card recordings, correct
callsigns first appeared at a median of 56% of the way through the
picture (quartiles 25% and 59%). Over all live reads, 83 distinct
correct calls and 11 distinct wrong calls were shown at some point,
mostly 0/8/9 confusions such as KD9YTE for KD0YTE. The full read
replaces them. `training/textnet/live_study.py` runs the cut-picture
comparison.

### Stacked letters (20 Dec 2026)

A card can have `CQSSTV` along the left edge and a callsign along the
right. Each letter is upright, and reading order runs from top to bottom.
Sideways text is unsupported.

The finder (`textnet_stack.npz`, 0.4 MB) runs on a copy of the picture
scaled to 256 rows. It estimates a centre score and distances to all four
letter edges. Centres with scores of at least 0.4 qualify. A column
requires at least two vertically aligned letters of similar height. The
gap from one letter's bottom edge to the next letter's top edge can be
up to 1.2 times the upper letter's height.

For the primary reading, the letter crops form a horizontal strip in
reading order. The strip reader (`textnet_stackrec.npz`, 3 MB) is a copy
of the line reader fine-tuned on these strips. Columns have no visible
word breaks. Decoding excludes spaces, then the callsign grammar supplies
one space if the score improves. For example, `CQSSTV` becomes `CQ SSTV`
and `DEK3ABX` becomes `DE K3ABX`. A callsign such as `K3ABX` stays intact.

Station IDs, logbook entries, and recently heard calls provide the same
hints as for horizontal lines. Without confirmation from a station ID or
a likely call, a confident result requires agreement with a second reader
(`textnet_stackdown.npz`, 3 MB). Its input is the entire column rotated
a quarter turn anticlockwise, with the first letter on the left. A single
letter in place of a doubled one counts as agreement if the second reader
merges the pair, as in `KG5JJ` and `KG5J`. For other disagreements of equal
length after removing spaces, the display marks differing characters
with `?`.

A horizontal reading can come from part of a column. The merge drops a
line if a single column covers at least half the area of the line box.
On the preview, a click selects the nearest callsign by vertical position
in a column or horizontal position in a line.

During reception, the finder runs at full picture height with black rows
below the received area. To avoid displaying a callsign prefix as a full
call, the live preview waits for a gap of 1.5 letter pitches below the
column, enough to detect another letter. Columns that reach the bottom
edge appear when reception ends.

#### Validation

Training used 12,000 generated pictures passed through the HF channel
simulator, with another 1,000 for validation. Each picture had one or
two stacked items drawn from callsigns, `CQ SSTV`, `DE <call>`, `73`,
`QSL`, and `CQ DX`.

The reader comparison used the same 430 validation columns with exact
letter and column boxes. The strip preserves the upright shapes in the
line reader's training data. Reading a rotated column requires learning
sideways letter shapes from scratch.

| Reader and input | Correct | Confident and correct | Confident and wrong |
| --- | ---: | ---: | ---: |
| Line reader on strips | 163 | 35 | 0 |
| Fine-tuned reader on strips | 230 | 122 | 10 |
| Whole-column reader on rotated crops | 169 | 79 | 8 |

The two trained readers made different errors. With detection included,
the agreement check reduced confident errors on 400 validation pictures
containing 569 stacked items. Most errors without the check involved a
single incorrect letter or a missing first or last letter.

| Configuration | Confident and correct | Confident and wrong | Confident where no column existed |
| --- | ---: | ---: | ---: |
| Strip reader alone | 108 | 19 | 2 |
| With agreement check | 95 | 7 | 1 |

Centre thresholds of 0.2 and 0.3 increased detection counts but reduced
correct readings compared with 0.4. Extending either end of a column
with lower-scoring letters halved the number of correct readings.
Raising the minimum length from two letters to three had no effect.

On an on-air card, both the left column (`CQSSTV`) and the right column
(`KG5JJ`) produced confident readings. On 310 test-card recordings and
54 meme pictures without stacked letters, the set of confident readings
was unchanged and no additional text appeared in the app.

The finder added about 0.02 s per read on a desktop CPU. Each detected
column also requires a short additional read.

| Picture size | Without finder | With finder |
| --- | ---: | ---: |
| 320 × 256 | 0.06 s | 0.08 s |
| 800 × 616 | 0.26 s | 0.28 s |

#### Retraining

Generate separate training and validation sets with
`python -m training.textnet.make_data DIR --profile stacked`. Use
`--count` for the set size and distinct `--start` values for
non-overlapping seed ranges. Replace `TRAIN` and `VAL` with the two
directories and `LINE.pt` with the line reader checkpoint.

```sh
python -m training.textnet.train_stack --train TRAIN --val VAL --out textnet_stack.npz
python -m training.textnet.train_rec --stacked --audio --init LINE.pt \
    --train TRAIN --val VAL --out textnet_stackrec.npz --lr 5e-4 --epochs 15
python -m training.textnet.train_rec --vertical --audio --init LINE.pt \
    --train TRAIN --val VAL --out textnet_stackdown.npz --lr 5e-4 --epochs 30
```

## Re-reading lines in alternate boxes (21 Dec 2026)

On the K1LNF card, the original box included a blue shadow above the red
letters. The result was `HKF A4G`. A closer crop gave `K1LNF DE KG2H` with
a score of 0.96 before capping. The line appeared without any `?` marks but
fell below the threshold for automatic callsign entry in **Log QSO**.

For a low-confidence line with at least four non-space characters and a
box at least 12 pixels high, `read_box` compares ten reads in total.

- Start with the detected box.
- Trim 25% or 33% off either the top or the bottom for four more boxes.
- Extend each of these five boxes to the left and right by 30% of its
  height to include letters at the edges.

Keep the text and box with the highest score. Selecting the maximum over
several crops increases the chance of a high score for an incorrect call.
Overlapping crops often produce the same error, so requiring agreement
between two crops did not improve accuracy.

The table counts callsigns classified as confident on the simulated card.
The threshold for the original box was 0.90 in all four tests.

| Extra boxes | Threshold for extra boxes | Correct | Incorrect |
|---|---:|---:|---:|
| None | N/A | 311 | 28 |
| Trimmed and widened | 0.90 | 498 | 63 |
| Trimmed and widened | 0.95 | 405 | 39 |
| Trimmed and widened (previous default) | 0.97 | 371 | 32 |

On memes, the number of confident errors stayed at zero across the 15
confident callsign reads at the previous default threshold.

In this test, a replacement below 0.97 could still appear with `?` in place of
uncertain characters. Only confident lines qualify for automatic entry.

Each extra crop took about 16 ms. Reading a 320 × 256 card took about
0.18 s without the extra crops and about 1 s with them. During reception,
up to 16 live updates per picture use `read_text(..., reread=False)`.
The final read includes the extra crops.

## On-air test set and line edges (21 Dec 2026)

The finder places boxes on a 4-pixel grid. A box can include a drop
shadow or the sides of extruded letters. A callsign close to a report
such as `595` below it can fall in the same tall box. Reading both as
one line often produces garbled text.

**Line edges.** The finder selects the same text cells as before. For
each cell, `textnet_edges.npz` estimates the distances to the left, top,
right, and bottom edges of the line. The model shares the finder's
architecture and started with its weights except for a new output layer.
Training ran for 14 epochs on 17,839 generated pictures. The labels
enclose the letters alone, excluding shadows.

For each cell, the line height is the sum of the predicted distances
to the top and bottom in pixels, with a minimum of 4 pixels. Horizontal
or vertical neighbours connect if their predicted line centres differ
vertically by at most 0.3 times the smaller of the two heights
(`LINE_SPLIT`). Each box edge is the median of the predicted positions.
The top and bottom use all cells in the group. The left and right edges
use cells near the respective ends.

Mean absolute edge errors on generated validation pictures are fractions
of the labelled line height.

| Edge | Finder alone | With edge model |
|---|---:|---:|
| Left | 0.49 | 0.37 |
| Top | 0.11 | 0.06 |
| Right | 0.42 | 0.34 |
| Bottom | 0.13 | 0.08 |

**Line readers.** Both readers received 10 epochs of fine-tuning on
71,986 generated lines. With `train_rec --box-errors`, three in four
training boxes included offsets sampled from measured errors in the
refined boxes. The confidence threshold for the first crop (`CONFIDENT`)
rose from 0.90 to 0.92. For alternate crops (`REREAD_CONFIDENT`) it rose
from 0.97 to 0.98.

**On-air evaluation.** Decoding 387 recordings from 16–21 Dec 2026 with
the same search as **Decode Audio** produced 316 pictures. Manual
transcription covered 489 lines in 187 pictures, with approximate boxes.
Only the 414 lines marked certain counted towards the line scores.
The set stayed local and was never committed or used for training.

The split groups pictures by estimated sending station, using the picture
key when no callsign is available. Tuning used `dev`. The final settings
were scored once on `test`. The previous reader's misses on both halves
were read through before the edge model was designed, so `test` is held
out from tuning but was not unseen.

| Split | Pictures | Scored lines | Callsigns |
|---|---:|---:|---:|
| dev | 62 | 124 | 55 |
| test | 125 | 290 | 140 |

To score the test split and list the causes of missed lines, run

```
python -m training.textnet.onair_set score --split test --causes
```

For each labelled line, combine readings that cover at least 30% of its
box in left-to-right order. The line counts as correct if the combined
text contains the transcription after normalization and removal of
spaces. Count each callsign once per picture. A match with a certain
label counts as correct. A callsign absent from all labels counts as wrong.

The arrows show the change from the previous settings and models
to the new ones. Both callsign columns count confident readings only.

| Split | Lines read | Correct callsigns | Wrong callsigns |
|---|---:|---:|---:|
| test | 177 → 200 of 290 | 76 → 80 of 140 | 3 → 2 |
| dev | 68 → 78 of 124 | 19 → 20 of 55 | 0 → 0 |

Of the 90 missed test lines, 41 were misread, 19 went undetected, and
13 had a box that cut off part of the line. Another 9 read correctly
only in the hand-labelled box, and 8 remained merged with another line.
Both wrong confident callsigns lost the first letter of a stacked column.
`VE2JCW` became `E2JCW`, and `KS4OT` became `S4OT`.

**Simulated card and on-air memes.** On the simulated card, confident
callsigns changed from 371 correct and 32 wrong to 396 correct and 33
wrong. The table compares the new boxes with both pairs of readers.
Thresholds are for the first crop and alternate crops, respectively.

| Readers with new boxes | Thresholds | Correct | Wrong |
|---|---|---:|---:|
| New, shipped settings | 0.92 / 0.98 | 396 | 33 |
| New, previous thresholds | 0.90 / 0.97 | 464 | 54 |
| Previous readers | 0.92 / 0.97 | 316 | 30 |

The new boxes and fine-tuned readers ship together. On the on-air memes,
correct confident callsigns fell from 15 to 13, with no wrong confident
callsigns in either run.

A pass at quarter scale for very large letters left the scores unchanged.
Lowering the finder threshold to 0.3 or 0.4 reduced the number of
confident readings. Neither change shipped.

**Speed and memory.** The edge model adds about 0.05 s per read on a
desktop CPU. Before the edge model, the cache held four of the six text
models, so each read reloaded some weights from disk. All models now
stay in memory after loading.

## Varied text and reading from audio alone (24 Dec 2026)

Training for the finder, the line-edge model, and both readers included
29,960 new generated pictures. The `varied` set (11,960 pictures) covered
more fonts and sizes, warped and outlined lettering, and a wider range of
brightness levels (`training/datagen/wordart.py`). The `onair` set (18,000
pictures) followed layouts common in received SSTV pictures
(`training/datagen/templates.py`). Training included examples with the
picture planes or the audio planes blanked so each model could work with
either input alone.

On the on-air dev split, the new models read 85 of 124 lines with both
inputs and 84 with audio alone. The previous models read 78 with both
inputs and none with audio alone because the finder required the picture.
In the audio-only run, the picture planes were blanked. The decoder still
tracked sync to locate each scan line before extracting the audio planes.
This test did not measure text detection in unsynchronised audio.

### Line confidence

At the previous score threshold of 0.92, the new readers correctly
identified 15 of 55 callsigns on dev with confidence and misread 2.
The previous readers got 20 right and none wrong. At 0.84, the new
readers produced 33 correct and 7 incorrect confident callsigns when
counting readings with at least four non-space characters.

Noise can change one letter into another in the picture. The same
substitution rarely occurs in the audio-only reading. To estimate the
probability that the whole line is correct, `line_probability` uses a
logistic model with the original score and line length. For each extra
read, it also uses the similarity to the original text, an exact match
indicator, and the extra score if the texts agree.

The fit used 2,435 generated validation lines and excluded both on-air
pictures and the simulated card. After changing the readers, refit
`LINE_WEIGHTS` with `training/textnet/fit_confidence.py`.

### Results

Each pair gives the previous and new counts, in that order. Only the
callsign columns require confidence. The card line count requires an
exact match.

| Set | Pictures | Lines read | Correct callsigns | Wrong callsigns |
|---|---:|---:|---:|---:|
| On-air test | 125 | 200 → 228 of 290 | 80 → 97 of 140 | 2 → 3 |
| On-air dev | 62 | 78 → 85 of 124 | 20 → 24 of 55 | 0 → 1 |
| Simulated card with audio | 310 | 804 → 901 of 3,720 | 398 → 445 | 34 → 30 |

Tuning excluded the test split. Scoring ran once on that split for this
change and once for the previous models (see "On-air evaluation").

For a comparison without audio, `training/textnet/offair_ids.py` checks
for the sender's callsign in pictures from a public receive archive.
The sender's digital ID supplies the reference callsign. Of 77 pictures,
the previous models found the call in 41 and the new models in 43.
Confident matches rose from 28 to 29. The sender may have left the call
out of the picture, so these counts only support a comparison between
models.

On a desktop CPU, the two extra reads added about 0.05 s per picture.
Total reading time averaged 0.81 s per picture over 12 pictures.

All scores in this section use pictures from the earlier clean-up.
They exclude the new power weighting described in
[Decoder algorithm](decoder-algorithm.md).

## Phases

0. Bench harness: a corpus variant with a callsign overlay, OCR metrics,
   baseline numbers. Copy the on-air WAVs to the data directory, build
   `pairs.json`, register meme_sources, label its captions, and run the
   timing oracle and noise-bank extraction. Build the
   generator (content, text, encode, randomized channel, decode, labels) and
   measure its throughput. A training venv in the worktree (torch + cu12).
1. Classical stages 1–5. Score them; they may be enough to ship alone.
2. NumPy runtime, export, parity tests. Done.
3. LineNet: data generator, training, wired into `restore_image` and
   `deep_search`. Done (timing head); Δf, quality and denoise strength
   are still to use.
4. TextNet: detector, recognizer, grammar beam search. Done; the critic
   was tried and is not used (see "Phase 4 results").
4.5. Station IDs: FSK and CW ID decoding, trust, the RX log form, the
   CLI, and TextNet's ID prior. Done.
5. GUI/CLI: a setting toggle, the text overlay, recognized calls in the RX
   log. Done.
