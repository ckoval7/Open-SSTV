# ML-assisted receive: design

To change line timing, start with [LineNet](#linenet). To change which text appears on a
picture, trace a box through [TextNet](#textnet) and [confidence and
display](#confidence-and-display). The [retraining instructions](#retraining) cover data
generation through evaluation.

The last complete experiment notebook is in Git at `92496c6:docs/ml-assist-design.md`.

## Ground rules

- Keep pixel reconstruction in the decoder. LineNet adjusts scan timing.
  TextNet returns strings, scores, and coordinates for overlays. Neither
  model supplies pixel values for the received image.
- Keep inference local. The app uses NumPy for inference and loads packaged weights.
  PyTorch and the channel simulator are training dependencies.
- Measure the signal processing baseline on the same recordings as the
  model. Keep the fixed hfchannel corpus out of training. Include fading,
  drift, interference, and impulsive noise in comparisons.
- Report wrong confident callsigns alongside correct ones. A change that
  recovers more lines can also produce more wrong logbook suggestions.

## Pictures and audio

The receiver tracks sync pulses and estimates scan starts before either model runs. A scan
start is a sample index. The mode determines the time offset and duration of each colour or
luma scan within a line.

### Display and recognition

| Entry point | Displayed or saved image | Text input |
|---|---|---|
| Live reception in progress | Live pixels | Received rows only |
| Completed live reception | Same live pixels | Aligned copy from retained audio when available |
| **Decode Audio**, including file drops | Live pixel decoder | Smooth copy and audio planes when available |
| `open-sstv-decode --deep` | Live pixel decoder | With `--read-text`, smooth copy and audio planes when available |

To refine line starts with LineNet, enable **Steer line timing in Decode Audio** or
add `--steer` to `--deep`. Both options are off by default.

For recordings, `deep_search` returns the live pixels in `DeepImage.image`. Missing rows
are black. When text recognition is enabled and the model needs audio, the app and CLI
pass `audio_planes=True`. The decoder computes audio features and a smoother copy
(`DeepImage.text_rgb`) on the same line grid. `attach_reading` stores both in PIL
metadata for the text worker. The smoother copy is never displayed or saved.

After live reception, `restored_copy` searches the retained audio for a VIS header,
retrying with weak-signal detection if needed. It refines the line grid and calls
`restore_image` with `steer=True` regardless of the file decoding settings.

Two decodes can differ in position. `best_shift` searches up to 16 rows and 4 columns in
either direction for the highest luma correlation. The widths must match and the correlation
must exceed 0.5. The worker adds the resulting offsets to the text boxes and clips them to
the live image. If restoration or registration fails, it reads the original image.

### Scan processing

`read_scans` estimates SNR from sync pulses. It demodulates at the live cutoff, takes median
samples for optional timing correction, then reads the scans at the selected times. At low
local SNR the pixel estimate uses the angle of the sum of complex phase steps. At high SNR
it uses the median frequency in the central 60% of the pixel. The estimates blend between 12
and 20 dB.

For RGB images with at least 64 lines, `read_scans` estimates colour offsets from
vertical edges. To prepare the text copy, `smooth_picture` repairs damaged RGB scans
and applies non-local means smoothing. See [Image restoration](decoder-algorithm.md#image-restoration)
for details on sampling and noise estimation.

## LineNet

On a multipath signal, the first sync arrival and the strongest path during the picture scan
can differ. A shift in the dominant path between lines can displace part of the picture
horizontally.

### Inputs per tracked line

| Input | Shape | Contents |
|---|---|---|
| Audio | 4 × 256 | Frequency and log envelope around both sync edges |
| Row | 4 × 128 | Resampled scan values before smoothing |
| Scalars | 6 | Three family indicators, sync duration, luma pixel duration, and SNR |

The audio windows start 6 ms before each edge and use a 12 kHz sampling grid. The log
envelope is relative to the image median across the windows. The row channels depend on the
scan layout.

- RGB modes use red, green, blue, and luma.
- PD uses the two luma rows and shared chroma in scan order, Y0, Cr, Cb, Y1.
- Robot 36 uses Y, the current chroma scan, a constant 128, and Y again.

### Prediction and timing labels

Three 1-D convolutions encode the audio and two encode the row. A linear layer mixes both
encodings with the scalars. Four residual convolutions across lines use dilations of 1, 2,
4, and 8. This gives each prediction context from up to 61 lines.

Each model predicts 97 offset logits from −3 to +9 ms in 0.125 ms steps. The auxiliary
quality target is `log(1 + RMSE)` for luma at the reference timing. Only the offset changes
the decode.

Both training labels measure the dominant path's arrival relative to the tracked start. The
difference is the interval over which power is measured.

| Weights | Generator field | Reference |
|---|---|---|
| `linenet_sync.npz` | `line_starts_dominant` | Strongest path at sync |
| `linenet.npz` | `line_starts_dominant_line` | Strongest path over the line |

`steer` averages the two probability distributions. `decode_dt` finds the peak and computes
a weighted mean within two bins on either side. A mean over all bins could place the start
between two distinct arrivals. Corrections below 0.1 ms in magnitude become zero to preserve
clean timing. `_steer_starts` converts milliseconds back to samples. If no weights load, the
tracker supplies the starts.

## TextNet

### Image and audio inputs

The image channels are R, G, B, and luma. `AudioPlanes` uses the scan starts and offsets
from `ScanReads` to align the following measurements with each pixel in R, G, B or Y, Cr, Cb
order.

| Array | Contents |
|---|---|
| `hi` | Mean tone in each quarter of the pixel window, four columns per pixel |
| `lo` | Within-pixel tone spread and relative signal level for each scan |

For PD and Robot 36, chroma rows repeat to match the displayed height. The finder and edge
model take 24 channels. These include the four image channels, 12 quarter-pixel values, six
spread and level values, and two flags for the scan family. The readers resize the three
high-resolution planes directly to crop width, giving 15 channels in total.

Without audio, `fit_crop` pads the extra channels with zeros. Training also includes samples
with the image channels blanked. This permits a second reading from audio alone once sync
and scan timing are available.

### Finding lines

The finder and edge model are fully convolutional networks with a four-pixel grid and
dilated residual layers. The finder produces a text probability for each cell. The edge
model predicts distances from the cell centre to the four sides of the lettering. Training
boxes exclude shadows.

`lines_from_maps` selects cells above 0.5. Horizontally or vertically adjacent cells connect
when their predicted vertical centres differ by at most 0.3 times the smaller predicted
height. This separates a callsign and a report even when the text regions touch. A group
needs three cells.

`refine_box` takes median edge positions across the group. Only cells near each end
contribute to the corresponding left or right edge. If either dimension shrinks below 35% of
the initial size, the initial box remains. Nearby words can merge into a single line.

For images at least 64 pixels in both dimensions, `detect_boxes` repeats detection at half
scale with 2 × 2 pixel averages and matching audio planes. Large letters then fit into a
smaller part of the network's field of view. After rescaling, a new box must be at least 24
rows high and overlap each accepted box by at most 30% of the smaller box’s area.

### Reading a line

`crop_line` adds a margin of a quarter of the line height and resizes the crop to 32 rows.
The width rounds to a multiple of four and caps at 1,024 pixels. Audio and picture crops
cover the same region.

Each reader uses six convolutions with pooling to reduce the height to one row. Residual
sequence convolutions with dilations 1, 2, and 4 then combine neighbouring columns. The
output has one distribution per four crop pixels over `CHARSET` and the CTC blank.

`read_logits` averages the probabilities from `textnet_rec.npz` and `textnet_rec2.npz`
before taking logarithms. A CTC prefix beam search keeps up to 12 candidates by default.
`rerank` adds a grammar score from `core/callsign.py` to rank them. The raw score for the
selected line is `exp(log_likelihood / length)` without the grammar bonus.

### Alternate crops

A shadow can extend a box too far down, or a narrow box can omit an end letter. On a
complete picture, `read_box` retries a doubtful line if it has at least four non-space
characters and the box is at least 12 rows high.

The alternatives trim 25% or 33% from either the top or bottom. Each trimmed box and the
original also get a wider version with 30% of its height added on each side, subject to
image bounds.

The highest raw score wins. A replacement in the range `0.90 <= score < 0.98` gets a score
of `0.99 * CONFIDENT` before line calibration. The final confidence decision can still
depend on audio agreement or a callsign match.

## Station IDs

`find_station_ids` checks up to 20 seconds after a picture, subject to the end of the
recording and any earlier search limit. It searches for FSK first, then CW after the last
FSK ID. Deep search excludes detected ID intervals from further picture searches.

- FSK uses 22 ms bits at 1900 and 2100 Hz. The parser checks framing,
  allowed characters, and a six-bit XOR checksum. A trusted frame has at
  most one weak bit.
- CW decoding fits a grid of Morse units. Trust requires a callsign and
  only callsigns or recognized ID words in the message. For each call,
  mark steadiness must reach 0.8 and key-up leakage must stay at or below
  0.25. A deep fade can erase a mark and change the decoded word.

The gallery gives a trusted ID precedence over a sender inferred from text. Both trusted and
unconfirmed ID calls can guide text recognition. The CLI marks untrusted IDs as unconfirmed.

In 840 simulated trials the trusted correct rates were 65% for FSK and 11.7% for CW. There
was one wrong trusted FSK ID and no wrong trusted CW IDs. Trials without an ID produced no
trusted IDs. Across 200 on-air recordings, 15 of 166 decoded pictures had trusted IDs from
11 stations.

### Callsign priors

`apply_ids` checks whole words against the station IDs first. A replacement can differ by up
to two edits and one character in length. The line's CTC log likelihood may fall by at most
4 nats. An exact match needs no edit.

Without an ID match, `apply_priors` considers two lists from the app.

- `likely_calls` contains calls from an existing logbook. Only exact
  matches qualify.
- `recent_calls` includes the operator's call and qualifying calls among
  the 50 most recently heard. A trusted ID qualifies immediately.
  Otherwise a call needs two sightings. Confident calls without a prior
  match count once per completed picture.

A recent call can replace one character whose score is below 0.7 if the line loses at most 1
nat. Both lists require a resulting score of at least 0.6. When the surrounding text scores
below 0.90, `read_line` tries to isolate the matched call and return only that crop.

In a test with 316 recordings of the same card, adding its seven calls to 2,000 random
logbook entries raised correct confident calls from 311 to 614 with 28 errors in both runs.
A log containing all one-character neighbours instead produced 94 errors. Repeated
transmissions of a single card exaggerate the benefit of prior matches.

## Confidence and display

### Whole lines

`TextRead.confident` accepts a station ID or prior match. Other lines need at least four
non-space characters. With no calibrated probability, the raw score must reach 0.90.

For horizontal lines with audio, a score of at least 0.5, enough characters, and no call
match, `read_text` computes `TextRead.right`. This is the estimated probability that the
entire line is correct. The threshold is 0.90.

`line_evidence` repeats the crop with the picture channels blanked and again with the audio
channels and flags blanked. The logistic fit uses the original score in log odds, normalized
length capped at 12 characters, and an intercept. Each extra reading contributes three
features.

- Similarity based on edit distance after normalization and space removal.
- An indicator for identical normalized strings.
- The extra reading's log odds on an exact match, zero otherwise.

A substitution in the picture can disappear in the audio-only reading. These checks affect
confidence without changing the chosen string. The CLI prints `TextRead.confidence`, which
can differ from `right`.

### Unsure characters

`char_confidence` aligns the string to the CTC columns. For each non-space character it
compares the line likelihood with deletion and up to four likely substitutions. A peak of at
least 0.99 supplies the score directly. Spaces score 1.

Confident lines appear in full. On other lines, a score below 0.7 replaces the character
with `?` for display. At least four non-space characters and 60% of all non-space characters
must reach 0.7 for the line to appear.

`PictureText.sender_call` uses confident readings. It looks for a call after `DE` or a
single other station's call. Partial live results do not update the log form.

### Stacked letters

`stacked.py` handles upright letters arranged from top to bottom. The finder scales the
image to 256 rows and predicts centre scores and four edge distances per cell. Peaks at the
0.4 threshold supply letter boxes. A column needs at least two letters.

The strip reader arranges the upright letter crops horizontally and decodes them without
spaces. A grammar check can insert a space for display. The second reader takes a rotated
crop of the entire column. Both operate on the picture alone.

Unless a station ID or prior confirms the call, the two readings must agree for a confident
result. The whole-column reading may omit one copy of a doubled letter. Other disagreements
lower the score and mark doubtful characters. Horizontal readings with at least half their
area inside a detected column are suppressed.

On 400 validation pictures with 569 stacked items, agreement reduced wrong confident reads
from 19 to 7 and correct confident reads from 108 to 95. Confident detections where no
column existed fell from two to one.

### Reading during reception

The main window requests another read after at least one sixteenth of the picture or eight
new rows, whichever is larger. It skips the request if a live read is in progress. A picture
identifier prevents late results from appearing on the next picture.

`read_partial_text` crops horizontal detection to received rows and skips alternate crops.
It excludes boxes near the newest row using a margin of four rows at height 256, scaled up
for taller pictures. The worker can use logbook and recent calls. Audio planes and station
IDs arrive with the final processing.

For stacked text, unseen rows are black so the finder retains the scale of the complete
image. A column needs another 1.5 letter pitches of clearance before the margin or the end
of the image. The completed read replaces the interim overlays.

In a live decode simulation of 80 card recordings, the median first correct callsign
appeared 56% of the way through reception. Across all updates, 83 distinct correct and 11
distinct wrong calls appeared.

## Training data

`training/datagen/sample.py` generates a transmission from a seed. Backgrounds include
procedural images, photos, and crops of original pictures from `meme_sources`. Originals can
contain unlabelled text. The generator records the clean RGB picture, added strings and
boxes, received audio, line timings, and channel parameters.

The default mix favours Robot 36, Martin M1/M2, and Scottie S1/S2. It also includes Scottie
DX and PD modes. The hfchannel encoder handles 85% of draws and includes clock skew. The
remaining draws use the Open-SSTV encoder. Sender faults can drop, repeat, or silence
samples.

Generation and channel simulation run at 16 kHz. Output audio and timing labels use 48 kHz.
Clean timing is mapped through edits, padding, and receiver delay. The default SNR draw uses
−6 to 22 dB for 85% of examples and 22 to 35 dB otherwise. Channel variation includes
multipath, flutter, fading, impulsive noise, interference, tuning error, and drift.

### Text profiles

Omit `--profile` for the ordinary mix. The other choices are defined in `PROFILES`.

| Profile | Content and channel |
|---|---|
| `rgb_weak` | Martin M1/M2 and Scottie S1/S2 at −8 to 6 dB |
| `big_text` | One to three large lines at −10 to 2 dB, including Robot 36 and PD 90/120 |
| `stacked` | One or two columns of upright letters alongside ordinary lines |
| `varied` | Warped or outlined letters, touching lines, varied fonts and brightness |
| `onair` | Generated layouts based on common received cards |

The finder, edge model, and horizontal readers trained with 11,960 additional `varied`
pictures and 18,000 `onair` pictures. The stacked models used 12,000 training and 1,000
validation pictures.

### Hold-outs

- Keep generated validation seeds separate. The recorded `rgb_weak`
  hold-out spans 60019000–60019999 and `big_text` spans 61019000–61019999.
- Reserve the fixed hfchannel corpus, simulated callsign card, registered
  meme recordings, and `onair_compare/` for evaluation. Background source
  pictures and recordings of their transmissions serve different purposes.
- Keep manually labelled on-air pictures out of training and calibration.
  `onair_set.split_of` groups pictures by estimated sender, using the
  last call on the lowest line containing a call. Without a call, it
  groups by picture key. Tune on `dev` and report on `test`.
- The test split was held out of tuning. Earlier error analysis included
  misses from both splits before work on line edges.

## Measurements

### Timing

The recorded LineNet run used 12,205 training transmissions and 767 usable validation
examples. The fraction of lines within 0.25 ms of the dominant path rose from 72% with
tracking alone to 92% with LineNet.

The table compares PSNR for the smoother text copy with and without steering on paired decodes.
Positive values favour steering.

| Track | Pairs | Mean change | Worst change |
|---|---:|---:|---:|
| hfchannel | 316 | +0.74 dB | −0.60 dB |
| Callsign card | 316 | +0.47 dB | −0.74 dB |
| On air | 12 | 0.00 dB | −0.42 dB |

The largest preset gain was 2.52 dB on `ccir_poor`. On `ccir_flutter` the mean fell by 0.20
dB. The small on-air sample had little multipath.

### Text

On air, only certain labels count toward line accuracy. For each label, `onair_set` combines
all readings covering at least 30% of its box in left-to-right order. The normalized result
must contain the transcription after removing spaces. A callsign counts once per picture. A
correct call needs a certain label. A wrong call is absent from all labels.

The card evaluator selects the reading with the highest intersection over union, requiring
at least 0.3. It compares the full normalized string with the label. Line counts include
doubtful readings in both evaluations.

| Set | Pictures | Correct lines | Correct confident calls | Wrong confident calls |
|---|---:|---:|---:|---:|
| On-air test | 125 | 233 of 290 | 99 of 140 | 3 |
| On-air dev | 62 | 85 of 124 | 24 of 55 | 1 |
| Simulated card with audio | 310 | 896 of 3,720 | 445 | 30 |

The test counts and card line total come from the latest comparisons below. The dev results
and card callsign counts come from the recorded evaluation before per-pixel power weighting.
The runs are separate. `eval_real.summarize` thresholds the raw score for matched lines,
while `onair_set` uses `TextRead.confident`. Keep the evaluator and decoded inputs fixed
when comparing candidates.

On dev, blanking the picture channels gave 84 of 124 lines with audio alone. This test still
required synchronization. On 77 archived pictures without audio, 43 readings included the
sender's digital ID callsign and 29 matched confidently. A sender can omit the call from the
picture.

On a desktop CPU the two confidence checks added about 0.05 s per picture. The mean total
over 12 pictures was 0.81 s.

### Tried and not kept

| Idea | Result |
|---|---|
| Restore the displayed image with a wider lowpass cutoff and up to half the grain added back | Thin strokes had more contrast than in the smoother text copy, and PSNR exceeded that of live reception. The result retained less grain than live reception. All displayed and saved images use the live pixel decoder. |
| Retrain finder, edges, and both readers on about 45,000 sharp, live-style pictures with a wider audio lowpass | Both read 233 of 290 on-air lines. Sharp training gave 85 correct and 4 wrong confident calls, against 99 and 3 with smooth training. |
| Combine votes from earlier and current readers | Card exact matches rose from 896 to 952. On-air matches fell from 233 to 227, with 94 correct and 4 wrong confident calls. |
| Separate `text_regions` map | No model consumed it. Removed. |
| Text critic to select one of two decodes | Excluded from decode selection. |
| Wider demodulation than live reception plus stronger smoothing | Excluded from the recognition path. |
| Fit boxes to a contour of the finder probabilities | Edge regression reduced boundary errors. |
| Align rows by image gradients | PSNR fell 0.07 dB. |
| Taller smoothing windows inside text | No PSNR gain. |
| Gate timing changes on confidence | Lost about as many good corrections as bad ones. |
| Median filter across timing offsets | Worse on multipath. |
| Quarter-scale detection | Scores unchanged. |
| Finder thresholds of 0.3 or 0.4 | Fewer confident reads. |
| Extend stacked columns with weak detections | Correct reads halved. |
| Permit substitutions from the entire log | Neighbour test errors rose from 94 to 184. |
| Trust FSK by checksum alone | 15 wrong IDs passed. |

## Retraining

Run these commands from the repository root in an environment with Open-SSTV, hfchannel,
and PyTorch. The finder and reader trainers require CUDA. The example seeds, data mix,
and dropout settings illustrate a fresh run. The recorded results lack the full training
configuration needed to reproduce the packaged weights exactly.

`OPEN_SSTV_DATA` defaults to `~/sstv-data`. Its subdirectories include `onair`,
`meme_sources`, `photos`, and `derived`. `OPEN_SSTV_PHOTOS` can override the photo
directory. Keep the source images and generator fixed between feature extraction and
relabelling.

### Train the timing models

1. Generate training and validation examples. Check the kept counts.
   Missing VIS or timing labels can reduce the totals.

   ```sh
   python -m training.linenet.make_data line_train --start 20000000 --count 20000
   python -m training.linenet.make_data line_val --start 0 --count 1000
   ```

2. Train the sync model first. Check the validation errors and the
   PyTorch-to-NumPy parity result after export.

   ```sh
   python -m training.linenet.train --train line_train --val line_val --out linenet_sync.npz
   ```

3. Relabel both directories in place. This saves the original `dt` as
   `dt_sync` and replaces `dt` with the line target. Check that every
   example has `dt_sync` before continuing. A mismatch with regenerated
   sync labels can leave an example unchanged.

   ```sh
   python -m training.linenet.make_data line_train --relabel
   python -m training.linenet.make_data line_val --relabel
   ```

4. Train the line model. The trainer selects the epoch with the lowest
   validation mean absolute timing error.

   ```sh
   python -m training.linenet.train --train line_train --val line_val --out linenet.npz
   ```

### Train the text models

1. Generate each split in a separate directory. This example uses the
   weak RGB profile. Repeat for other profiles with disjoint seed ranges.
   For the default mix, omit `--profile`. Use full search for validation.

   ```sh
   python -m training.textnet.make_data weak --profile rgb_weak --fast --audio --planes \
       --start 60000000 --count 19000
   python -m training.textnet.make_data weak_val --profile rgb_weak --audio --planes \
       --start 60019000 --count 1000
   ```

   Each seed gets JSON metadata. Aligned decodes also get a PNG.
   Check for `.aud.npz` crops and `.det.npz` whole-picture planes on
   examples with audio and correlation of at least 0.4. Existing JSON
   files cause a seed to be skipped, even if plane files are missing.

2. Train the finder. Set `TRAIN` and `VAL` to comma-separated directories
   for the mixed sets. Set `DROP` to the fraction of audio examples to
   train without picture channels. The example uses 0.2 as a starting
   value, matching the default audio dropout rate. Check precision and
   recall with each input disabled.

   ```sh
   TRAIN=weak
   VAL=weak_val
   DROP=0.2
   python -m training.textnet.train_det --train "$TRAIN" --val "$VAL" --audio \
       --drop-picture "$DROP" --out textnet_det.npz
   ```

3. Initialize the edge model from that finder. Check the refined errors
   and keep `textnet_edges_errors.npy` for crop augmentation.

   ```sh
   python -m training.textnet.train_edges --train "$TRAIN" --val "$VAL" --audio \
       --drop-picture "$DROP" --init textnet_det.npz --out textnet_edges.npz
   ```

4. Train two readers with different seeds. Each run exports the checkpoint with the
   lowest validation character error rate as `.pt` and `.npz`.
   Use the PyTorch checkpoint for further training.

   ```sh
   python -m training.textnet.train_rec --train "$TRAIN" --val "$VAL" --audio --seed 0 \
       --drop-picture "$DROP" --box-errors textnet_edges_errors.npy --out textnet_rec.npz
   python -m training.textnet.train_rec --train "$TRAIN" --val "$VAL" --audio --seed 1 \
       --drop-picture "$DROP" --box-errors textnet_edges_errors.npy --out textnet_rec2.npz
   ```

5. Train the stacked models on separate `stack` and `stack_val` directories
   generated with `--profile stacked`. The column readers start from
   a horizontal checkpoint. Keep `--audio` for compatible input dimensions.

   ```sh
   python -m training.textnet.make_data stack --profile stacked --fast --start 40000000 --count 12000
   python -m training.textnet.make_data stack_val --profile stacked --start 20000 --count 1000
   python -m training.textnet.train_stack --train stack --val stack_val --out textnet_stack.npz
   python -m training.textnet.train_rec --stacked --audio --init textnet_rec.pt \
       --train stack --val stack_val --out textnet_stackrec.npz --lr 5e-4 --epochs 15
   python -m training.textnet.train_rec --vertical --audio --init textnet_rec.pt \
       --train stack --val stack_val --out textnet_stackdown.npz --lr 5e-4 --epochs 30
   ```

6. In an evaluation checkout, place the candidate exports in
   `src/open_sstv/ml/weights/` under the filenames above. Start a fresh
   process to avoid cached weights. The confidence fit loads the package
   models. Pass generated validation directories as separate arguments.

   ```sh
   python -m training.textnet.fit_confidence weak_val --errors textnet_edges_errors.npy
   ```

   Use the printed `LINE_WEIGHTS` in `ml/textnet.py` with the corresponding
   readers. The recorded fit used 2,435 generated validation lines.

### Evaluation commands

1. Set `HF_CORPUS` to the fixed corpus directory containing `manifest.json`.
   Generate the simulated card corpus and compare PSNR by preset.
   In `training/bench.py`, `deep_restore` and `deep_steer` score the smoother text
   copy when available and fall back to `DeepImage.image`. `deep_steer` also
   enables LineNet timing correction.

   ```sh
   python -m training.bench make-text-corpus
   python -m training.bench run --tracks corpus,text --variants live,deep,deep_restore,deep_steer
   python -m training.eval_station_ids --trials 8
   ```

2. Decode the card recordings with audio. Scoring also requires the
   labelled meme images and `derived/text_labels.json`.

   ```sh
   python -m training.textnet.eval_real decode --audio
   python -m training.textnet.eval_real score --cpu
   ```

3. Decode the on-air WAVs. Keep manual `labels.json` beside `index.json`
   in `derived/onair_text/`. Both evaluators reuse cached decodes.
   Use fresh caches when testing decoder changes.

   ```sh
   python -m training.textnet.onair_set decode
   python -m training.textnet.onair_set score --split dev --causes
   ```

4. After selecting the models and thresholds, score the test split.
   Inspect the counts of missed, clipped, merged, and misread lines.

   ```sh
   python -m training.textnet.onair_set score --split test --causes
   ```

## File layout

| Path | Responsibility |
|---|---|
| `src/open_sstv/core/` | `deep_search.py`, `restore.py`, `callsign.py`, `station_id.py`, `fskid.py`, and `cwid.py` |
| `src/open_sstv/ml/` | `linenet.py`, `textnet.py`, `stacked.py`, `audio_planes.py`, and `text_reading.py` |
| `src/open_sstv/ml/runtime.py` | NumPy operators and versioned weight loading from `weights/` |
| `training/datagen/` | Channel draws, backgrounds, lettering, and templates |
| `training/linenet/` | Timing examples, model definition, training, and export |
| `training/textnet/` | Data preparation, model definitions, training, calibration, and scoring |
| `training/bench.py` | Paired image comparisons and simulated card generation |
| `training/eval_station_ids.py` | Station ID trials with and without transmitted IDs |
