# What the fly sees in health gathering (2026-12-09)

Doom plan step 2. Can the fly see medkits at 32 × 32, and does medkit side reach the descending neurons?

## Setup

```powershell
cd python
uv run python doom/look.py --frames 3000 --out ../results/doom
cd ..
.\target\release\flyplay decode --frames results/doom/frames_squash.bin --gain 1,4,16
.\target\release\flyplay decode --frames results/doom/frames_squash.bin --gain 1,4 --graph data/random-1.bin
```

`look.py` plays 3,000 decisions of health gathering (160×120 grey, frame skip 4, random moves with forward twice as likely as each turn) and finds medkits with ViZDoom's labels buffer. It tries two ways to make the 32×32 eye image:

- **crop:** the centre 120×120 square, which cuts off the sides of the view;
- **squash:** the whole frame, stretched to square.

Frames with a medkit clearly left or right of centre are written as labelled 32×32 frames for `flyplay decode --frames`.

## Medkits survive the shrink

On the full frame a medkit is on screen in 33% of frames. Medkits average grey 134 against 52 for everything else (0–255).

| Eye image | Medkit visible | Lost vs full frame | Medkit size (eye px, median) | Contrast | Labelled frames |
| --- | --- | --- | --- | --- | --- |
| crop | 29% | 12% | 9.7 | 4.1× | 803 |
| squash | 33% | 1% | 8.6 | 3.8× | 906 |

Medkits are among the brightest things in view, about 4× the rest of the image, and cover about 9 of the 1,024 eye pixels. Near ones are large blobs; far ones are one or two pixels on the horizon line. Cropping loses one medkit sighting in eight off the sides; squashing loses almost none at little cost in contrast.

**Decision:** use squash. It keeps the whole field of view, as a fly's wide eyes would, and no brightening from labels is needed.

## Decoding: medkit side is there, but wiring doesn't help

Ridge decoders, 60/20/20 split, 10 ticks per image on a fresh brain, scored on held-out frames. Chance is 50%.

| Graph | Eye image | Gain | Active | Raw pixels | All 1,305 DNs | 4 steering | L−R rule |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FlyWire | squash | 1 | 30% | 85.2% | 85.2% | 61.5% | 43.5% |
| FlyWire | squash | 4 | 54% | | 78.0% | 54.4% | 44.2% |
| FlyWire | squash | 16 | 53% | | 75.8% | 59.3% | 43.7% |
| Random | squash | 1 | 16% | 85.2% | 86.8% | 54.9% | 55.8% |
| Random | squash | 4 | 75% | | 85.2% | 60.4% | 55.8% |
| FlyWire | crop | 1 | 30% | 90.1% | 91.3% | 57.1% | 43.5% |
| FlyWire | crop | 4 | 54% | | 79.5% | 62.1% | 44.0% |
| FlyWire | crop | 16 | 53% | | 70.2% | 61.5% | 42.5% |
| Random | crop | 1 | 15% | 90.1% | 91.9% | 57.8% | 56.0% |
| Random | crop | 4 | 75% | | 89.4% | 59.0% | 56.0% |

- **All descending neurons decode medkit side as well as the raw pixels, on both graphs.** With 1,305 features and about 500 training frames, a linear decoder can read almost any well-mixed copy of the image. On Doom frames this test doesn't separate real wiring from random wiring, unlike Snake's clean images (100% real against 53–63% random).
- **Higher gain hurts the real graph** (85% to 76–78%) but not the random one.
- **The four steering neurons carry little:** 55–62% on both graphs.
- **The fixed left-minus-right rule gives nearly the same answer for every frame.** 43.5% on the real graph and 56% on the random one are the two class shares, so it isn't reading the image at all. Without training the readout won't steer toward medkits, as on Snake.

## What this means for the next steps

- The eye images are good enough; vision is not the blocker.
- The steering neurons are. Stage A must tune gains and the readout so that medkit side reaches DNa01/DNa02, and the real-vs-random comparison has to be made on **play**, not on this all-DN decoder.
- A fairer wiring test for later: decode from the 4 steering neurons, or from a small fixed set of DNs, where a random projection cannot rescue the answer.
