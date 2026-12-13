# Probes: where the road signal stops (2026-12-12)

**Question:** phase 2's readout over the descending neurons couldn't learn to drive ([phase2.md](phase2.md)).
Before training a readout on more neurons, do any neurons in the brain carry what a driver needs?

**Answer: no.** No set of neurons outside the optic lobe predicts the expert's steering, at phase 2's input or
any stronger one tried, in FlyWire or in shuffled wiring. The road information stops at the optic lobe's output.

## Reading more of the brain

Before training a readout on more neurons, linear probes tested whether any neurons carry the information a
driver needs. [probe_record.py](../python/flybrain/probes/probe_record.py) records the whole brain, with the same eyes
and 20 ms window, while the centre-line expert drives lighthouse. 12 races of 600 decisions, with about a
quarter of the decisions spent in held random actions, so the kart is also seen off the centre line. Ridge
regressions then predict the expert's steering, scored on held-out races
([probe_fit.py](../python/flybrain/probes/probe_fit.py) for rates pooled by type and side,
[probe_single.py](../python/flybrain/probes/probe_single.py) for single neurons). Both use the 20 ms counts plus slow
averages of them.

Held-out R² for the expert's steering (results/probe):

| Features | FlyWire | Shuffled (×2) |
|---|---|---|
| Pixels (384, the phase 2 baseline's input) | 0.155 | 0.152 |
| Descending neurons, single (608 / 928 that spike) | −0.003 | −0.001 |
| Neurons with ≥20 synapses onto descending neurons, single | −0.007 | −0.006 |
| Visual projection neurons, single (372 / 5,251 that spike) | −0.004 | −0.004 |
| Central brain, single (12,422 / 19,523) | −0.008 | −0.013 |
| Every neuron outside the optic lobe and sensory neurons | −0.008 | −0.016 |
| Optic lobe pooled by type and side | −0.005 | 0.002 |

Even the pixels predict the expert only weakly (it mostly steers at full lock), but no set of brain neurons
predicts it at all, in either wiring. The eyes do work: the T4 and T5 rates follow the motion on their own side
(r ≈ 0.65 to 0.69). The signal stops at the optic lobe's output. At this input only 372 of FlyWire's 7,684
visual projection neurons spike at all, and the ones that do don't follow the road.

So a bigger readout cannot help at this input: there is nothing downstream to read.

## Stronger eye input


The same single-neuron probes, at several eye inputs ([scripts/probe-sweep.sh](../scripts/probe-sweep.sh)): one
episode of 4 races of 600 decisions per setting, so each R² rests on 4 held-out races. Held-out R² for the expert's
steering (results/probe/sweep):

| Input | Rate (Hz) | Pixels | FlyWire VPN | FlyWire DN | FlyWire all | Shuffled VPN | Shuffled DN | Shuffled all |
|---|---|---|---|---|---|---|---|---|
| T4/T5 | 20 | 0.13 | −0.007 | −0.010 | −0.018 | −0.001 | −0.004 | −0.011 |
| T4/T5 | 50 | 0.13 | **0.049** | **0.032** | **0.042** | −0.001 | 0.002 | 0.001 |
| T4/T5 | 100 | 0.13 | 0.027 | 0.004 | 0.024 | −0.003 | −0.003 | −0.005 |
| Lamina | 100 | 0.13 | 0.003 | −0.010 | −0.015 | | | |
| Photoreceptors | 150 | 0.13 | 0.013 | 0.003 | 0.013 | | | |
| Photoreceptors | 300 | 0.13 | 0.019 | 0.007 | 0.019 | 0.006 | 0.012 | 0.018 |
| T4/T5, new races | 50 | 0.11 | 0.011 | −0.004 | −0.000 | −0.003 | −0.001 | 0.001 |

VPN = visual projection neurons, DN = descending neurons, all = every neuron outside the optic lobe and the
sensory neurons.

Stronger input gets a little of the road out of the optic lobe in FlyWire and not in the shuffled control. At
T4/T5 50 Hz FlyWire's visual projection neurons reached R² 0.05 (r 0.22) where shuffled wiring stayed at 0. But
the repeat on new races mostly lost it (VPN 0.011, descending neurons 0), and at best it is a third of what the
pixels give. No setting gives the readout anything close to the pixels' information.

## Conclusion

In this model the bottleneck is the step from the optic lobe to the central brain. The eye encoding drives the
optic lobe's columns, but almost nothing about where the road is reaches the visual projection neurons, so no
readout of the central brain or the descending neurons can steer by it, however it is trained. Feeding the view
into the visual projection neurons directly would probably let a readout drive, but would leave the brain as
little more than a relay. The shuffled control would likely do as well. The project stopped here; the README
says what it would take to go further.
