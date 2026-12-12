"""The whole-brain leaky integrate-and-fire model of Shiu et al. (2024), in PyTorch on the GPU.

Every neuron has the same parameters (their Table 1):
    dv/dt = (v_0 - v + g) / t_mbr,   dg/dt = -g / tau      (both held during the refractory period)
    spike when v > v_th: v = v_rst, g = 0, refractory for t_rfc
    a presynaptic spike adds w_syn * (signed synapse count) to the postsynaptic g after t_dly
    external input: Poisson spikes, each adding f_poi * w_syn to g (one is enough to fire a resting cell)
Euler steps of dt = 0.1 ms, as in their Brian2 code. Runs a batch of B independent brains at once
(one column of the state per brain), so stimuli and controls run side by side.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Params:
    v_0: float = -52.0  # mV, resting
    v_rst: float = -52.0  # mV
    v_th: float = -45.0  # mV
    t_mbr: float = 20.0  # ms
    tau: float = 5.0  # ms
    t_rfc: float = 2.2  # ms
    t_dly: float = 1.8  # ms
    w_syn: float = 0.275  # mV per synapse
    f_poi: float = 250.0  # Poisson input weight, in synapses
    dt: float = 0.1  # ms


class Brain:
    def __init__(self, w: torch.Tensor, batch: int, p: Params = Params()):
        """`w`: post x pre CSR, signed synapse counts times p.w_syn (Connectome.matrix(p.w_syn, ...))."""
        self.w, self.p, self.b = w, p, batch
        self.n = w.shape[0]
        self.dev = w.device
        self.delay = round(p.t_dly / p.dt)
        self.rfc = round(p.t_rfc / p.dt)
        self.reset()

    def reset(self) -> None:
        z = lambda: torch.zeros(self.n, self.b, device=self.dev)  # noqa: E731
        self.v = z() + self.p.v_0
        self.g = z()
        self.ref = torch.zeros(self.n, self.b, dtype=torch.int16, device=self.dev)
        # Ring buffer of the last `delay` steps' spikes: slot t % delay holds the spikes of step t - delay.
        self.buf = torch.zeros(self.delay, self.n, self.b, device=self.dev)
        self.t = 0

    @torch.no_grad()
    def run(self, rate_hz: torch.Tensor | None, steps: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Advance `steps` steps with Poisson input at `rate_hz` (n x b, or None for none); return spike counts (n x b)."""
        p = self.p
        count = torch.zeros(self.n, self.b, device=self.dev)
        prob = None if rate_hz is None else (rate_hz * (p.dt * 1e-3)).clamp(0, 1)
        kick = p.f_poi * p.w_syn
        a_m, a_g = p.dt / p.t_mbr, p.dt / p.tau
        for _ in range(steps):
            slot = self.t % self.delay
            arriving = self.buf[slot]
            syn = torch.sparse.mm(self.w, arriving)
            free = self.ref <= 0
            # Input lands in g even during the refractory period (Brian2's on_pre); only the decay
            # and integration stop.
            self.g = self.g + syn
            if prob is not None:
                self.g = self.g + kick * (torch.rand(prob.shape, device=self.dev, generator=generator) < prob)
            v = self.v + a_m * (p.v_0 - self.v + self.g)
            g = self.g - a_g * self.g
            self.v = torch.where(free, v, self.v)
            self.g = torch.where(free, g, self.g)
            spk = self.v > p.v_th
            self.v = torch.where(spk, torch.full_like(self.v, p.v_rst), self.v)
            self.g = torch.where(spk, torch.zeros_like(self.g), self.g)
            self.ref = torch.where(spk, torch.full_like(self.ref, self.rfc), self.ref - free.logical_not().to(torch.int16))
            s = spk.float()
            self.buf[slot] = s
            count += s
            self.t += 1
        return count
