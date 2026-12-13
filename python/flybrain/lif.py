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
    def __init__(self, w: torch.Tensor, batch: int, p: Params = Params(), graphs: bool = True):
        """`w`: post x pre CSR, signed synapse counts times p.w_syn (Connectome.matrix(p.w_syn, ...)).

        With `graphs` (CUDA only), each of the `delay` step kinds (one per ring-buffer slot) is captured
        once as a CUDA graph and replayed: about twice as fast for one brain. All state lives in fixed
        tensors, updated in place. Poisson input draws from the default CUDA generator
        (torch.manual_seed seeds it)."""
        self.w, self.p, self.b = w, p, batch
        self.n = w.shape[0]
        self.dev = w.device
        self.delay = round(p.t_dly / p.dt)
        self.rfc = round(p.t_rfc / p.dt)
        z = lambda: torch.zeros(self.n, self.b, device=self.dev)  # noqa: E731
        self.v, self.g, self.ref, self.count, self.prob = z(), z(), z(), z(), z()
        # Per-neuron input gain (n x 1): multiplies all synaptic input a neuron receives. 1 leaves the model as
        # Shiu et al.'s; develop.py sets it by homeostatic scaling. Change it in place (the CUDA graphs hold it).
        self.gain = torch.ones(self.n, 1, device=self.dev)
        # Ring buffer: slot t % delay holds the spikes of step t - delay until step t overwrites it.
        self.buf = torch.zeros(self.delay, self.n, self.b, device=self.dev)
        self.t = 0
        self.graphs = None
        if graphs and self.dev.type == "cuda":
            self.reset()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for k in range(self.delay):  # warm up cuSPARSE and the allocator outside capture
                    self._step(k)
            torch.cuda.current_stream().wait_stream(side)
            self.graphs = []
            for k in range(self.delay):
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    self._step(k)
                self.graphs.append(gr)
        self.reset()

    def reset(self) -> None:
        """Every brain back to rest: no spikes in flight, no input."""
        self.v.fill_(self.p.v_0)
        for x in (self.g, self.ref, self.count, self.prob, self.buf):
            x.zero_()
        self.t = 0

    def reset_columns(self, cols) -> None:
        """Only these brains (batch columns) back to rest."""
        self.v[:, cols] = self.p.v_0
        self.g[:, cols] = 0
        self.ref[:, cols] = 0
        self.buf[:, :, cols] = 0

    def _step(self, slot: int) -> None:
        p = self.p
        syn = torch.sparse.mm(self.w, self.buf[slot])
        free = self.ref <= 0
        # Input lands in g even during the refractory period (Brian2's on_pre); only the decay and
        # integration stop.
        self.g.addcmul_(syn, self.gain)
        self.g.add_((torch.rand_like(self.prob) < self.prob).float().mul_(p.f_poi * p.w_syn))
        v = self.v + (p.dt / p.t_mbr) * (p.v_0 - self.v + self.g)
        g = self.g * (1 - p.dt / p.tau)
        self.v.copy_(torch.where(free, v, self.v))
        self.g.copy_(torch.where(free, g, self.g))
        spk = self.v > p.v_th
        self.v.masked_fill_(spk, p.v_rst)
        self.g.masked_fill_(spk, 0.0)
        self.ref.sub_(1).clamp_(min=0).masked_fill_(spk, float(self.rfc))
        s = spk.float()
        self.buf[slot].copy_(s)
        self.count.add_(s)

    @torch.no_grad()
    def run(self, rate_hz: torch.Tensor | None, steps: int) -> torch.Tensor:
        """Advance `steps` steps with Poisson input at `rate_hz` (n x b, or None for none); return spike counts (n x b)."""
        if rate_hz is None:
            self.prob.zero_()
        else:
            torch.clamp(rate_hz * (self.p.dt * 1e-3), 0, 1, out=self.prob)
        self.count.zero_()
        for _ in range(steps):
            slot = self.t % self.delay
            if self.graphs is not None:
                self.graphs[slot].replay()
            else:
                self._step(slot)
            self.t += 1
        return self.count.clone()
