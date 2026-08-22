from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class NaturalCubicControl:
    """Natural cubic spline for uniformly spaced multiregion controls."""

    def __init__(self, values: torch.Tensor) -> None:
        if values.size(1) < 2:
            raise ValueError("a cubic control requires at least two observations")
        self.values = values
        self.steps = values.size(1)
        self.second = self._second_derivatives(values)

    @staticmethod
    def _second_derivatives(values: torch.Tensor) -> torch.Tensor:
        """Solve the natural-spline system for knot second derivatives."""
        batch, steps, nodes, channels = values.shape
        if steps <= 2:
            return torch.zeros_like(values)
        interior = steps - 2
        matrix = torch.diag(torch.full((interior,), 4.0, device=values.device, dtype=values.dtype))
        if interior > 1:
            off = torch.ones(interior - 1, device=values.device, dtype=values.dtype)
            matrix = matrix + torch.diag(off, 1) + torch.diag(off, -1)
        rhs = 6.0 * (values[:, 2:] - 2.0 * values[:, 1:-1] + values[:, :-2])
        flat_rhs = rhs.permute(1, 0, 2, 3).reshape(interior, -1)
        interior_second = torch.linalg.solve(matrix, flat_rhs).reshape(interior, batch, nodes, channels)
        interior_second = interior_second.permute(1, 0, 2, 3)
        zeros = torch.zeros_like(values[:, :1])
        return torch.cat([zeros, interior_second, zeros], dim=1)

    def evaluate(self, time: float | torch.Tensor) -> torch.Tensor:
        """Evaluate the continuous control path at a scalar time."""
        t = torch.as_tensor(time, device=self.values.device, dtype=self.values.dtype)
        t = t.clamp(0.0, float(self.steps - 1))
        index = int(torch.floor(t).detach().item())
        index = min(index, self.steps - 2)
        u = t - index
        y0, y1 = self.values[:, index], self.values[:, index + 1]
        m0, m1 = self.second[:, index], self.second[:, index + 1]
        return (
            (1.0 - u) * y0
            + u * y1
            + (((1.0 - u) ** 3 - (1.0 - u)) * m0 + (u**3 - u) * m1) / 6.0
        )

    def derivative(self, time: float | torch.Tensor) -> torch.Tensor:
        """Evaluate the control-path derivative at a scalar time."""
        t = torch.as_tensor(time, device=self.values.device, dtype=self.values.dtype)
        t = t.clamp(0.0, float(self.steps - 1))
        index = int(torch.floor(t).detach().item())
        index = min(index, self.steps - 2)
        u = t - index
        y0, y1 = self.values[:, index], self.values[:, index + 1]
        m0, m1 = self.second[:, index], self.second[:, index + 1]
        return y1 - y0 + ((-3.0 * (1.0 - u) ** 2 + 1.0) * m0 + (3.0 * u**2 - 1.0) * m1) / 6.0


class CDEVectorField(nn.Module):
    """Map each regional hidden state to an NCDE."""

    def __init__(self, hidden_dim: int, input_channels: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_channels = input_channels
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim * input_channels),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return a hidden-by-control matrix for every regional state."""
        return self.net(state).view(*state.shape[:-1], self.hidden_dim, self.input_channels)


class ContinuousHistoryEncoder(nn.Module):
    """Encode observed histories with an NCDE or its GRU ablation."""

    def __init__(self, hidden_dim: int, use_ncde: bool = True, missing_aware: bool = True) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_ncde = use_ncde
        self.missing_aware = missing_aware
        self.input_channels = 4 if missing_aware else 1
        self.initial = nn.Linear(self.input_channels, hidden_dim)
        self.vector_field = CDEVectorField(hidden_dim, input_channels=self.input_channels)
        self.discrete_encoder = nn.GRU(
            input_size=self.input_channels,
            hidden_size=hidden_dim,
            batch_first=True,
        )

    @staticmethod
    def _time_since_observation(mask: torch.Tensor) -> torch.Tensor:
        """Return a normalized, causal time-since-observation channel."""
        age = torch.zeros_like(mask)
        for step in range(1, mask.size(1)):
            age[:, step] = torch.where(
                mask[:, step] > 0.0,
                torch.zeros_like(age[:, step]),
                age[:, step - 1] + 1.0,
            )
        return age / max(mask.size(1) - 1, 1)

    def _control_channels(self, log_control: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.missing_aware:
            return log_control.unsqueeze(-1)
        growth = torch.zeros_like(log_control)
        growth[:, 1:] = log_control[:, 1:] - log_control[:, :-1]
        age = self._time_since_observation(mask)
        return torch.stack([log_control, growth, mask, age], dim=-1)

    def _cde_rhs(self, state: torch.Tensor, control_derivative: torch.Tensor) -> torch.Tensor:
        vector_field = self.vector_field(state)
        return torch.einsum("...hc,...c->...h", vector_field, control_derivative)

    def forward(self, log_control: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return a hidden trajectory at every observed reporting step."""
        control_values = self._control_channels(log_control, mask)
        if not self.use_ncde:
            batch, steps, nodes, channels = control_values.shape
            flat = control_values.permute(0, 2, 1, 3).reshape(batch * nodes, steps, channels)
            output, _ = self.discrete_encoder(flat)
            return output.reshape(batch, nodes, steps, self.hidden_dim).permute(0, 2, 1, 3)

        spline = NaturalCubicControl(control_values)
        state = self.initial(spline.evaluate(0.0))
        trajectory = [state]
        for step in range(control_values.size(1) - 1):
            t0 = float(step)
            k1 = self._cde_rhs(state, spline.derivative(t0))
            k2 = self._cde_rhs(state + 0.5 * k1, spline.derivative(t0 + 0.5))
            k3 = self._cde_rhs(state + 0.5 * k2, spline.derivative(t0 + 0.5))
            k4 = self._cde_rhs(state + k3, spline.derivative(t0 + 1.0))
            state = state + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            trajectory.append(state)
        return torch.stack(trajectory, dim=1)


class DelayAwareTransmissionGraph(nn.Module):
    """Learn self and cross-region delay distributions from encoded histories."""

    def __init__(
        self,
        num_nodes: int,
        hidden_dim: int,
        tau_max: int,
        region_emb_dim: int,
        delay_emb_dim: int,
        prior_weight: float,
        prior_sigma: float,
        variant: str,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.tau_max = tau_max
        self.prior_weight = prior_weight
        self.prior_sigma = prior_sigma
        self.variant = variant
        self.region_embedding = nn.Embedding(num_nodes, region_emb_dim)
        self.delay_embedding = nn.Embedding(tau_max + 1, delay_emb_dim)
        relation_dim = 2 * hidden_dim + 2 * region_emb_dim + delay_emb_dim
        self.relation_scorer = nn.Sequential(
            nn.Linear(relation_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _fixed_geographic_graph(self, adjacency: torch.Tensor, batch: int) -> torch.Tensor:
        """Construct the fixed geographic graph used by the DATG ablation."""
        n, delays = self.num_nodes, self.tau_max + 1
        graph = adjacency.new_zeros(batch, n, n, delays)
        diagonal = torch.arange(n, device=adjacency.device)
        graph[:, diagonal, diagonal, :] = 1.0 / delays
        graph = graph + adjacency.view(1, n, n, 1) / delays
        return graph

    def forward(
        self,
        history: torch.Tensor,
        delay_prior: torch.Tensor,
        delay_confidence: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Return a batch of normalized target-source-delay graph tensors."""
        batch, steps, n, _ = history.shape
        delays = self.tau_max + 1
        if self.variant == "wo_datg":
            return self._fixed_geographic_graph(adjacency, batch)

        target = history[:, -1, :, None, None, :].expand(-1, n, n, delays, -1)
        source_by_delay = torch.stack(
            [history[:, max(0, steps - 1 - tau)] for tau in range(delays)], dim=2
        )
        source = source_by_delay[:, None].expand(-1, n, -1, -1, -1)
        ids = torch.arange(n, device=history.device)
        tau_ids = torch.arange(delays, device=history.device)
        target_emb = self.region_embedding(ids)[None, :, None, None].expand(batch, -1, n, delays, -1)
        source_emb = self.region_embedding(ids)[None, None, :, None].expand(batch, n, -1, delays, -1)
        delay_emb = self.delay_embedding(tau_ids)[None, None, None].expand(batch, n, n, -1, -1)
        scores = self.relation_scorer(
            torch.cat([target, source, target_emb, source_emb, delay_emb], dim=-1)
        ).squeeze(-1)

        if self.variant not in {"wo_delay"}:
            tau_grid = torch.arange(delays, device=history.device, dtype=history.dtype)
            prior = delay_prior.to(history.dtype)[None, :, :, None]
            confidence = delay_confidence.to(history.dtype)[None, :, :, None]
            bias = confidence * torch.exp(-0.5 * ((tau_grid - prior) / self.prior_sigma) ** 2)
            scores = scores + self.prior_weight * bias

        if self.variant == "fixed_delay":
            fixed_tau = min(3, self.tau_max)
            keep = torch.arange(delays, device=history.device) == fixed_tau
            scores = scores.masked_fill(~keep.view(1, 1, 1, -1), -torch.inf)

        diagonal = torch.eye(n, device=history.device, dtype=torch.bool)
        self_weights = F.softmax(scores[:, diagonal, :], dim=-1)
        cross_scores = scores.masked_fill(diagonal.view(1, n, n, 1), -torch.inf)
        cross_weights = F.softmax(cross_scores.reshape(batch, n, n * delays), dim=-1).reshape_as(scores)
        graph = cross_weights.masked_fill(diagonal.view(1, n, n, 1), 0.0)
        graph[:, diagonal, :] = self_weights
        return graph


class GraphCoupledDDE(nn.Module):
    """Evolve future regional states with the graph-coupled neural DDE."""

    def __init__(self, hidden_dim: int, cross_region_weight: float, variant: str) -> None:
        super().__init__()
        self.cross_region_weight = cross_region_weight
        self.variant = variant
        self.history_projection = nn.Linear(hidden_dim, hidden_dim)
        self.self_message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.cross_message = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.candidate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.update_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.discrete_cell = nn.GRUCell(hidden_dim, hidden_dim)

    @staticmethod
    def _linear_at(sequence: List[torch.Tensor], coordinate: float) -> torch.Tensor:
        """Linearly interpolate a buffered hidden-state sequence."""
        coordinate = max(0.0, min(coordinate, float(len(sequence) - 1)))
        left = int(coordinate)
        right = min(left + 1, len(sequence) - 1)
        weight = coordinate - left
        return sequence[left] * (1.0 - weight) + sequence[right] * weight

    def _query(
        self,
        encoded_history: List[torch.Tensor],
        future: List[torch.Tensor],
        relative_time: float,
        tau: int,
        stage_state: torch.Tensor,
    ) -> torch.Tensor:
        """Query delayed states from encoded history or solver-generated states."""
        query_time = relative_time - tau
        if tau == 0:
            return stage_state
        if query_time <= 0.0:
            return self._linear_at(encoded_history, len(encoded_history) - 1 + query_time)
        return self._linear_at(future, query_time)

    def _rhs(
        self,
        state: torch.Tensor,
        relative_time: float,
        history: List[torch.Tensor],
        future: List[torch.Tensor],
        graph: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate delayed graph messages and the gated DDE derivative."""
        batch, nodes, _ = state.shape
        diagonal = torch.eye(nodes, device=state.device, dtype=torch.bool)
        self_graph = graph.masked_fill(~diagonal.view(1, nodes, nodes, 1), 0.0)
        cross_graph = graph.masked_fill(diagonal.view(1, nodes, nodes, 1), 0.0)
        message = torch.zeros_like(state)
        for tau in range(graph.size(-1)):
            delayed = self._query(history, future, relative_time, tau, state)
            self_part = torch.einsum(
                "bij,bjh->bih", self_graph[..., tau], self.self_message(delayed)
            )
            cross_part = torch.einsum(
                "bij,bjh->bih", cross_graph[..., tau], self.cross_message(delayed)
            )
            message = message + self_part + self.cross_region_weight * cross_part
        combined = torch.cat([state, message], dim=-1)
        candidate = torch.tanh(self.candidate(combined))
        gate = torch.sigmoid(self.update_gate(combined))
        return (1.0 - gate) * (candidate - state)

    def forward(self, encoded_history: torch.Tensor, graph: torch.Tensor, horizon: int) -> torch.Tensor:
        """Integrate the delayed dynamics with fixed-step fourth-order Runge-Kutta."""
        history = [self.history_projection(encoded_history[:, t]) for t in range(encoded_history.size(1))]
        current = history[-1]
        future = [current]
        outputs = []
        for step in range(horizon):
            if self.variant == "wo_dde":
                marginal = graph.sum(dim=-1)
                message = torch.einsum("bij,bjh->bih", marginal, current)
                current = self.discrete_cell(message.flatten(0, 1), current.flatten(0, 1)).view_as(current)
            else:
                t = float(step)
                k1 = self._rhs(current, t, history, future, graph)
                k2 = self._rhs(current + 0.5 * k1, t + 0.5, history, future, graph)
                k3 = self._rhs(current + 0.5 * k2, t + 0.5, history, future, graph)
                k4 = self._rhs(current + k3, t + 1.0, history, future, graph)
                current = current + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            future.append(current)
            outputs.append(current)
        return torch.stack(outputs, dim=1)


class ForecastReadout(nn.Module):
    """Map future DDE states to non-negative log-count forecasts."""

    def __init__(
        self,
        hidden_dim: int,
        num_nodes: int,
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.residual = residual
        self.network = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        if residual:
            nn.init.zeros_(self.network[-1].weight)
            nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        states: torch.Tensor,
        last_log_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict future log counts """
        prediction = self.network(states).squeeze(-1)
        if self.residual:
            if last_log_count is None:
                raise ValueError("last_log_count is required when residual readout is enabled")
            prediction = last_log_count[:, None, :] + prediction
        return F.softplus(prediction)


class EpiDDE(nn.Module):
    """Compose the continuous history encoder, DATG, DDE, and readout."""

    def __init__(
        self,
        num_nodes: int,
        adj: torch.Tensor,
        delay_prior: torch.Tensor,
        delay_confidence: torch.Tensor,
        window: int,
        horizon: int,
        hidden_dim: int = 64,
        tau_max: int = 3,
        cross_region_weight: float = 1.0,
        region_emb_dim: int = 32,
        delay_emb_dim: int = 32,
        prior_weight: float = 0.5,
        prior_sigma: float = 1.0,
        variant: str = "epidde",
        dropout: float = 0.0,
        residual_readout: bool = True,
        missing_aware: bool = True,
    ) -> None:
        super().__init__()
        del dropout
        effective_tau_max = 0 if variant == "wo_delay" else tau_max
        self.window = window
        self.horizon = horizon
        self.variant = variant
        self.register_buffer("adjacency", adj.float())
        self.register_buffer("delay_prior", delay_prior.long().clamp(0, effective_tau_max))
        self.register_buffer("delay_confidence", delay_confidence.float())
        self.history_encoder = ContinuousHistoryEncoder(
            hidden_dim,
            use_ncde=variant != "wo_ncde",
            missing_aware=missing_aware,
        )
        self.datg = DelayAwareTransmissionGraph(
            num_nodes,
            hidden_dim,
            effective_tau_max,
            region_emb_dim,
            delay_emb_dim,
            prior_weight,
            prior_sigma,
            variant,
        )
        self.dde = GraphCoupledDDE(hidden_dim, cross_region_weight, variant)
        self.readout = ForecastReadout(
            hidden_dim,
            num_nodes=num_nodes,
            residual=residual_readout,
        )

    def forward(self, log_control: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forecast future log counts from an observed epidemic history."""
        history = self.history_encoder(log_control, mask)
        graph = self.datg(history, self.delay_prior, self.delay_confidence, self.adjacency)
        future_states = self.dde(history, graph, self.horizon)
        # Trend-conditioned readout remains intentionally disabled in the released model.
        return self.readout(future_states, log_control[:, -1])

    @torch.no_grad()
    def transmission_graph(self, log_control: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the learned delay-aware graph without running the forecaster."""
        history = self.history_encoder(log_control, mask)
        return self.datg(history, self.delay_prior, self.delay_confidence, self.adjacency)
