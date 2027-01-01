"""MV1 eyesight clue rules: [E] Eyesight and [E'] Eyesight'."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


def _build_rays(rows: int, cols: int, idx: int) -> tuple[list[int], list[int], list[int], list[int]]:
    r, c = divmod(idx, cols)
    up = [(r - k) * cols + c for k in range(1, r + 1)]
    down = [(r + k) * cols + c for k in range(1, rows - r)]
    left = [r * cols + (c - k) for k in range(1, c + 1)]
    right = [r * cols + (c + k) for k in range(1, cols - c)]
    return up, down, left, right


def _ray_bounds(vals: list[int], ray: list[int]) -> tuple[int, int]:
    """Return `(min_sight, max_sight)` along an orthogonal ray from a safe clue cell."""
    min_s = 0
    for ci in ray:
        if vals[ci] == SAFE:
            min_s += 1
        else:
            break
    max_s = 0
    for ci in ray:
        if vals[ci] == MINE:
            break
        max_s += 1
    return min_s, max_s


def _ray_sight(vals: list[int], ray: list[int]) -> int:
    cnt = 0
    for ci in ray:
        if vals[ci] == MINE:
            break
        cnt += 1
    return cnt


def _ray_achievable_mask(vals: list[int], ray: list[int]) -> int:
    """Return bitmask of exact achievable sight lengths along `ray`.

    Sight `s` (`0 <= s <= len(ray)`) is achievable iff `min_s <= s <= max_s`
    and either `s == len(ray)` (board edge) or `vals[ray[s]] != SAFE` (can hold a mine stopper).
    """
    ray_len = len(ray)
    min_s = 0
    while min_s < ray_len and vals[ray[min_s]] == SAFE:
        min_s += 1
    max_s = min_s
    while max_s < ray_len and vals[ray[max_s]] != MINE:
        max_s += 1
    mask = 0
    for s in range(min_s, max_s + 1):
        if s == ray_len or vals[ray[s]] != SAFE:
            mask |= 1 << s
    return mask


def _convolve_mask(a: int, b: int) -> int:
    """Return bitmask of all sums `x + y` for bits `x` in `a` and `y` in `b`."""
    res = 0
    while b:
        lsb = b & -b
        res |= a << (lsb.bit_length() - 1)
        b ^= lsb
    return res


def _apply_ray_bounds(state: SolverState, ray: list[int], lo: int, hi: int) -> bool:
    vals = state.vals
    ray_len = len(ray)
    if hi > ray_len:
        hi = ray_len
    for k in range(hi):
        if vals[ray[k]] == MINE:
            hi = k
            break
    # Sight cannot equal `hi < ray_len` when `ray[hi]` is already SAFE (stopping needs a MINE at `ray[hi]`).
    while hi >= 0 and hi < ray_len and vals[ray[hi]] == SAFE:
        hi -= 1
    if lo > hi:
        return False
    for k in range(lo):
        ci = ray[k]
        v = vals[ci]
        if v == MINE:
            return False
        if v == UNKNOWN and not state.assign(ci, SAFE):
            return False
    if hi < ray_len:
        # If every cell strictly before index `hi` is already SAFE, cell `hi` MUST be MINE
        # (otherwise sight would exceed `hi`).
        if all(vals[ray[k]] == SAFE for k in range(hi)):
            stopper = ray[hi]
            v = vals[stopper]
            if v == SAFE:
                return False
            if v == UNKNOWN and not state.assign(stopper, MINE):
                return False
    return True


def _propagate_four_ray_sum(
    state: SolverState,
    rays: tuple[list[int], list[int], list[int], list[int]],
    ray_masks: tuple[int, int, int, int],
    m01: int,
    m23: int,
    allowed_ray_sum: int,
) -> bool:
    """Exact arc-consistency on each of the 4 rays given bitmask `allowed_ray_sum`."""
    if not allowed_ray_sum:
        return False
    m0, m1, m2, m3 = ray_masks
    others = (
        _convolve_mask(m1, m23),
        _convolve_mask(m0, m23),
        _convolve_mask(m3, m01),
        _convolve_mask(m2, m01),
    )
    for d_i in range(4):
        rm = ray_masks[d_i]
        oth = others[d_i]
        lo_d = -1
        hi_d = -1
        bits = rm
        while bits:
            lsb = bits & -bits
            s = lsb.bit_length() - 1
            if (oth << s) & allowed_ray_sum:
                if lo_d < 0:
                    lo_d = s
                hi_d = s
            bits ^= lsb
        if lo_d < 0:
            return False
        if not _apply_ray_bounds(state, rays[d_i], lo_d, hi_d):
            return False
    return True


class EyesightEConstraint(RuleConstraint):
    """MV1 `[E]` Eyesight: non-mines visible in 4 directions including self (composable with L)."""

    rule_id = RuleId.E
    is_clue_rule = True
    branch_priority_penalty = 3

    def __init__(
        self, rows: int, cols: int, clues: list[tuple[int, int]], *, liar: bool = False
    ) -> None:
        self.liar = liar
        if liar:
            self.branch_priority_penalty = 5
        self._last_branch_slack = 0
        self.entries: list[tuple[tuple[list[int], list[int], list[int], list[int]], int]] = [
            (_build_rays(rows, cols, idx), target - 1) for idx, target in clues
        ]

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        liar = self.liar
        for rays, target in self.entries:
            m0 = _ray_achievable_mask(vals, rays[0])
            m1 = _ray_achievable_mask(vals, rays[1])
            m2 = _ray_achievable_mask(vals, rays[2])
            m3 = _ray_achievable_mask(vals, rays[3])
            m01 = _convolve_mask(m0, m1)
            m23 = _convolve_mask(m2, m3)
            total_m = _convolve_mask(m01, m23)
            allowed = 0
            if liar:
                for t in (target - 1, target + 1):
                    if t >= 0 and ((total_m >> t) & 1):
                        allowed |= 1 << t
            elif target >= 0 and ((total_m >> target) & 1):
                allowed = 1 << target
            if not allowed:
                return False
            if not _propagate_four_ray_sum(state, rays, (m0, m1, m2, m3), m01, m23, allowed):
                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        liar = self.liar
        for rays, target in self.entries:
            actual = sum(_ray_sight(vals, ray) for ray in rays)
            if liar:
                if abs(actual - target) != 1:
                    return False
            elif actual != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_slack = 1000
        best_cands: list[int] = []
        for rays, target in self.entries:
            bounds = [_ray_bounds(vals, ray) for ray in rays]
            sum_min = sum(b[0] for b in bounds)
            sum_max = sum(b[1] for b in bounds)
            front: list[int] = []
            for ray, (mn_d, mx_d) in zip(rays, bounds):
                if mn_d < mx_d and mn_d < len(ray) and vals[ray[mn_d]] == UNKNOWN:
                    front.append(ray[mn_d])
            if not front:
                continue
            slack = min(target - sum_min, sum_max - target)
            if slack < best_slack:
                best_slack = slack
                best_cands = front
        self._last_branch_slack = max(0, best_slack) if best_cands else 0
        return best_cands

    def branch_priority_score(self, state: SolverState, unks: list[int]) -> int:
        return len(unks) + self.branch_priority_penalty + self._last_branch_slack


class EyesightPrimeEConstraint(RuleConstraint):
    """MV1 `[E']` Eyesight': signed difference `(U + D) - (L + R)` of visible non-mines."""

    rule_id = RuleId.E_PRIME
    is_clue_rule = True
    branch_priority_penalty = 3

    def __init__(
        self,
        rows: int,
        cols: int,
        clues: list[tuple[int, int, str | None]],
    ) -> None:
        self._last_branch_slack = 0
        # Signed target D = (U + D) - (L + R): +val for 'V', -val for 'H', 0 for None.
        self.entries: list[tuple[tuple[list[int], list[int], list[int], list[int]], int]] = []
        for idx, val, cdir in clues:
            if cdir == "V":
                signed = val
            elif cdir == "H":
                signed = -val
            else:
                signed = 0
            self.entries.append((_build_rays(rows, cols, idx), signed))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for rays, diff in self.entries:
            (mn_u, mx_u), (mn_d, mx_d), (mn_l, mx_l), (mn_r, mx_r) = [
                _ray_bounds(vals, ray) for ray in rays
            ]
            # V = U + D, H = L + R, V - H == diff
            v_lo = max(mn_u + mn_d, mn_l + mn_r + diff)
            v_hi = min(mx_u + mx_d, mx_l + mx_r + diff)
            h_lo = max(mn_l + mn_r, mn_u + mn_d - diff)
            h_hi = min(mx_l + mx_r, mx_u + mx_d - diff)
            if v_lo > v_hi or h_lo > h_hi:
                return False

            u_lo = max(mn_u, v_lo - mx_d)
            u_hi = min(mx_u, v_hi - mn_d)
            d_lo = max(mn_d, v_lo - mx_u)
            d_hi = min(mx_d, v_hi - mn_u)
            l_lo = max(mn_l, h_lo - mx_r)
            l_hi = min(mx_l, h_hi - mn_r)
            r_lo = max(mn_r, h_lo - mx_l)
            r_hi = min(mx_r, h_hi - mn_l)

            for ray, lo, hi in (
                (rays[0], u_lo, u_hi),
                (rays[1], d_lo, d_hi),
                (rays[2], l_lo, l_hi),
                (rays[3], r_lo, r_hi),
            ):
                if not _apply_ray_bounds(state, ray, lo, hi):
                    return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for rays, diff in self.entries:
            v = _ray_sight(vals, rays[0]) + _ray_sight(vals, rays[1])
            h = _ray_sight(vals, rays[2]) + _ray_sight(vals, rays[3])
            if v - h != diff:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_slack = 1000
        best_cands: list[int] = []
        for rays, _diff in self.entries:
            bounds = [_ray_bounds(vals, ray) for ray in rays]
            front: list[int] = []
            slack = 0
            for ray, (mn_d, mx_d) in zip(rays, bounds):
                slack += mx_d - mn_d
                if mn_d < mx_d and mn_d < len(ray) and vals[ray[mn_d]] == UNKNOWN:
                    front.append(ray[mn_d])
            if front and slack < best_slack:
                best_slack = slack
                best_cands = front
        self._last_branch_slack = max(0, best_slack) if best_cands else 0
        return best_cands

    def branch_priority_score(self, state: SolverState, unks: list[int]) -> int:
        return len(unks) + self.branch_priority_penalty + self._last_branch_slack
