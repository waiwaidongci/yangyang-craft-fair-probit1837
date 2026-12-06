"""巡场派单：按门岗点清的空摊总数条件化各摊概率，并挑选下一趟要查的摊。

各摊的空摊概率来自获批预测，视为相互独立的伯努利试验。门岗只点清了
空摊总数而没记摊号，因此所有派单决策都在“空摊总数恰好等于点清数”
这一条件下重算：P(摊空 | 总数) = p · P(其余摊空出 总数-1 个) / P(总数)。
"""
import math

import numpy as np


STRATEGY_RULES = {"standby": "max_empty_probability", "queue": "closest_to_half"}


def feasible_totals(probs, limit):
    """Return a bitset of reachable empty-stall counts using exact integer arithmetic."""
    possible = 1
    mask = (1 << (limit + 1)) - 1
    for prob in probs:
        if prob <= 0:
            continue
        if prob >= 1:
            possible = (possible << 1) & mask
        else:
            possible = (possible | (possible << 1)) & mask
    return possible


def total_feasible(probs, total):
    """An empty-stall total is usable only if the stall probabilities allow it."""
    if total < 0 or total > len(probs):
        return False
    return (feasible_totals(probs, total) >> total) & 1 == 1


def _convolve(logpmf, log_p, log_q):
    """Log-space pmf of a partial sum after adding one Bernoulli stall."""
    shifted = np.concatenate(([-np.inf], logpmf[:-1]))
    return np.logaddexp(logpmf + log_q, shifted + log_p)


def _null_pmf(width):
    return np.concatenate(([0.0], np.full(width - 1, -np.inf)))


def posterior_empty(probs, total):
    """P(stall empty | exactly `total` of the independent stalls are empty)."""
    probs = [float(prob) for prob in probs]
    count = len(probs)
    if not total_feasible(probs, total):
        raise ValueError("Empty-stall total is inconsistent with the stall probabilities.")
    if total == 0:
        return [0.0] * count
    if total == count:
        return [1.0] * count
    with np.errstate(divide="ignore"):
        log_p = np.log(np.asarray(probs))
        log_q = np.log1p(-np.asarray(probs))
    width = total + 1
    block = 64
    # Suffix checkpoints: suffixes[i] is the log-pmf of stalls i..count-1 over 0..total.
    suffixes = {}
    current = _null_pmf(width)
    for i in range(count - 1, -1, -1):
        current = _convolve(current, log_p[i], log_q[i])
        if i % block == 0:
            suffixes[i] = current
    log_evidence = suffixes[0][total]
    prefix = _null_pmf(width)
    posterior = [0.0] * count
    for block_start in range(0, count, block):
        block_end = min(block_start + block, count)
        # Rebuild this block's suffixes from the checkpoint at its far edge.
        tail = suffixes.get(block_end)
        tails = {block_end: tail if tail is not None else _null_pmf(width)}
        for j in range(block_end - 1, block_start, -1):
            tails[j] = _convolve(tails[j + 1], log_p[j], log_q[j])
        for i in range(block_start, block_end):
            # P(others empty K-1) pairs prefix[a] with suffix[K-1-a] over a in 0..K-1.
            rest = np.logaddexp.reduce(prefix[:-1] + tails[i + 1][:-1][::-1])
            value = math.exp(log_p[i] + rest - log_evidence)
            posterior[i] = min(max(value, 0.0), 1.0)
            prefix = _convolve(prefix, log_p[i], log_q[i])
    return posterior


def rank_stalls(candidates, strategy):
    """Order candidate (stall_id, probability) pairs for a dispatch strategy."""
    if strategy == "standby":
        # 候补盼着先找到空摊：先查空摊概率最高的摊，平分按摊号字典序。
        return sorted(candidates, key=lambda item: (-item[1], item[0]))
    if strategy == "queue":
        # 排位岗想先查最拿不准的摊：先查概率最接近 0.5 的摊，平分按摊号字典序。
        return sorted(candidates, key=lambda item: (abs(item[1] - 0.5), item[0]))
    raise ValueError(f"Unknown patrol strategy: {strategy}")


def choose_stall(candidates, strategy):
    """Pick the next stall and the runner-up for an explainable dispatch."""
    ranked = rank_stalls(candidates, strategy)
    if not ranked:
        raise ValueError("No stall is available for dispatch.")
    return ranked[0], ranked[1] if len(ranked) > 1 else None


def dispatch_reason(strategy, chosen, runner_up, *, empty_total, empty_remaining,
                    open_stalls, candidates, reports):
    """Snapshot why a stall was picked, with the totals seen at dispatch time."""
    stall_id, probability = chosen
    if strategy == "standby":
        summary = f"候补先找到空摊：{candidates} 个可派摊中 {stall_id} 的空摊概率最高（{probability}）。"
    else:
        summary = f"排位先查最拿不准的摊：{candidates} 个可派摊中 {stall_id} 的概率 {probability} 最接近 0.5。"
    return {
        "rule": STRATEGY_RULES[strategy],
        "strategy": strategy,
        "summary": summary,
        "empty_total": empty_total,
        "empty_remaining": empty_remaining,
        "open_stalls": open_stalls,
        "candidate_stalls": candidates,
        "reports_logged": reports,
        "runner_up": {"stall_id": runner_up[0], "probability": runner_up[1]} if runner_up else None,
    }
