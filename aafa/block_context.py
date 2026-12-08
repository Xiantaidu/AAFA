"""Contextual, trained-AAFA evidence for boundary-block correspondence (v2).

Boundaries are predicted independently. Candidate windows supply model context,
not an alignment path. Block scores pool model evidence before the block-level
dynamic program; only selected blocks receive local time refinement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time

import numpy as np
import torch
from numba import njit
from tqdm import tqdm

from .features import Feat
from .block_alignment import (BlockSettings, segment_blocks, _sequence_dp,
                              refine_anchors, continuous_regions)

VERSION = 'predicted-phone-blocks-context-v4'


@dataclass(frozen=True)
class ContextSettings:
    window_seconds: float = 10.
    window_step_seconds: float = 8.
    context_seconds: float = .75
    maximum_candidates: int = 5
    evidence_floor: float = 0.
    minimum_bidirectional_support: float = .75
    merge_penalty: float = .06
    minimum_quality: float = .5

    def validate(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('Context settings must be finite')
        if not 0 < self.window_step_seconds <= self.window_seconds <= 16:
            raise ValueError('Invalid context window or step')
        if self.context_seconds < 0 or not 1 <= self.maximum_candidates <= 10:
            raise ValueError('Invalid context or candidate count')
        if not 0 <= self.minimum_bidirectional_support <= 1 or self.merge_penalty < 0:
            raise ValueError('Invalid support or merge penalty')


def groups(blocks, times, settings):
    """All legal short groups, with exact frame ownership and edge costs."""
    k, n = settings.maximum_group, len(blocks)
    start = np.zeros((k, n), np.float64)
    end = np.zeros((k, n), np.float64)
    first = np.zeros((k, n), np.int32)
    last = np.zeros((k, n), np.int32)
    valid = np.zeros((k, n), bool)
    cost = np.zeros((k, n), np.float32)
    for a in range(1, k + 1):
        for i in range(n - a + 1):
            subset = blocks[i:i + a]
            lo, hi = subset[0]['start'], subset[-1]['end']
            if hi - lo > settings.maximum_group_seconds:
                continue
            if any(y['start'] - x['end'] > settings.maximum_merge_gap_seconds
                   for x, y in zip(subset, subset[1:])):
                continue
            p, q = np.searchsorted(times, (lo, hi))
            if q <= p:
                continue
            start[a - 1, i], end[a - 1, i] = lo, hi
            first[a - 1, i], last[a - 1, i] = p, q
            cost[a - 1, i] = sum((x['end_confidence'] + y['start_confidence']) * .5
                                for x, y in zip(subset, subset[1:]))
            valid[a - 1, i] = True
    return start, end, first, last, valid, cost


@njit(cache=True)
def _pool_candidates(z, ai, bi, ag, bg, owner_start, owner_end,
                     rewards, pooled, support, winner, window_id,
                     maximum_stretch, evidence_floor, support_floor, merge_penalty):
    ast, aend, af, al, av, ac = ag
    bst, bend, bf, bl, bv, bc = bg
    k, n = av.shape
    m = bv.shape[1]
    for a in range(k):
        for i in range(n):
            if not av[a, i] or af[a, i] < ai or al[a, i] > ai + z.shape[0]:
                continue
            center = .5 * (ast[a, i] + aend[a, i])
            if center < owner_start or center >= owner_end:
                continue
            ap, aq = af[a, i] - ai, al[a, i] - ai
            at = aend[a, i] - ast[a, i]
            for b in range(k):
                for j in range(m):
                    if not bv[b, j] or bf[b, j] < bi or bl[b, j] > bi + z.shape[1]:
                        continue
                    bp, bq = bf[b, j] - bi, bl[b, j] - bi
                    bt = bend[b, j] - bst[b, j]
                    ratio = bt / at
                    if ratio < 1 / maximum_stretch or ratio > maximum_stretch:
                        continue
                    # Matched relative positions within coarse temporal bins.
                    # Pooling never searches a frame path or changes boundaries.
                    bins = min(5, aq - ap, bq - bp)
                    average = 0.
                    valid_a = 0
                    valid_b = 0
                    for h in range(bins):
                        alo, ahi = ap + (aq-ap)*h//bins, ap + (aq-ap)*(h+1)//bins
                        blo, bhi = bp + (bq-bp)*h//bins, bp + (bq-bp)*(h+1)//bins
                        total = 0.
                        maxima_a = 0.
                        maxima_b = 0.
                        for p in range(alo, ahi):
                            best = -1e20
                            for q in range(blo, bhi):
                                value = z[p, q]
                                total += min(4., max(-4., value))
                                best = max(best, value)
                            if best >= -.7:
                                valid_a += 1
                            maxima_a += min(4., max(-4., best))
                        for q in range(blo, bhi):
                            best = -1e20
                            for p in range(alo, ahi):
                                best = max(best, z[p, q])
                            if best >= -.7:
                                valid_b += 1
                            maxima_b += min(4., max(-4., best))
                        # A frame needs a counterpart, not a match with EVERY
                        # frame of the other phoneme. Preserve both directions
                        # and a mean-evidence term to avoid single-frame spikes.
                        bidirectional = .5 * (maxima_a/(ahi-alo) + maxima_b/(bhi-blo))
                        average += (.7*bidirectional + .3*total/((ahi-alo)*(bhi-blo))) / bins
                    supp = min(valid_a/(aq-ap), valid_b/(bq-bp))
                    if supp < support_floor or average <= evidence_floor:
                        continue
                    # Longer unmatched material must not earn extra reward by
                    # being swallowed into a many-to-one group.
                    mass = min(at, bt)
                    reward = (average - evidence_floor - .1*abs(math.log(ratio))) * mass
                    reward -= merge_penalty * (ac[a, i] + bc[b, j])
                    if reward > 0 and reward > rewards[a, b, i, j]:
                        rewards[a, b, i, j] = reward
                        pooled[a, b, i, j] = average
                        support[a, b, i, j] = supp
                        winner[a, b, i, j] = window_id


def candidate_windows(teacher, student, worker, settings, progress):
    if max(teacher['duration'], student['duration']) <= 16:
        return [(0., teacher['duration'], 0., student['duration'], 0., teacher['duration'])]
    candidates = []
    windows = worker.make_teacher_windows(teacher['duration'], settings.window_seconds, settings.window_step_seconds)
    for a0, a1, owner0, owner1 in tqdm(windows, desc='Retrieving block contexts', disable=not progress, ascii=True):
        coarse = worker.coarse_candidates(teacher['x'], teacher['t'], student['x'], student['t'],
            a0, a1, student['duration'], max_candidates=settings.maximum_candidates,
            step_seconds=.75, max_stretch=4.)
        for _, b0, span in coarse:
            # Bound model memory for the coarse 4x duration proposals.
            if span > 16.:
                continue
            candidates.append((max(0., a0-settings.context_seconds), min(teacher['duration'], a1+settings.context_seconds),
                max(0., b0-settings.context_seconds), min(student['duration'], b0+span+settings.context_seconds), owner0, owner1))
    return candidates


@torch.no_grad()
def context_matrix(rt, teacher, student, specification):
    a0, a1, b0, b1 = specification[:4]
    feats, starts = [], []
    for track, lo, hi in ((teacher, a0, a1), (student, b0, b1)):
        left, right = np.searchsorted(track['t'], (lo, hi))
        if right <= left:
            return None
        feats.append(Feat(track['x'][left:right], track['t'][left:right] - lo, hi-lo, (0., hi-lo)))
        starts.append(int(left))
    return rt.model(*feats)[0].cpu().numpy(), starts


def refine_and_reselect(rewards, evaluate, maximum_rounds=3):
    """Rejected matches cannot strand the sequence without trying alternatives."""
    available = rewards.copy()
    evaluated = {}
    rejected = []
    for iteration in range(maximum_rounds):
        path, score = _sequence_dp(available)
        failed = []
        for i,j,a,b in path:
            key = (i,j,a,b)
            if key not in evaluated:
                evaluated[key] = evaluate(i,j,a,b)
            if not evaluated[key]['accepted']:
                failed.append(key)
        if not failed:
            break
        for i,j,a,b in failed:
            available[a-1,b-1,i,j] = -1e10
        rejected.extend(failed)
    return [evaluated[tuple(key)] for key in path], float(score), rejected, iteration+1


@torch.no_grad()
def align_tracks(rt, teacher, student, worker, settings=BlockSettings(), *,
                 context_settings=ContextSettings(), teacher_blocks=None, student_blocks=None, progress=True):
    settings.validate()
    context_settings.validate()
    started = time.perf_counter()
    if teacher_blocks is None:
        teacher_blocks = segment_blocks(teacher['t'], teacher['probabilities'], teacher['energy'], teacher['duration'], settings)
    if student_blocks is None:
        student_blocks = segment_blocks(student['t'], student['probabilities'], student['energy'], student['duration'], settings)
    ag = groups(teacher_blocks, teacher['t'], settings)
    bg = groups(student_blocks, student['t'], settings)
    k, n, m = settings.maximum_group, len(teacher_blocks), len(student_blocks)
    shape = (k, k, n, m)
    rewards = np.full(shape, -1e10, np.float32)
    pooled = np.zeros(shape, np.float32)
    support = np.zeros(shape, np.float32)
    winner = np.full(shape, -1, np.int32)
    specifications = candidate_windows(teacher, student, worker, context_settings, progress) if n and m else []
    print(f'CONTEXT BLOCKS teacher={n} student={m}; model contexts={len(specifications)}', flush=True)
    for index, specification in enumerate(tqdm(specifications, desc='Scoring block pairs with AAFA', disable=not progress, ascii=True)):
        result = context_matrix(rt, teacher, student, specification)
        if result is None:
            continue
        z, (ai, bi) = result
        _pool_candidates(z, ai, bi, ag, bg, specification[4], specification[5],
            rewards, pooled, support, winner, index, settings.maximum_stretch,
            context_settings.evidence_floor, context_settings.minimum_bidirectional_support,
            context_settings.merge_penalty)
    # Refine after correspondence, then reselect if an acoustic check rejects
    # a pair. This avoids permanently losing good alternatives behind it.
    matrices = {}
    def evaluate(i,j,a,b):
        index = int(winner[a-1,b-1,i,j])
        if index not in matrices:
            matrices[index] = context_matrix(rt, teacher, student, specifications[index])
        z, (ai, bi) = matrices[index]
        a0, a1 = teacher_blocks[i]['start'], teacher_blocks[i+a-1]['end']
        b0, b1 = student_blocks[j]['start'], student_blocks[j+b-1]['end']
        af, al = ag[2][a-1, i], ag[3][a-1, i]
        bf, bl = bg[2][b-1, j], bg[3][b-1, j]
        local = z[af-ai:al-ai, bf-bi:bl-bi]
        at, bt, supp, quality = refine_anchors(local, teacher['t'][af:al], student['t'][bf:bl],
            [a0, a1, b0, b1], settings.maximum_stretch)
        accepted = (supp >= max(settings.minimum_refinement_support, context_settings.minimum_bidirectional_support)
                    and quality >= context_settings.minimum_quality)
        pair = {'teacher_indices': [i, i+a], 'student_indices': [j, j+b],
            'teacher_start': a0, 'teacher_end': a1, 'student_start': b0, 'student_end': b1,
            'block_score': float(rewards[a-1,b-1,i,j]), 'pooled_model_evidence': float(pooled[a-1,b-1,i,j]),
            'bidirectional_block_support': float(support[a-1,b-1,i,j]),
            'teacher_anchors': at, 'student_anchors': bt, 'quality': quality,
            'refinement_support': supp, 'accepted': accepted, 'context_index': index,
            'rejection': None if accepted else 'weak acoustic support after local refinement'}
        return pair
    pairs, score, rejected, refinement_rounds = refine_and_reselect(rewards, evaluate)
    pairs.sort(key=lambda pair: pair['teacher_indices'][0])
    regions = continuous_regions(pairs)
    for region in regions:
        region['anchor_strategy'] = VERSION
    diagnostics = {'enabled': True, 'mode': 'audio_only_predicted_blocks', 'method': 'dual-cvec',
        'decoder': VERSION, 'tifa_used': False, 'asr_used_for_alignment': False,
        'segmentation_source': 'independent predicted phone boundaries',
        'matching_features': 'trained AAFA frame evidence pooled into predefined candidate blocks',
        'frame_alignment_used_to_select_blocks': False,
        'boundary_guidance': 'explicit segmentation before block matching', 'boundary_soft_score_weight': 0.,
        'teacher_blocks': n, 'student_blocks': m, 'proposed_block_matches': len(pairs),
        'accepted_block_matches': sum(pair['accepted'] for pair in pairs),
        'merged_block_matches': sum(pair['accepted'] and max(
            pair['teacher_indices'][1]-pair['teacher_indices'][0], pair['student_indices'][1]-pair['student_indices'][0])>1 for pair in pairs),
        'model_contexts': len(specifications), 'candidate_pairs': int((rewards > 0).sum()),
        'sequence_score': float(score), 'settings': asdict(settings), 'context_settings': asdict(context_settings),
        'refinement_reselection_rounds': refinement_rounds,
        'alignment_elapsed_seconds': time.perf_counter()-started}
    plan = worker.make_plan(teacher['duration'], student['duration'], regions, diagnostics)
    plan['metrics'].update(teacher_unit_count=n, student_unit_count=m)
    plan['policy']['alignment'] = VERSION
    plan['policy']['missing_material'] = 'unmatched blocks remain unmapped'
    plan['warnings'].append('Block coverage is a continuous within-block hypothesis, not manually measured accuracy.')
    return plan, {'teacher_blocks': teacher_blocks, 'student_blocks': student_blocks, 'pairs': pairs,
                  'contexts': specifications, 'rejected_after_refinement': rejected}
