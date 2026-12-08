"""Boundary-block inference with reusable independent audio encodings."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from tqdm import tqdm

from .features import Feat, SR
from .block_alignment import (VERSION, BlockSettings, frame_energy, segment_blocks,
                              match_blocks, refine_anchors, continuous_regions)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@torch.no_grad()
def encode_track(rt, wave, role, worker):
    if rt.model is None or rt.model.phone_boundary_head is None:
        raise ValueError('Block segmentation requires a trained phone-boundary head')
    if rt.model.phone_boundary_source != 'projection':
        raise ValueError('Independent segmentation requires a projection boundary head')
    x, t, duration = worker.extract_tiled_cvec(rt, wave, SR)
    probabilities = rt.model.phone_boundary_logits(Feat(x, t, duration, (0., duration)), role).sigmoid().cpu().numpy()
    return {'x': x, 't': t, 'duration': duration, 'probabilities': probabilities,
            'energy': frame_energy(wave, SR, t)}


def cached_track(rt, path, role, worker, cache, checkpoint_hash):
    input_hash = sha256(path)
    metadata = {'version': VERSION, 'audio_sha256': input_hash, 'checkpoint_sha256': checkpoint_hash,
                'role': role, 'device': str(rt.model.offset.device),
                'feature_code_sha256': sha256(Path(__file__).with_name('features.py')),
                'inference_code_sha256': sha256(__file__), 'worker_sha256': sha256(worker.__file__)}
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    destination = Path(cache) / (key + '.npz')
    if destination.exists():
        with np.load(destination, allow_pickle=False) as saved:
            if json.loads(str(saved['metadata'])) != metadata:
                raise ValueError('Cached block features have different provenance')
            track = {name: saved[name].copy() for name in ('x', 't', 'probabilities', 'energy')}
            track['duration'] = float(saved['duration'])
    else:
        wave = worker.read_mono(path, SR)
        track = encode_track(rt, wave, role, worker)
        if sha256(path) != input_hash:
            raise ValueError('Input audio changed during feature extraction')
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **track, metadata=json.dumps(metadata, sort_keys=True))
    track['input_sha256'], track['cache'] = input_hash, str(destination)
    return track


@torch.no_grad()
def align_tracks(rt, teacher, student, worker, settings=BlockSettings(), *,
                 teacher_blocks=None, student_blocks=None, progress=True):
    settings.validate()
    started = time.perf_counter()
    if teacher_blocks is None:
        teacher_blocks = segment_blocks(teacher['t'], teacher['probabilities'], teacher['energy'], teacher['duration'], settings)
    if student_blocks is None:
        student_blocks = segment_blocks(student['t'], student['probabilities'], student['energy'], student['duration'], settings)
    print(f'BLOCKS teacher={len(teacher_blocks)} student={len(student_blocks)}', flush=True)
    pairs, statistics = match_blocks(teacher['x'], teacher['t'], teacher_blocks,
        student['x'], student['t'], student_blocks, settings)
    print(f'BLOCK MATCHES {len(pairs)}; local refinement starts after correspondence', flush=True)
    for pair in tqdm(pairs, desc='Refining matched blocks', disable=not progress, ascii=True):
        features, own_times, masks = [], [], []
        spans = [pair[key] for key in ('teacher_start', 'teacher_end', 'student_start', 'student_end')]
        for track, lo, hi in ((teacher, *spans[:2]), (student, *spans[2:])):
            left, right = max(0., lo - .15), min(track['duration'], hi + .15)
            selected = (track['t'] >= left) & (track['t'] < right)
            times = track['t'][selected]
            interior = (times >= lo) & (times < hi)
            features.append(Feat(track['x'][selected], times - left, right - left, (0., right - left)))
            own_times.append(times[interior])
            masks.append(interior)
        if not all(mask.any() for mask in masks):
            pair.update(accepted=False, rejection='no feature frames inside block')
            continue
        evidence = rt.model(*features)[0].cpu().numpy()
        evidence = evidence[np.ix_(masks[0], masks[1])]
        at, bt, support, quality = refine_anchors(evidence, *own_times, spans, settings.maximum_stretch)
        accepted = support >= settings.minimum_refinement_support and quality >= .45
        pair.update(teacher_anchors=at, student_anchors=bt, quality=quality,
            refinement_support=support, accepted=accepted,
            rejection=None if accepted else 'weak within-block acoustic support')
    regions = continuous_regions(pairs)
    diagnostics = {'enabled': True, 'mode': 'audio_only_predicted_blocks', 'method': 'dual-cvec',
        'decoder': VERSION, 'tifa_used': False, 'asr_used_for_alignment': False,
        'segmentation_source': 'independent predicted onset/offset probabilities with energy gating',
        'boundary_guidance': 'explicit segmentation before block matching',
        'matching_features': 'five temporal ContentVec pools plus adjacent acoustic context',
        'frame_alignment_used_to_select_blocks': False,
        'within_block_refinement': 'trained AAFA acoustic scores and endpoint-constrained DTW',
        'boundary_soft_score_weight': 0., 'teacher_blocks': len(teacher_blocks),
        'student_blocks': len(student_blocks), 'proposed_block_matches': len(pairs),
        'accepted_block_matches': sum(pair['accepted'] for pair in pairs),
        'merged_block_matches': sum(pair['accepted'] and
            max(pair['teacher_indices'][1] - pair['teacher_indices'][0],
                pair['student_indices'][1] - pair['student_indices'][0]) > 1 for pair in pairs),
        'alignment_elapsed_seconds': time.perf_counter() - started, 'settings': asdict(settings), **statistics}
    plan = worker.make_plan(teacher['duration'], student['duration'], regions, diagnostics)
    # Whole accepted intervals are block-supported hypotheses. They do not imply
    # every interior frame had independent evidence or a measured correct match.
    plan['metrics'].update(teacher_unit_count=len(teacher_blocks), student_unit_count=len(student_blocks),
                          supported_duration=sum(r['teacher_end'] - r['teacher_start'] for r in regions))
    plan['policy']['alignment'] = VERSION
    plan['policy']['missing_material'] = 'unmatched blocks remain unmapped; no cross-gap interpolation'
    plan['warnings'].append('Experimental predicted-block coverage is not manually verified timing accuracy; '
                            'block acceptance extends mapping through weak interiors.')
    return plan, {'teacher_blocks': teacher_blocks, 'student_blocks': student_blocks, 'pairs': pairs}
