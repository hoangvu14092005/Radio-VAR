"""Validate an R1 post-RGB cache, replay the frozen Reader and diagnose hard32.

The output is private. R2, new thresholds, whitening, weight fitting and training
are deliberately absent from this command.
"""
import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

from kmbc.evaluation.rcam_r0 import audit_bundle, canonical_hash, file_hash, read_json
from kmbc.evaluation.rcam_r1 import export_scale_scores, diagnose
from kmbc.features.base import FeatureVector
from kmbc.features.feature_bank import FeatureBank
from kmbc.reader.serialization import load_reader
from kmbc.utils.logging import write_json


def check(root, cache, output):
    torch.set_num_threads(2)
    root, cache, output = (Path(x).resolve() for x in (root,cache,output))
    if not output.is_relative_to(root/'outputs'):
        raise ValueError("R1 receipts must stay under private outputs")
    cfg = read_json(root/'configs/rcam_r0.json')
    paths = {k:root/v for k,v in cfg['inputs'].items()}
    watched = ('bundle','key','lock','fit_plan','baseline_roles','rcam_ledger','baseline_assets')
    frozen_before = {k:file_hash(paths[k]) for k in watched}
    roles = read_json(paths['baseline_roles'])
    ledger = read_json(paths['rcam_ledger'])
    lock = read_json(paths['lock'])
    if (ledger['baseline_roles_sha256']!=canonical_hash(roles)
            or ledger['baseline_assets_sha256']!=frozen_before['baseline_assets']
            or ledger['codec_id']!=cfg['expected_codec'] or ledger['profile']!=cfg['expected_profile']
            or lock['reader_bundle_sha256']!=frozen_before['bundle']
            or lock['fit_plan_sha256']!=frozen_before['fit_plan']
            or lock['source_revision']!=cfg['expected_fit_revision']):
        raise ValueError("Frozen lock/ledger/recovery registry mismatch")
    audit_bundle(paths['bundle'],paths['key'],expected_hash=cfg['expected_bundle_sha256'],
                 expected_codec=cfg['expected_codec'])
    original = {r['id']:(role,r) for role,rows in roles.items() for r in rows}
    registry = read_json(paths['baseline_assets'])
    rgb_hashes = {r['id']:r['rgb_sha256'] for r in registry['entries']}
    bundle = read_json(paths['bundle'])
    if file_hash(paths['bundle'])!=cfg['expected_bundle_sha256']:
        raise ValueError("Frozen baseline bundle mismatch")
    hard_path = paths['bundle'].parent/bundle['hard']
    if file_hash(hard_path)!=bundle['hard_hash']:
        raise ValueError("Frozen hard Reader mismatch")
    frozen_before['hard_reader'] = file_hash(hard_path)
    hard = load_reader(hard_path)
    execution = read_json(cache/'execution.json')
    runtime = read_json(cache/'reencode_summary.json')
    fit_runtime = read_json(paths['lock'].parent/'stage3_result/stage3_reader/reader_summary.json')
    if (execution['status']!='COMPLETE' or execution['reencoded']!=376
            or runtime['status']!='PASS_REENCODE' or runtime['n']!=376
            or runtime['repeat_check']['bit_mismatches']!=0
            or runtime['torch']!=fit_runtime['torch'] or runtime['python']!=fit_runtime['python']):
        raise ValueError("Encoding execution, repeatability or baseline software version mismatch")
    if (runtime['train_m1']!='NOT_EXECUTED' or runtime['train_m2']!='NOT_EXECUTED'
            or runtime['R2']!='NOT_EXECUTED' or execution['R2_executed'] is not False):
        raise ValueError("Cache execution exceeded the authorized R1-only scope")
    meta = read_json(cache/'cache_manifest.private.json')
    if (meta['origin']!='post-rgb-encode' or meta['codec_id']!=hard.codec_id
            or meta['baseline_bundle_sha256']!=cfg['expected_bundle_sha256']
            or meta['roles_sha256']!=canonical_hash(roles)
            or meta['source_revision']!=cfg['expected_fit_revision']
            or meta['encoder_dtype']!='fp32' or meta['outer_autocast'] is not False):
        raise ValueError("Post-RGB cache provenance mismatch")
    model = read_json(root/'manifests/checkpoints.json')['files'][1]
    if meta['vae_sha256']!=model['sha256']:
        raise ValueError("VAE checkpoint mismatch")
    archives = {'codes':cache/'post_rgb_codes.private.zip', 'features':cache/'post_rgb_features.private.npz'}
    for field,digest in (('codes','archive_sha256'),('features','feature_cache_sha256')):
        if file_hash(archives[field])!=meta[digest]:
            raise ValueError("Post-RGB cache checksum mismatch")
    with np.load(archives['features'],allow_pickle=False) as payload:
        ids,labels,features = payload['ids'].tolist(),payload['roles'].tolist(),payload['features'].copy()
    if (len(ids)!=376 or len(set(ids))!=376 or set(ids)!=set(original)
            or features.shape!=(376,13,32) or not np.isfinite(features).all()):
        raise ValueError("Post-RGB cache coverage or feature shape mismatch")
    entries = {r['id']:r for r in meta['entries']}
    if len(meta['entries'])!=376 or set(entries)!=set(ids):
        raise ValueError("Cache manifest coverage mismatch")
    bank = FeatureBank(('F0',))
    max_feature_error = 0.
    import hashlib
    with zipfile.ZipFile(archives['codes']) as z:
        members = [r['codes_member'] for r in meta['entries']]
        if len(set(members))!=376 or sorted(z.namelist())!=sorted(members):
            raise ValueError("Code archive has missing, duplicate or unexpected members")
        for i,(sid,label) in enumerate(zip(ids,labels,strict=True)):
            role,row = original[sid]; entry = entries[sid]
            if (role!=label or entry['role']!=role or entry['group']!=row['group']
                    or entry['seed']!=row['seed'] or entry['rgb_sha256']!=rgb_hashes[sid]):
                raise ValueError("Sample identity/provenance mismatch")
            raw = z.read(entry['codes_member'])
            if hashlib.sha256(raw).hexdigest()!=entry['codes_sha256']:
                raise ValueError("Code member checksum mismatch")
            with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
                if set(arrays.files)!={f'scale_{s}' for s in range(13)}:
                    raise ValueError("Code scale coverage mismatch")
                for s,width in enumerate((1,2,4,6,8,12,16,20,24,32,40,48,64)):
                    bits = arrays[f'scale_{s}']
                    if (bits.dtype!=np.uint8 or bits.shape!=(1,width,width,32)
                            or not ((bits==0)|(bits==1)).all()):
                        raise ValueError("Expected binary baseline codec grids")
                codes = [torch.from_numpy(arrays[f'scale_{s}'].copy()) for s in range(13)]
            extracted = np.stack([v.values[0].numpy() for v in bank.extract(codes)])
            max_feature_error = max(max_feature_error,float(np.max(np.abs(extracted-features[i]))))
    # Cross-platform FP32 reductions can differ by ulps at non-power-of-two grids.
    # Use the same predeclared 1e-6 tolerance as the projection/replay contract.
    if max_feature_error>1e-6:
        raise ValueError("Cached features differ from post-RGB bits")
    hard_ids = np.flatnonzero(np.array(labels)=='hard')
    threshold_ids = np.flatnonzero(np.array(labels)=='threshold')
    if len(hard_ids)!=32 or len(threshold_ids)!=100:
        raise ValueError("Frozen baseline calibration role counts mismatch")
    def vectors(indices):
        return [FeatureVector(torch.from_numpy(features[indices,s,:]),tuple(f'mean:{c}' for c in range(32)))
                for s in range(13)]
    mean_errors, std_errors = [], []
    for s in hard.scales:
        values = torch.from_numpy(features[hard_ids,s.index,:]).double()
        mean_errors.append(float((values.mean(0)-s.mean).abs().max()))
        std_errors.append(float((values.std(0,unbiased=True)-s.std).abs().max()))
    # Reproduce existing threshold anchors; never fit or write a new threshold.
    with torch.no_grad():
        scores = hard.score(vectors(threshold_ids)).numpy()
        projected = export_scale_scores(hard,vectors(hard_ids),codec_id=meta['codec_id'])
    threshold_error = abs(float(scores.max())-bundle['threshold']['value'])
    threshold_std_error = abs(float(scores.std(ddof=1))-bundle['calibration_std'])
    anchors_pass = max(mean_errors+std_errors+[threshold_error,threshold_std_error])<=1e-6
    baseline = diagnose(projected['z'],projected['directions'],projected['weights'])
    alternative = diagnose(projected['z'],projected['directions'],np.array([1/6,1/3,1/2]))
    invariance_error = max(abs(a[k]-b[k]) for a,b in zip(baseline['scale_energy'],alternative['scale_energy'])
                           for k in ('H','d_eff') if a[k] is not None)
    variance = baseline['variance']
    decomposition_error = abs(variance['diag']+variance['intra']+variance['inter']-variance['score_sample_variance'])
    passed = (anchors_pass and projected['replay_pass'] and invariance_error<=1e-10
              and decomposition_error<=1e-10 and baseline['covariance_projection_max_abs_error']<=1e-10)
    frozen_after = {k:file_hash(paths[k]) for k in watched}
    frozen_after['hard_reader'] = file_hash(hard_path)
    if frozen_before!=frozen_after:
        raise ValueError("Frozen baseline input changed")
    projection_check = {'stage':'R1','status':'PASS' if projected['replay_pass'] else 'FAIL',
        'cohort':'original hard calibration 32 only, in-sample descriptive diagnostics',
        'n':32,'scales':[0,1,2], 'feature_cache_origin':'post-rgb-encode',
        'baseline_bundle_sha256':cfg['expected_bundle_sha256'],
        'score_replay_max_abs_error':projected['replay_max_abs_error'],
        'q_direct_projection_max_abs_error':projected['projection_max_abs_error'],
        'hard_mean_max_abs_by_scale':mean_errors,'hard_std_max_abs_by_scale':std_errors,
        'threshold_max_abs_error':threshold_error,'threshold_std_abs_error':threshold_std_error,
        'baseline_anchors_pass':anchors_pass,'replay_atol':1e-6,'replay_rtol':1e-6}
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'projection_check.json',projection_check,private=True)
    write_json(output/'diagnostics.private.json',baseline,private=True)
    np.savez_compressed(output/'q_hard32.private.npz',q=projected['q'],z=projected['z'],ids=np.array(ids)[hard_ids])
    result = {'stage':'R1','status':'PASS' if passed else 'FAIL','cache_rows_verified':376,
        'cache_feature_max_abs_error':max_feature_error,'diagnostic_rows':32,
        'cache_feature_parity_atol':1e-6,
        'torch_num_threads':2,
        'diagnostic_role':'hard','in_sample':True,'projection_check':projection_check,
        'variance_decomposition_abs_error':decomposition_error,'within_scale_invariance_abs_error':invariance_error,
        'frozen_inputs_unchanged':True,'key_carrier_match':True,
        'lock_ledger_registry_binding':'PASS','whitening':'NOT_EXECUTED','new_weights':'NOT_FIT',
        'M1_training':'NOT_EXECUTED','M2_training':'NOT_EXECUTED','R2_executed':False,
        'heldout_role_policy':'other roles cached only; threshold100 anchors reproduce frozen state, no retuning',
        'checked_at':datetime.now(timezone.utc).isoformat(),
        'checker_sha256':file_hash(__file__),'projection_module_sha256':file_hash(Path(sys.modules[export_scale_scores.__module__].__file__))}
    write_json(output/'r1_result.json',result,private=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = check(args.root,args.cache,args.output)
    print(json.dumps({k:result[k] for k in ('stage','status','cache_rows_verified','diagnostic_rows','R2_executed')}))
    raise SystemExit(0 if result['status']=='PASS' else 1)
