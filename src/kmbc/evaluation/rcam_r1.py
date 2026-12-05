"""R1 fixed-reader projection and descriptive diagnostics, with no estimator fit."""
import numpy as np
import torch


def export_scale_scores(reader, features, *, codec_id):
    """Recover unweighted q using saved weights and preserve baseline FP32 math.

    All returned arrays are key-conditioned/private. Bundle/key fingerprints must
    be checked by the caller before loading the immutable Reader.
    """
    if reader.codec_id != codec_id or reader.branch != "hard":
        raise ValueError("R1 requires the matching hard-reader codec")
    if [s.index for s in reader.scales] != [0,1,2] or not np.isfinite(reader.bias):
        raise ValueError("R1 requires ordered scales 0/1/2 and a finite bias")
    weights = np.array([s.weight for s in reader.scales],dtype=np.float64)
    if not np.isfinite(weights).all() or (weights<=0).any():
        raise ValueError("Scale weights must be finite and strictly positive")
    zs, directions = [], []
    n = None
    for s in reader.scales:
        if s.rows is not None or len(s.mean)!=32 or s.direction.shape!=(32,):
            raise ValueError("R1 requires Reader A and 32 retained F0 channels per scale")
        if len(features)<=s.index:
            raise ValueError("Missing scale features")
        f = features[s.index]
        if f.names!=s.names or f.invalid!=s.invalid or f.values.ndim!=2 or f.values.shape[1]!=len(s.mask):
            raise ValueError("Feature schema mismatch")
        x = f.values.float()
        if len(x)<1 or (n is not None and len(x)!=n) or not torch.isfinite(x).all():
            raise ValueError("Expected aligned, finite feature rows")
        n = len(x)
        if not torch.isfinite(s.mean).all() or not torch.isfinite(s.std).all() or (s.std<=0).any():
            raise ValueError("Invalid frozen normalization")
        if not torch.isfinite(s.direction).all():
            raise ValueError("Invalid carrier")
        z = (x[:,s.mask.to(x.device)]-s.mean.to(x))/s.std.to(x)
        zs.append(z.detach().cpu().double().numpy())
        directions.append(s.direction.to(x).detach().cpu().double().numpy())
    weighted = reader.contributions(features).detach().cpu().double().numpy()
    # Division by the stored scalar is essential for nonuniform baseline weights.
    q = weighted/weights
    actual = reader.score(features).detach().cpu().double().numpy()
    reconstructed = reader.bias+q@weights
    z = np.stack(zs,axis=1); directions = np.stack(directions)
    direct = np.einsum('nsc,sc->ns',z,directions)
    return {"q":q,"z":z,"directions":directions,"weights":weights,
            "baseline_scores":actual,"reconstructed_scores":reconstructed,
            "replay_max_abs_error":float(np.max(np.abs(actual-reconstructed))),
            "projection_max_abs_error":float(np.max(np.abs(q-direct))),
            "replay_pass":bool(np.allclose(actual,reconstructed,atol=1e-6,rtol=1e-6)
                               and np.allclose(q,direct,atol=1e-6,rtol=1e-6))}


def energy(e):
    e = np.asarray(e,dtype=np.float64)
    if e.ndim!=1 or not np.isfinite(e).all() or (e<0).any():
        raise ValueError("Energy must be a finite nonnegative vector")
    total = float(e.sum())
    if total==0:
        return {"H":None,"d_eff":None}
    p = e/total
    return {"H":float(p.max()),"d_eff":float(1/(p@p))}


def _distribution(e):
    results = [energy(row) for row in e]
    valid = [r for r in results if r['H'] is not None]
    h = [r['H'] for r in valid]; d = [r['d_eff'] for r in valid]
    return {"valid":len(valid),"undefined":len(results)-len(valid),
            "H":dict(zip(('median','p95','p99'),np.percentile(h,[50,95,99]).tolist())) if h else None,
            "d_eff":dict(zip(('median','p05','p01'),np.percentile(d,[50,5,1]).tolist())) if d else None}


def _cov_summary(cov):
    rank = int(np.linalg.matrix_rank(cov))
    values = np.linalg.eigvalsh(cov)
    return {"rank":rank,"eigenvalues":values.tolist(),
            "condition_number":float(np.linalg.cond(cov)) if rank==len(cov) else None,
            "condition_status":"FULL_RANK" if rank==len(cov) else "SINGULAR"}


def diagnose(z,directions,weights):
    """Energy/covariance on a declared cohort only. No whitening or new weights."""
    z,directions,weights = (np.asarray(x,dtype=np.float64) for x in (z,directions,weights))
    if (z.ndim!=3 or z.shape[1:]!=(3,32) or len(z)<2 or directions.shape!=(3,32)
            or weights.shape!=(3,) or not all(np.isfinite(x).all() for x in (z,directions,weights))
            or (weights<=0).any()):
        raise ValueError("Expected finite [N>=2,3,32] features, carriers and positive weights")
    a = z*directions*weights[:,None]
    e = (a*a).mean(0)
    centered = a-a.mean(0)
    flat = z.reshape(len(z),96)
    cov = np.cov(flat,rowvar=False,ddof=1)
    b = (weights[:,None]*directions).ravel()
    q = np.einsum('nsc,sc->ns',z,directions)
    c = np.cov(q,rowvar=False,ddof=1)
    projected = np.einsum('sc,sctd,td->st',directions,cov.reshape(3,32,3,32),directions)
    vd = float((b*b)@np.diag(cov)); vt = float(b@cov@b)
    vb = sum(float(b[32*s:32*(s+1)]@cov[32*s:32*(s+1),32*s:32*(s+1)]@b[32*s:32*(s+1)]) for s in range(3))
    return {"n":len(z),"ddof":1,"scope":"descriptive diagnostics only; no RCAM estimator fit",
            "energy":energy(e.ravel()),"scale_energy":[energy(row) for row in e],
            "energy_centered":energy((centered*centered).mean(0).ravel()),
            "image_energy":_distribution((a*a).reshape(len(z),96)),
            "image_scale_energy":[_distribution(a[:,s,:]**2) for s in range(3)],
            "variance":{"diag":vd,"intra":vb-vd,"inter":vt-vb,"total":vt,
                        "score_sample_variance":float(np.var(q@weights,ddof=1)),
                        "R_cov":vt/vd if vd>0 else None},
            "covariance96":_cov_summary(cov),"covariance3":_cov_summary(c),
            "score_covariance":c.tolist(),"score_mean":q.mean(0).tolist(),
            "score_std":q.std(0,ddof=1).tolist(),
            "covariance_projection_max_abs_error":float(np.max(np.abs(c-projected)))}
