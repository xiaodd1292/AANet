"""Shared image retrieval protocol. Inputs are distances, not identity-filtered candidates."""
import numpy as np


def evaluate(distances, query_ids, gallery_ids, query_cameras, gallery_cameras):
    distances = np.asarray(distances, dtype=np.float32)
    qi, gi, qc, gc = [np.asarray(x) for x in
                      (query_ids, gallery_ids, query_cameras, gallery_cameras)]
    if distances.shape != (len(qi), len(gi)) or not len(qi) or not len(gi):
        raise ValueError("Invalid distance matrix dimensions")
    if len(qc) != len(qi) or len(gc) != len(gi) or not np.isfinite(distances).all():
        raise ValueError("Invalid metadata or nonfinite distance")
    ap, inp, ranks = [], [], []
    for i, row in enumerate(distances):
        order = np.argsort(row, kind="stable")
        order = order[~((gi[order] == qi[i]) & (gc[order] == qc[i]))]
        positions = np.flatnonzero(gi[order] == qi[i]) + 1
        if not len(positions):
            raise ValueError(f"Query {i} has no cross-camera positive")
        ap.append(np.mean(np.arange(1, len(positions) + 1) / positions))
        inp.append(len(positions) / positions[-1])
        ranks.append([float(positions[0] <= k) for k in (1, 5, 10)])
    cmc = np.mean(ranks, axis=0, dtype=np.float64) * 100
    return {"mAP": float(np.mean(ap) * 100), "mINP": float(np.mean(inp) * 100),
            **{f"Rank-{k}": float(v) for k, v in zip((1, 5, 10), cmc)},
            "valid_queries": len(qi), "total_queries": len(qi), "units": "percent"}
