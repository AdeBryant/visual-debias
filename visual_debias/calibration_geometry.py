"""Geometry-only identifiability preflight for overlap calibration.

No encoder, feature arrays, SciPy, or labels required. Connectivity is necessary
for a global additive field gauge, not evidence of conditioning or quality.
"""
from dataclasses import dataclass
import numpy as np
from .tile_api import _shape, neighboring_pairs
from .tile_consistency import overlap_indices

@dataclass(frozen=True)
class GridScene:
    scene_id: str
    canvas_shape: tuple[int, int]
    origins: tuple[tuple[int, int], ...]
    valid: np.ndarray | None = None

def plan_grid(tile_shape, scenes):
    """Report the exact unweighted support of the calibration solver graph.

    An edge joins the two local positions of a valid corresponding global patch.
    All local positions, including never constrained ones, count as vertices.
    A supplied boolean mask has the same meaning as in FeatureScene.
    Peak graph working memory is linear in the number of local positions plus
    a single overlap pair; no feature tensor or all-pairs adjacency is built.
    """
    h,w=_shape(tile_shape,2,"tile")
    if min(h,w)<1:raise ValueError("Invalid tile shape")
    n=h*w
    parent=[-1]*n  # negative size for root; otherwise parent index
    def find(a):
        while parent[a]>=0:
            if parent[parent[a]]>=0:parent[a]=parent[parent[a]]
            a=parent[a]
        return a
    def union(a,b):
        a,b=find(a),find(b)
        if a==b:return
        if parent[a]>parent[b]:a,b=b,a
        parent[a]+=parent[b];parent[b]=a
    full_shifts=set()
    seen=set();records=[];total_pairs=total_obs=0
    for scene in scenes:
        if not isinstance(scene.scene_id,str) or not scene.scene_id.strip() or scene.scene_id in seen:
            raise ValueError("Invalid or duplicate calibration scene ID")
        seen.add(scene.scene_id)
        H,W=_shape(scene.canvas_shape,2,"canvas")
        if H<h or W<w:raise ValueError("Tile exceeds canvas")
        origins=tuple(_shape(o,2,"origin") for o in scene.origins)
        if not origins or len(set(origins))!=len(origins):raise ValueError("Empty or duplicate tile origins")
        if any(y<0 or x<0 or y+h>H or x+w>W for y,x in origins):raise ValueError("Tile outside canvas")
        valid=None if scene.valid is None else np.asarray(scene.valid)
        if valid is not None and (valid.dtype!=np.bool_ or valid.shape!=(H,W)):
            raise ValueError("Valid mask must be boolean canvas grid")
        flat=None if valid is None else valid.ravel()
        pairs=observations=0
        for oa,ob in neighboring_pairs(origins,(h,w)):
            a,b,p=overlap_indices(oa,ob,(h,w),(H,W))
            if flat is not None:
                mask=flat[p];count=int(mask.sum())
            else:count=len(a)
            if not count:continue
            pairs+=1;observations+=count
            shift=(ob[0]-oa[0],ob[1]-oa[1])
            if shift in full_shifts:continue
            if count==len(a):full_shifts.add(shift)
            elif flat is not None:a,b=a[mask],b[mask]
            for i,j in zip(a.tolist(),b.tolist()):union(i,j)
        records.append({"scene_id":scene.scene_id,"tile_count":len(origins),
                        "overlap_pairs":pairs,"matched_observations":observations})
        total_pairs+=pairs;total_obs+=observations
    if not records:raise ValueError("No calibration scenes")
    sizes=[-value for value in parent if value<0]
    singleton=sum(s==1 for s in sizes)
    unfit=[r["scene_id"] for r in records if r["matched_observations"]==0]
    connected=len(sizes)==1 and total_obs>0
    warnings=[]
    if unfit:warnings.append("These scenes have no valid overlaps and TileCalibrator.add would reject them: "+", ".join(unfit))
    if not connected:warnings.append("Global field is underdetermined: add staggered calibration positions or valid overlapping scenes; applying a previously calibrated field is unaffected.")
    warnings.append("Connectivity is necessary, not sufficient: it does not measure graph conditioning, context effects, or retrieval efficacy.")
    return {"tile_shape":[h,w],"vertices":n,"components":len(sizes),
            "min_component":min(sizes),"max_component":max(sizes),
            "isolated_positions":singleton,"constrained_positions":n-singleton,
            "matched_observations":total_obs,"overlap_pairs":total_pairs,
            "connected":connected,"ready_for_calibration":connected and not unfit,
            "scenes":records,"warnings":warnings}
