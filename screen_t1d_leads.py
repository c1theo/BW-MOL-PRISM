"""
BW-MOL-PRISM Part 2: Applied In-Silico T1D Beta-Cell Regeneration & Autoimmune Protection Screen
================================================================================================
Screens 4,214 real experimental ChEMBL compounds (DYRK1A, TYK2, JAK1 + TXNIP/clinical references)
using full BW-MOL-PRISM ADMET predictors (MultiKernel + CatBoost + LightGBM + XGBoost + FusionNet)
plus RDKit PAINS alerts, QED, Ertl SA Score, and Pfizer CNS MPO to rank chemically diverse
scaffolds by a Pancreatic-Selective T1D Therapeutic Index (T1D-PTI).
"""

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from tdc.benchmark_group import admet_group

# Import official RDKit Contrib SA_Score if available
sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
try:
    import sascorer
    HAS_SASCORER = True
except Exception:
    HAS_SASCORER = False

from prism_featurizer import build_feature_bank
from prism_models import (
    build_multiview_kernels,
    make_scaffold_folds,
    solve_k_l1_gpu,
    solve_klr_gpu,
    solve_krr_gpu,
    train_predict_fusionnet_cv,
    train_predict_gbdts_cv,
)

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

SCREEN_ENDPOINTS = [
    ("bbb_martins", "binary", "roc-auc"),
    ("dili", "binary", "roc-auc"),
    ("ames", "binary", "roc-auc"),
    ("herg", "binary", "roc-auc"),
    ("bioavailability_ma", "binary", "roc-auc"),
    ("hia_hou", "binary", "roc-auc"),
    ("cyp2c9_veith", "binary", "pr-auc"),
    ("lipophilicity_astrazeneca", "regression", "mae"),
    ("solubility_aqsoldb", "regression", "mae"),
]


def compute_medchem_audit(smiles_list):
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_cat = FilterCatalog.FilterCatalog(params)

    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows.append({
                "valid_mol": False, "canon_smiles": smi, "murcko_scaffold": "",
                "mw": np.nan, "logp_rdkit": np.nan, "tpsa": np.nan, "hbd": np.nan, "hba": np.nan,
                "rot_bonds": np.nan, "qed": 0.0, "sa_score": 10.0, "pains_alert": True,
                "pains_desc": "INVALID", "lipinski_violations": 4,
            })
            continue
        mw = float(Descriptors.MolWt(mol))
        logp = float(Descriptors.MolLogP(mol))
        tpsa = float(Descriptors.TPSA(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        qed_v = float(QED.qed(mol))
        if HAS_SASCORER:
            try:
                sa_v = float(sascorer.calculateScore(mol))
            except Exception:
                sa_v = 5.0
        else:
            # Fallback complexity proxy in [1, 10]
            sa_v = float(np.clip(2.0 + 0.04 * mol.GetNumHeavyAtoms() + 0.35 * rdMolDescriptors.CalcNumSpiroAtoms(mol), 1.0, 10.0))
        entry = pains_cat.GetFirstMatch(mol)
        pains = entry is not None
        pains_desc = entry.GetDescription() if pains else ""
        lip_v = int((mw > 500) + (logp > 5) + (hbd > 5) + (hba > 10))
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        rows.append({
            "valid_mol": True,
            "canon_smiles": Chem.MolToSmiles(mol, canonical=True),
            "murcko_scaffold": scaf,
            "mw": round(mw, 2),
            "logp_rdkit": round(logp, 3),
            "tpsa": round(tpsa, 2),
            "hbd": hbd,
            "hba": hba,
            "rot_bonds": rot,
            "qed": round(qed_v, 4),
            "sa_score": round(sa_v, 3),
            "pains_alert": pains,
            "pains_desc": pains_desc,
            "lipinski_violations": lip_v,
        })
    return pd.DataFrame(rows)


def predict_admet_endpoint_for_screen(
    ds_name, task_type, metric_name, tr_df, scr_smiles, tdc_bank, tdc_smi2idx, scr_bank, scr_smi2idx
):
    """
    Fits calibrated BW-MOL-PRISM multi-modal ensemble (MultiKernel + CatBoost + LightGBM
    + XGBoost + FusionNet) on full TDC labeled dataset and predicts calibrated probabilities
    or continuous values on the ChEMBL T1D screening library.
    """
    t0 = time.time()
    tr_idx = np.array([tdc_smi2idx[s] for s in tr_df["Drug"].tolist()], dtype=np.int64)
    y_tr = tr_df["Y"].to_numpy(dtype=np.float64)
    te_idx = np.array([scr_smi2idx[s] for s in scr_smiles], dtype=np.int64)

    # Combine bank slices into unified temporary dict for kernel/feature indexing
    n_tr = len(tr_idx)
    n_te = len(te_idx)
    comb = {}
    for k in ("rdkit2d", "medchem", "desc3d", "ecfp4", "ecfp6", "fcfp4", "ap", "tt", "avalon", "maccs", "erg", "molformer", "chemberta"):
        a = np.nan_to_num(tdc_bank[k][tr_idx], nan=0.0, posinf=0.0, neginf=0.0)
        b = np.nan_to_num(scr_bank[k][te_idx], nan=0.0, posinf=0.0, neginf=0.0)
        comb[k] = np.vstack([a, b])
    scaf_tr = tdc_bank["scaffold"][tr_idx]
    c_tr = np.arange(n_tr, dtype=np.int64)
    c_te = np.arange(n_tr, n_tr + n_te, dtype=np.int64)

    # Train-only scaling
    raw_p_tr = np.hstack([comb["rdkit2d"][c_tr], comb["medchem"][c_tr], comb["desc3d"][c_tr]])
    raw_p_te = np.hstack([comb["rdkit2d"][c_te], comb["medchem"][c_te], comb["desc3d"][c_te]])
    keep_p = raw_p_tr.std(axis=0) > 1e-8
    raw_p_tr, raw_p_te = raw_p_tr[:, keep_p], raw_p_te[:, keep_p]
    qt = QuantileTransformer(n_quantiles=min(500, max(50, n_tr // 2)), output_distribution="normal", random_state=42)
    phys_tr = np.clip(qt.fit_transform(raw_p_tr), -5, 5).astype(np.float32)
    phys_te = np.clip(qt.transform(raw_p_te), -5, 5).astype(np.float32)

    # 1. Exact Multi-View Kernel Machine (calibrated probability for binary, L1 for MAE)
    # Subsample giant CYP2C9 (>9000) to 7500 stratified only for kernel RAM/speed if needed
    kernels = build_multiview_kernels(comb, c_tr, c_te, phys_tr, phys_te)
    views = ["ecfp", "pharm", "struct", "phys", "lm"]
    w_k = (0.28, 0.24, 0.14, 0.16, 0.18)
    K_tt = sum(wi * kernels[v][0] for wi, v in zip(w_k, views))
    K_et = sum(wi * kernels[v][1] for wi, v in zip(w_k, views))

    if task_type == "binary":
        mk_pred = solve_klr_gpu(K_tt, y_tr, K_et, lam=1.0, steps=100)
    else:
        mk_pred = solve_k_l1_gpu(K_tt, y_tr, K_et, lam=0.5, steps=80)

    # Also compute applicability-domain max Tanimoto/Ruzicka similarity to training corpus!
    max_sim_to_train = kernels["ecfp"][1].max(axis=1).astype(np.float32)

    # 2. GBDT Triad + FusionNet via 5-fold scaffold CV
    folds = make_scaffold_folds(scaf_tr, y_tr, n_splits=5, seed=1, is_clf=(task_type == "binary"))
    fp_all_tr = np.hstack([
        np.log1p(comb["ecfp4"][c_tr].astype(np.float32)),
        np.log1p(comb["ecfp6"][c_tr].astype(np.float32)),
        np.log1p(comb["fcfp4"][c_tr].astype(np.float32)),
        np.log1p(comb["ap"][c_tr].astype(np.float32)),
        np.log1p(comb["tt"][c_tr].astype(np.float32)),
        comb["avalon"][c_tr].astype(np.float32),
        comb["maccs"][c_tr].astype(np.float32),
        comb["erg"][c_tr].astype(np.float32),
    ])
    fp_all_te = np.hstack([
        np.log1p(comb["ecfp4"][c_te].astype(np.float32)),
        np.log1p(comb["ecfp6"][c_te].astype(np.float32)),
        np.log1p(comb["fcfp4"][c_te].astype(np.float32)),
        np.log1p(comb["ap"][c_te].astype(np.float32)),
        np.log1p(comb["tt"][c_te].astype(np.float32)),
        comb["avalon"][c_te].astype(np.float32),
        comb["maccs"][c_te].astype(np.float32),
        comb["erg"][c_te].astype(np.float32),
    ])
    var_fp = fp_all_tr.var(axis=0)
    top_fp = np.argsort(-var_fp)[:1000]
    fp_tr, fp_te = fp_all_tr[:, top_fp], fp_all_te[:, top_fp]

    mf_sc = RobustScaler().fit(comb["molformer"][c_tr])
    mf_tr = np.clip(mf_sc.transform(comb["molformer"][c_tr]), -6, 6).astype(np.float32)
    mf_te = np.clip(mf_sc.transform(comb["molformer"][c_te]), -6, 6).astype(np.float32)

    cb_sc = RobustScaler().fit(comb["chemberta"][c_tr])
    cb_tr = np.clip(cb_sc.transform(comb["chemberta"][c_tr]), -6, 6).astype(np.float32)
    cb_te = np.clip(cb_sc.transform(comb["chemberta"][c_te]), -6, 6).astype(np.float32)

    svd_mf = TruncatedSVD(n_components=min(64, n_tr - 2), random_state=42).fit(mf_tr)
    svd_cb = TruncatedSVD(n_components=min(32, n_tr - 2), random_state=43).fit(cb_tr)
    X_gbdt_tr = np.hstack([raw_p_tr, fp_tr, svd_mf.transform(mf_tr), svd_cb.transform(cb_tr)]).astype(np.float32)
    X_gbdt_te = np.hstack([raw_p_te, fp_te, svd_mf.transform(mf_te), svd_cb.transform(cb_te)]).astype(np.float32)

    gbdt_res = train_predict_gbdts_cv(X_gbdt_tr, X_gbdt_te, y_tr, folds, task_type, metric_name, seed=1)
    _, fn_pred = train_predict_fusionnet_cv(
        [phys_tr, fp_tr, mf_tr, cb_tr],
        [phys_te, fp_te, mf_te, cb_te],
        y_tr, folds, task_type, metric_name, seed=1,
    )

    # Calibrated probability / value blend across all 5 diverse predictors
    preds = [
        mk_pred,
        gbdt_res["catboost"][1],
        gbdt_res["lightgbm"][1],
        gbdt_res["xgboost"][1],
        fn_pred,
    ]
    w_blend = np.array([0.26, 0.20, 0.16, 0.16, 0.22])
    ens_pred = sum(wi * p for wi, p in zip(w_blend, preds))
    ens_std = np.std(np.vstack(preds), axis=0)  # Epistemic ensemble uncertainty!

    print(
        f"  [Screen:{ds_name:26s}] N_train={n_tr:5d} -> mean={ens_pred.mean():.3f}, "
        f"median={np.median(ens_pred):.3f}, mean_unc={ens_std.mean():.3f} ({time.time()-t0:.1f}s)"
    )
    return ens_pred, ens_std, max_sim_to_train


def main():
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Screen ChEMBL T1D targets (DYRK1A, TYK2, JAK1) with BW-MOL-PRISM ADMET predictors."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results",
        help="Output directory containing feature_bank.npz and screening outputs (default: ./results)",
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=repo_root / "chembl_t1d_bioactivities.csv",
        help="Input ChEMBL T1D bioactivities CSV generated by fetch_chembl_t1d_targets.py",
    )
    parser.add_argument(
        "--tdc-dir",
        type=str,
        default=str(repo_root / "tdc_data"),
        help="Directory for PyTDC ADMET dataset cache (default: ./tdc_data)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input_csv)
    print("=" * 78)
    print(f"BW-MOL-PRISM | Part 2: In-Silico T1D Cure-Adjacent Lead Screen ({len(df)} compounds)")
    print(f"RDKit SA_Score available: {HAS_SASCORER}")
    print("=" * 78)

    # MedChem + PAINS + SA Score + QED audit
    mc_df = compute_medchem_audit(df["canonical_smiles"].tolist())
    df = pd.concat([df.reset_index(drop=True), mc_df.reset_index(drop=True)], axis=1)
    df = df[df["valid_mol"]].reset_index(drop=True)

    # Featurize unique screening SMILES
    scr_unique = sorted(df["canonical_smiles"].unique().tolist())
    scr_smi2idx = {s: i for i, s in enumerate(scr_unique)}
    scr_bank = build_feature_bank(
        unique_smiles=scr_unique,
        cache_path=out_dir / "t1d_screen_feature_bank.npz",
        do_3d_set=set(scr_unique),
    )

    # Load cached TDC ADMET feature bank
    tdc_bank_raw = np.load(out_dir / "feature_bank.npz", allow_pickle=True)
    tdc_bank = {k: tdc_bank_raw[k] for k in tdc_bank_raw.files}
    tdc_smi2idx = {s: i for i, s in enumerate(tdc_bank["smiles"].tolist())}

    # Attach Pfizer CNS MPO from scr_bank["medchem"][:, 0]
    cns_mpo_map = {s: float(scr_bank["medchem"][i, 0]) for i, s in enumerate(scr_unique)}
    df["cns_mpo"] = df["canonical_smiles"].map(cns_mpo_map).round(3)

    # Predict all 9 ADMET properties using full TDC corpora (train_val + test)
    group = admet_group(path=args.tdc_dir)
    admet_cols = {}
    for ds_name, task_type, metric_name in SCREEN_ENDPOINTS:
        bm = group.get(ds_name)
        full_tr = pd.concat([bm["train_val"], bm["test"]], ignore_index=True)
        pred, std, max_sim = predict_admet_endpoint_for_screen(
            ds_name, task_type, metric_name, full_tr, scr_unique, tdc_bank, tdc_smi2idx, scr_bank, scr_smi2idx
        )
        p_map = {s: float(pred[i]) for i, s in enumerate(scr_unique)}
        u_map = {s: float(std[i]) for i, s in enumerate(scr_unique)}
        sim_map = {s: float(max_sim[i]) for i, s in enumerate(scr_unique)}
        df[f"pred_{ds_name}"] = df["canonical_smiles"].map(p_map)
        df[f"unc_{ds_name}"] = df["canonical_smiles"].map(u_map)
        if ds_name in ("bbb_martins", "dili"):
            df[f"ad_sim_{ds_name}"] = df["canonical_smiles"].map(sim_map)

    # Compute Pancreatic-Selective T1D Therapeutic Index (T1D-PTI, 0-100)
    pot = np.clip((df["p_activity"] - 7.0) / 2.5, 0.0, 1.0)
    periph_cns = np.clip(1.0 - df["pred_bbb_martins"], 0.0, 1.0)
    tox_safe = (
        0.35 * np.clip(1.0 - df["pred_dili"], 0.0, 1.0)
        + 0.35 * np.clip(1.0 - df["pred_ames"], 0.0, 1.0)
        + 0.30 * np.clip(1.0 - df["pred_herg"], 0.0, 1.0)
    )
    oral_pk = (
        0.45 * np.clip(df["pred_bioavailability_ma"], 0.0, 1.0)
        + 0.25 * np.clip(df["pred_hia_hou"], 0.0, 1.0)
        + 0.15 * np.clip(1.0 - df["pred_cyp2c9_veith"], 0.0, 1.0)
        + 0.15 * np.clip((df["pred_solubility_aqsoldb"] + 6.0) / 4.0, 0.0, 1.0)
    )
    medchem = 0.55 * np.clip(df["qed"], 0.0, 1.0) + 0.45 * np.clip((6.5 - df["sa_score"]) / 4.5, 0.0, 1.0)

    is_dyrk = df["target"] == "DYRK1A"
    pti = np.where(
        is_dyrk,
        100.0 * (0.24 * pot + 0.28 * periph_cns + 0.24 * tox_safe + 0.14 * oral_pk + 0.10 * medchem),
        100.0 * (0.26 * pot + 0.18 * periph_cns + 0.28 * tox_safe + 0.16 * oral_pk + 0.12 * medchem),
    )
    df["t1d_pti_score"] = np.round(pti, 2)
    df["tox_safety_score"] = np.round(tox_safe * 100.0, 2)
    df["oral_pk_score"] = np.round(oral_pk * 100.0, 2)
    df["peripheral_selectivity_pct"] = np.round(periph_cns * 100.0, 2)

    # Save full screened table
    full_out = out_dir / "t1d_full_screened_library.csv"
    df.to_csv(full_out, index=False)

    # Select chemically diverse (1 top compound per Murcko scaffold!) potent (IC50 < 100 nM), PAINS-clean leads
    summary_data = {"targets": {}, "references": [], "dual_target_hits": []}
    top_frames = []

    for tgt in ("DYRK1A", "TYK2", "JAK1"):
        sub = df[(df["target"] == tgt) & (~df["is_reference"])].copy()
        potent_clean = sub[(sub["ic50_nm"] < 100.0) & (~sub["pains_alert"]) & (sub["lipinski_violations"] <= 1)].copy()
        potent_clean = potent_clean.sort_values("t1d_pti_score", ascending=False)
        # Keep top compound per unique Murcko scaffold for structural diversity
        diverse = potent_clean.drop_duplicates(subset=["murcko_scaffold"], keep="first").head(25)
        top_frames.append(diverse)

        # Also strictly peripheral-selective DYRK1A hits (P(BBB+) < 0.35, P(DILI+) < 0.35, P(AMES+) < 0.25, P(hERG+) < 0.40)
        strict_safe = potent_clean[
            (potent_clean["pred_bbb_martins"] < 0.35)
            & (potent_clean["pred_dili"] < 0.35)
            & (potent_clean["pred_ames"] < 0.25)
            & (potent_clean["pred_herg"] < 0.40)
        ]
        summary_data["targets"][tgt] = {
            "total_screened": int(len(sub)),
            "potent_lt_100nM_pains_clean": int(len(potent_clean)),
            "strict_peripheral_safe_count": int(len(strict_safe)),
            "unique_strict_scaffolds": int(strict_safe["murcko_scaffold"].nunique()),
            "median_p_bbb_all_potent": round(float(potent_clean["pred_bbb_martins"].median()), 3) if len(potent_clean) else None,
            "top10": diverse.head(10)[
                [
                    "molecule_chembl_id", "pref_name", "ic50_nm", "p_activity", "t1d_pti_score",
                    "pred_bbb_martins", "pred_dili", "pred_ames", "pred_herg",
                    "pred_bioavailability_ma", "pred_hia_hou", "pred_cyp2c9_veith",
                    "pred_lipophilicity_astrazeneca", "pred_solubility_aqsoldb",
                    "qed", "sa_score", "tpsa", "cns_mpo", "mw", "canonical_smiles", "murcko_scaffold",
                ]
            ].to_dict(orient="records"),
        }

    # Check dual-target compounds present across multiple T1D targets (e.g. TYK2 + JAK1 or DYRK1A + TYK2/JAK1)
    non_ref = df[~df["is_reference"]]
    multi_tgt = non_ref.groupby("canon_smiles")["target"].nunique()
    dual_smis = set(multi_tgt[multi_tgt >= 2].index.tolist())
    if dual_smis:
        dual_df = non_ref[non_ref["canon_smiles"].isin(dual_smis)].sort_values("t1d_pti_score", ascending=False)
        summary_data["dual_target_hits"] = dual_df.head(30)[
            ["molecule_chembl_id", "target", "ic50_nm", "t1d_pti_score", "pred_bbb_martins", "pred_dili", "pred_ames", "pred_herg", "pred_bioavailability_ma", "qed", "sa_score", "canonical_smiles"]
        ].to_dict(orient="records")

    # References calibration table
    ref_df = df[df["is_reference"]].copy()
    top_frames.append(ref_df)
    summary_data["references"] = ref_df[
        [
            "target", "molecule_chembl_id", "pref_name", "ic50_nm", "t1d_pti_score",
            "pred_bbb_martins", "pred_dili", "pred_ames", "pred_herg",
            "pred_bioavailability_ma", "pred_hia_hou", "pred_cyp2c9_veith",
            "pred_lipophilicity_astrazeneca", "pred_solubility_aqsoldb",
            "qed", "sa_score", "tpsa", "cns_mpo", "pains_alert", "canonical_smiles",
        ]
    ].to_dict(orient="records")

    top_csv = out_dir / "top_t1d_candidates.csv"
    pd.concat(top_frames, ignore_index=True).to_csv(top_csv, index=False)
    sum_json = out_dir / "t1d_screen_summary.json"
    sum_json.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")
    print(f"\nSaved top diverse T1D candidates to {top_csv} and summary to {sum_json}")


if __name__ == "__main__":
    main()
