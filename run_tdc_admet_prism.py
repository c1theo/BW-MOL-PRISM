"""
BW-MOL-PRISM Official TDC ADMET 5-Seed Benchmark Runner
=======================================================
Runs the full BW-MOL-PRISM multi-modal molecular AI architecture under the exact
official Harvard/Stanford TDC ADMET Benchmark Group 5-seed scaffold-split protocol
(tdc.benchmark_group.admet_group, group.evaluate_many).
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from tdc.benchmark_group import admet_group

from prism_featurizer import build_feature_bank
from prism_models import (
    build_sanitized_cross_admet_features,
    compute_metric,
    fit_predict_multikernel_cv,
    make_scaffold_folds,
    optimize_prism_ensemble,
    smiles_to_mol_graph,
    train_predict_dmpnn_cv,
    train_predict_fusionnet_cv,
    train_predict_gbdts_cv,
)

warnings.filterwarnings("ignore")

# 12 T1D-critical & high-leverage official TDC ADMET Benchmark Group endpoints
TARGET_ENDPOINTS = [
    ("dili", "binary", "roc-auc"),
    ("hia_hou", "binary", "roc-auc"),
    ("bioavailability_ma", "binary", "roc-auc"),
    ("herg", "binary", "roc-auc"),
    ("half_life_obach", "regression", "spearman"),
    ("caco2_wang", "regression", "mae"),
    ("clearance_hepatocyte_az", "regression", "spearman"),
    ("bbb_martins", "binary", "roc-auc"),
    ("lipophilicity_astrazeneca", "regression", "mae"),
    ("ames", "binary", "roc-auc"),
    ("solubility_aqsoldb", "regression", "mae"),
    ("cyp2c9_veith", "binary", "pr-auc"),
]

# Auxiliary ADMET metadata for strictly sanitized cross-ADMET transfer
ALL_ADMET_META = {
    "caco2_wang": ("regression", "mae"),
    "hia_hou": ("binary", "roc-auc"),
    "pgp_broccatelli": ("binary", "roc-auc"),
    "bioavailability_ma": ("binary", "roc-auc"),
    "lipophilicity_astrazeneca": ("regression", "mae"),
    "solubility_aqsoldb": ("regression", "mae"),
    "bbb_martins": ("binary", "roc-auc"),
    "ppbr_az": ("regression", "mae"),
    "vdss_lombardo": ("regression", "spearman"),
    "cyp2d6_veith": ("binary", "pr-auc"),
    "cyp3a4_veith": ("binary", "pr-auc"),
    "cyp2c9_veith": ("binary", "pr-auc"),
    "cyp2d6_substrate_carbonmangels": ("binary", "pr-auc"),
    "cyp3a4_substrate_carbonmangels": ("binary", "roc-auc"),
    "cyp2c9_substrate_carbonmangels": ("binary", "pr-auc"),
    "half_life_obach": ("regression", "spearman"),
    "clearance_microsome_az": ("regression", "spearman"),
    "clearance_hepatocyte_az": ("regression", "spearman"),
    "herg": ("binary", "roc-auc"),
    "ames": ("binary", "roc-auc"),
    "dili": ("binary", "roc-auc"),
    "ld50_zhu": ("regression", "mae"),
}

SEEDS = [1, 2, 3, 4, 5]


def prepare_modal_features(bank, tr_idx, te_idx, xfer_tr, xfer_te, sim_oof, sim_test, seed=1):
    """
    Fit ALL scalers, QuantileTransformers, SVD projections, and variance filters
    STRICTLY on train_val (tr_idx) and transform test (te_idx). Zero test leakage!
    """
    # 1. PhysChem 2D + MedChem + 3D shape
    raw_phys_tr = np.hstack([bank["rdkit2d"][tr_idx], bank["medchem"][tr_idx], bank["desc3d"][tr_idx]])
    raw_phys_te = np.hstack([bank["rdkit2d"][te_idx], bank["medchem"][te_idx], bank["desc3d"][te_idx]])

    # Remove zero-variance columns on train_val
    std_p = raw_phys_tr.std(axis=0)
    keep_p = std_p > 1e-8
    raw_phys_tr = raw_phys_tr[:, keep_p]
    raw_phys_te = raw_phys_te[:, keep_p]

    n_q = min(500, max(50, len(tr_idx) // 2))
    qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed * 19 + 3)
    phys_tr = np.clip(qt.fit_transform(raw_phys_tr), -5.0, 5.0).astype(np.float32)
    phys_te = np.clip(qt.transform(raw_phys_te), -5.0, 5.0).astype(np.float32)

    # 2. Multi-scale fingerprints (log1p compressed for neural & GBDT)
    fp_all_tr = np.hstack([
        np.log1p(bank["ecfp4"][tr_idx].astype(np.float32)),
        np.log1p(bank["ecfp6"][tr_idx].astype(np.float32)),
        np.log1p(bank["fcfp4"][tr_idx].astype(np.float32)),
        np.log1p(bank["ap"][tr_idx].astype(np.float32)),
        np.log1p(bank["tt"][tr_idx].astype(np.float32)),
        bank["avalon"][tr_idx].astype(np.float32),
        bank["maccs"][tr_idx].astype(np.float32),
        bank["erg"][tr_idx].astype(np.float32),
    ])
    fp_all_te = np.hstack([
        np.log1p(bank["ecfp4"][te_idx].astype(np.float32)),
        np.log1p(bank["ecfp6"][te_idx].astype(np.float32)),
        np.log1p(bank["fcfp4"][te_idx].astype(np.float32)),
        np.log1p(bank["ap"][te_idx].astype(np.float32)),
        np.log1p(bank["tt"][te_idx].astype(np.float32)),
        bank["avalon"][te_idx].astype(np.float32),
        bank["maccs"][te_idx].astype(np.float32),
        bank["erg"][te_idx].astype(np.float32),
    ])

    # Frequency filter strictly on train_val for compact GBDT/NN fingerprint view
    nnz_freq = (fp_all_tr > 0).mean(axis=0)
    keep_fp = nnz_freq >= (0.025 if len(tr_idx) < 3000 else 0.015)
    if keep_fp.sum() > 1200:
        # Keep top 1200 by train variance
        var_fp = fp_all_tr.var(axis=0)
        top_idx = np.argsort(-var_fp)[:1200]
        fp_sel_tr = fp_all_tr[:, top_idx]
        fp_sel_te = fp_all_te[:, top_idx]
    else:
        fp_sel_tr = fp_all_tr[:, keep_fp]
        fp_sel_te = fp_all_te[:, keep_fp]

    # 3. Self-supervised SMILES LM embeddings (standardized strictly on train_val)
    mf_sc = RobustScaler().fit(bank["molformer"][tr_idx])
    mf_tr = np.clip(mf_sc.transform(bank["molformer"][tr_idx]), -6, 6).astype(np.float32)
    mf_te = np.clip(mf_sc.transform(bank["molformer"][te_idx]), -6, 6).astype(np.float32)

    cb_sc = RobustScaler().fit(bank["chemberta"][tr_idx])
    cb_tr = np.clip(cb_sc.transform(bank["chemberta"][tr_idx]), -6, 6).astype(np.float32)
    cb_te = np.clip(cb_sc.transform(bank["chemberta"][te_idx]), -6, 6).astype(np.float32)

    # Compact SVD of LM + FP for GBDTs & GNN global context (fit strictly on train_val!)
    k_mf = min(64, len(tr_idx) - 2, mf_tr.shape[1] - 1)
    k_cb = min(32, len(tr_idx) - 2, cb_tr.shape[1] - 1)
    svd_mf = TruncatedSVD(n_components=k_mf, random_state=seed * 31 + 1).fit(mf_tr)
    svd_cb = TruncatedSVD(n_components=k_cb, random_state=seed * 31 + 2).fit(cb_tr)
    mf_svd_tr, mf_svd_te = svd_mf.transform(mf_tr).astype(np.float32), svd_mf.transform(mf_te).astype(np.float32)
    cb_svd_tr, cb_svd_te = svd_cb.transform(cb_tr).astype(np.float32), svd_cb.transform(cb_te).astype(np.float32)

    # 4. Standardize sim_oof/sim_test on train_val
    sim_sc = RobustScaler().fit(sim_oof)
    sim_tr_s = np.clip(sim_sc.transform(sim_oof), -6, 6).astype(np.float32)
    sim_te_s = np.clip(sim_sc.transform(sim_test), -6, 6).astype(np.float32)

    # Assemble GBDT dense matrix (raw RDKit2D + MedChem + 3D + top-var FPs + MACCS + ErG + LM-SVD + Xfer + Sim)
    X_gbdt_tr = np.hstack([
        raw_phys_tr,
        fp_sel_tr,
        mf_svd_tr,
        cb_svd_tr,
        xfer_tr,
        sim_oof,
    ]).astype(np.float32)
    X_gbdt_te = np.hstack([
        raw_phys_te,
        fp_sel_te,
        mf_svd_te,
        cb_svd_te,
        xfer_te,
        sim_test,
    ]).astype(np.float32)

    # Assemble 5-branch FusionNet inputs
    ctx_tr = np.hstack([xfer_tr, sim_tr_s]).astype(np.float32)
    ctx_te = np.hstack([xfer_te, sim_te_s]).astype(np.float32)
    mod_tr = [phys_tr, fp_sel_tr, mf_tr, cb_tr, ctx_tr]
    mod_te = [phys_te, fp_sel_te, mf_te, cb_te, ctx_te]

    # Assemble GNN global context (phys + LM-SVD + xfer + sim)
    glob_tr = np.hstack([phys_tr, mf_svd_tr * 0.5, cb_svd_tr * 0.5, ctx_tr]).astype(np.float32)
    glob_te = np.hstack([phys_te, mf_svd_te * 0.5, cb_svd_te * 0.5, ctx_te]).astype(np.float32)

    return phys_tr, phys_te, X_gbdt_tr, X_gbdt_te, mod_tr, mod_te, glob_tr, glob_te


def main():
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Run BW-MOL-PRISM on official Harvard/Stanford TDC ADMET 5-seed scaffold splits."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "results",
        help="Output directory for results, checkpoints, and feature cache (default: ./results)",
    )
    parser.add_argument(
        "--tdc-dir",
        type=str,
        default=str(repo_root / "tdc_data"),
        help="Directory for PyTDC ADMET dataset downloads (default: ./tdc_data)",
    )
    parser.add_argument(
        "endpoints",
        nargs="*",
        help="Optional subset of TDC endpoint names to run (default: all 12 canonical endpoints)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tdc_dir = args.tdc_dir

    print("=" * 78)
    print("BW-MOL-PRISM | Official Harvard/Stanford TDC ADMET 5-Seed Benchmark Suite")
    print("=" * 78)

    group = admet_group(path=tdc_dir)

    # Collect all unique SMILES across all 22 ADMET datasets for feature bank + sanitized transfer
    all_smiles = []
    target_smiles_set = set()
    target_names_set = {t[0] for t in TARGET_ENDPOINTS}
    raw_benchmarks = {}

    for ds_name in group.dataset_names:
        bm = group.get(ds_name)
        raw_benchmarks[ds_name] = bm
        s_tr = bm["train_val"]["Drug"].tolist()
        s_te = bm["test"]["Drug"].tolist()
        all_smiles.extend(s_tr)
        all_smiles.extend(s_te)
        if ds_name in target_names_set:
            target_smiles_set.update(s_tr)
            target_smiles_set.update(s_te)

    unique_smiles = sorted(set(all_smiles))
    smi_to_idx = {s: i for i, s in enumerate(unique_smiles)}
    print(f"Total unique SMILES across 22 ADMET datasets: {len(unique_smiles)} (3D target set: {len(target_smiles_set)})")

    # Build/load multi-modal feature bank (RDKit2D + MedChem + 3D + 7 FPs + MoLFormer-XL + ChemBERTa-MLM)
    bank = build_feature_bank(
        unique_smiles=unique_smiles,
        cache_path=out_dir / "feature_bank.npz",
        do_3d_set=target_smiles_set,
    )
    # Sanitize any non-finite floats (e.g. FP16 LM edge cases) in-place once
    for k in ("rdkit2d", "medchem", "desc3d", "erg", "molformer", "chemberta"):
        arr = bank[k]
        bad = int((~np.isfinite(arr)).sum())
        if bad > 0:
            print(f"  [Sanitize] Cleaned {bad} non-finite values in bank['{k}']")
            bank[k] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    # Build auxiliary dataset index dict (using ONLY train_val of each auxiliary dataset!)
    aux_datasets = {}
    for ds_name, (t_type, m_name) in ALL_ADMET_META.items():
        if ds_name not in raw_benchmarks:
            continue
        tv = raw_benchmarks[ds_name]["train_val"]
        aux_datasets[ds_name] = {
            "idx": np.array([smi_to_idx[s] for s in tv["Drug"].tolist()], dtype=np.int64),
            "y": tv["Y"].to_numpy(dtype=np.float64),
            "task_type": t_type,
            "metric": m_name,
        }

    # Resume support if partially run
    results_path = out_dir / "tdc_admet_results.json"
    preds_path = out_dir / "tdc_predictions_5seeds.npz"
    if results_path.exists():
        all_results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        all_results = {"endpoints": {}, "seeds": SEEDS, "architecture": "BW-MOL-PRISM"}

    saved_preds = dict(np.load(preds_path, allow_pickle=True)) if preds_path.exists() else {}

    # Optional CLI subset filter
    only = set(args.endpoints) if args.endpoints else None

    for ds_name, task_type, metric_name in TARGET_ENDPOINTS:
        if only and ds_name not in only:
            continue
        if ds_name in all_results["endpoints"] and f"{ds_name}__prism" in saved_preds:
            print(f"\n[SKIP] {ds_name} already completed: {all_results['endpoints'][ds_name]['official_tdc_prism']}")
            continue

        t_ep = time.time()
        bm = raw_benchmarks[ds_name]
        tv_df, te_df = bm["train_val"], bm["test"]
        tr_idx = np.array([smi_to_idx[s] for s in tv_df["Drug"].tolist()], dtype=np.int64)
        te_idx = np.array([smi_to_idx[s] for s in te_df["Drug"].tolist()], dtype=np.int64)
        y_tr = tv_df["Y"].to_numpy(dtype=np.float64)
        scaf_tr = bank["scaffold"][tr_idx]

        # Strict train/test overlap audit
        ov_canon = len(set(bank["canon"][tr_idx].tolist()) & set(bank["canon"][te_idx].tolist()))
        ov_ik14 = len(set(bank["inchikey14"][tr_idx].tolist()) & set(bank["inchikey14"][te_idx].tolist()))
        ov_scaf = len(
            set(s for s in bank["scaffold"][tr_idx].tolist() if s != "")
            & set(s for s in bank["scaffold"][te_idx].tolist() if s != "")
        )
        print("\n" + "-" * 78)
        print(f"ENDPOINT: {ds_name} | task={task_type} | metric={metric_name} | N_tr={len(tr_idx)}, N_te={len(te_idx)}")
        print(f"Split Audit (TDC canonical split): canon_ov={ov_canon}, ik14_ov={ov_ik14}, scaf_ov={ov_scaf}")

        # Pre-build molecular graphs once per endpoint for PRISM-DMPNN
        t_g = time.time()
        graphs_tr = [smiles_to_mol_graph(s) for s in bank["canon"][tr_idx].tolist()]
        graphs_te = [smiles_to_mol_graph(s) for s in bank["canon"][te_idx].tolist()]
        print(f"  Built {len(graphs_tr)+len(graphs_te)} molecular graphs in {time.time()-t_g:.1f}s")

        # Build strictly zero-leakage Cross-ADMET transfer features (deterministic seed 1 baseline, then verified)
        t_x = time.time()
        xfer_tr, xfer_te, xfer_audit = build_sanitized_cross_admet_features(
            target_name=ds_name,
            target_tr_idx=tr_idx,
            target_te_idx=te_idx,
            aux_datasets=aux_datasets,
            bank=bank,
            seed=1,
        )
        total_dropped = sum(v["dropped_test_overlap"] for v in xfer_audit["aux_tasks"].values())
        print(f"  PRISM-XTransfer: {xfer_tr.shape[1]} aux ADMET features in {time.time()-t_x:.1f}s (sanitized {total_dropped} overlapping aux mols -> 0 test overlap!)")

        # Run all 5 canonical TDC seeds
        model_names = ["multikernel", "catboost", "lightgbm", "xgboost", "fusionnet", "dmpnn", "prism"]
        preds_by_model = {m: [] for m in model_names}
        seed_logs = []

        for seed in SEEDS:
            t_s = time.time()
            # Seeded Bemis-Murcko scaffold 5-fold CV strictly inside train_val
            folds = make_scaffold_folds(scaf_tr, y_tr, n_splits=5, seed=seed, is_clf=(task_type == "binary"))

            # First build normalized phys features strictly on train_val for MultiKernel
            raw_p_tr = np.hstack([bank["rdkit2d"][tr_idx], bank["medchem"][tr_idx], bank["desc3d"][tr_idx]])
            raw_p_te = np.hstack([bank["rdkit2d"][te_idx], bank["medchem"][te_idx], bank["desc3d"][te_idx]])
            keep_p = raw_p_tr.std(axis=0) > 1e-8
            n_q = min(500, max(50, len(tr_idx) // 2))
            qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=seed * 19 + 3)
            phys_tr_k = np.clip(qt.fit_transform(raw_p_tr[:, keep_p]), -5.0, 5.0).astype(np.float32)
            phys_te_k = np.clip(qt.transform(raw_p_te[:, keep_p]), -5.0, 5.0).astype(np.float32)

            # 1. PRISM-MultiKernel (Exact GPU Ruzicka + Tanimoto + Phys + LM Kernel)
            mk_oof, mk_te, sim_oof, sim_te, mk_oof_sc = fit_predict_multikernel_cv(
                bank=bank,
                tr_idx=tr_idx,
                y_tr=y_tr,
                te_idx=te_idx,
                folds=folds,
                task_type=task_type,
                metric_name=metric_name,
                phys_tr=phys_tr_k,
                phys_te=phys_te_k,
                xfer_tr=xfer_tr,
                xfer_te=xfer_te,
            )

            # Prepare all train-only scaled views for GBDT / FusionNet / D-MPNN
            _, _, X_gbdt_tr, X_gbdt_te, mod_tr, mod_te, glob_tr, glob_te = prepare_modal_features(
                bank, tr_idx, te_idx, xfer_tr, xfer_te, sim_oof, sim_te, seed=seed
            )

            # 2. GBDT Triad (CatBoost, LightGBM, XGBoost)
            gbdt_res = train_predict_gbdts_cv(X_gbdt_tr, X_gbdt_te, y_tr, folds, task_type, metric_name, seed=seed)

            # 3. PRISM-FusionNet (5-Branch Cross-Gated Neural Fusion on L4 GPU)
            fn_oof, fn_te = train_predict_fusionnet_cv(mod_tr, mod_te, y_tr, folds, task_type, metric_name, seed=seed)

            # 4. PRISM-DMPNN (Directed Bond Message-Passing GNN on L4 GPU)
            gnn_oof, gnn_te = train_predict_dmpnn_cv(graphs_tr, graphs_te, glob_tr, glob_te, y_tr, folds, task_type, metric_name, seed=seed)

            oof_dict = {
                "multikernel": mk_oof,
                "catboost": gbdt_res["catboost"][0],
                "lightgbm": gbdt_res["lightgbm"][0],
                "xgboost": gbdt_res["xgboost"][0],
                "fusionnet": fn_oof,
                "dmpnn": gnn_oof,
            }
            te_dict = {
                "multikernel": mk_te,
                "catboost": gbdt_res["catboost"][1],
                "lightgbm": gbdt_res["lightgbm"][1],
                "xgboost": gbdt_res["xgboost"][1],
                "fusionnet": fn_te,
                "dmpnn": gnn_te,
            }

            # 5. Scaffold-Grouped Meta-Stacker (PRISM-Stack)
            ens_oof, ens_te, weights, ens_oof_sc = optimize_prism_ensemble(oof_dict, te_dict, y_tr, metric_name, task_type)
            te_dict["prism"] = ens_te

            for m in model_names:
                preds_by_model[m].append({ds_name: te_dict[m]})

            base_oof_scores = {k: round(compute_metric(y_tr, v, metric_name), 4) for k, v in oof_dict.items()}
            # Check single-seed official TDC evaluate (purely for progress logging)
            s_eval = group.evaluate({ds_name: ens_te})[ds_name]
            seed_logs.append({
                "seed": seed,
                "oof_scores": base_oof_scores,
                "oof_prism": round(ens_oof_sc, 4),
                "weights": {k: round(v, 4) for k, v in weights.items()},
                "test_seed_eval": s_eval,
                "elapsed_s": round(time.time() - t_s, 1),
            })
            print(
                f"  [Seed {seed}] OOF_PRISM={ens_oof_sc:.4f} | TEST={s_eval} | "
                f"OOFs={base_oof_scores} | w={ {k: round(v,2) for k,v in weights.items()} } ({time.time()-t_s:.1f}s)"
            )

        # Official TDC 5-seed evaluation via group.evaluate_many()!
        official_all = {}
        for m in model_names:
            ev = group.evaluate_many(preds_by_model[m])[ds_name]
            official_all[m] = [float(ev[0]), float(ev[1])]
            saved_preds[f"{ds_name}__{m}"] = np.vstack([d[ds_name] for d in preds_by_model[m]]).astype(np.float64)

        print(f"==> OFFICIAL TDC 5-SEED [{ds_name}] ({metric_name}):")
        for m in model_names:
            mu, sd = official_all[m]
            tag = " <--- BW-MOL-PRISM" if m == "prism" else ""
            print(f"      {m:14s}: {mu:.4f} ± {sd:.4f}{tag}")

        all_results["endpoints"][ds_name] = {
            "task_type": task_type,
            "metric": metric_name,
            "n_train_val": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "split_audit": {
                "canon_overlap": ov_canon,
                "inchikey14_overlap": ov_ik14,
                "murcko_scaffold_overlap": ov_scaf,
            },
            "xtransfer_audit": {
                "n_aux_features": int(xfer_tr.shape[1]),
                "total_dropped_aux_molecules": int(total_dropped),
            },
            "official_tdc_prism": official_all["prism"],
            "official_tdc_ablations": official_all,
            "seed_logs": seed_logs,
            "elapsed_total_s": round(time.time() - t_ep, 1),
        }

        # Persist incrementally after every endpoint!
        results_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        np.savez_compressed(preds_path, **saved_preds)
        print(f"  [Saved checkpoint to {results_path}]")

    print("\nALL REQUESTED TDC ADMET ENDPOINTS COMPLETE!")


if __name__ == "__main__":
    main()
