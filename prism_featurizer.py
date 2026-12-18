"""
BW-MOL-PRISM Multi-Modal Molecular Featurizer
=============================================
Computes strictly molecule-intrinsic (zero-label) multi-modal representations:
  1. 217 RDKit 2D physicochemical, topological, VSA, and EState descriptors
  2. 22 medicinal-chemistry & electronic features (Pfizer CNS-MPO, Gasteiger partial
     charge distribution stats, Murcko scaffold invariants, QED, Lipinski/Veber)
  3. 11 ETKDGv3 3D-conformer shape descriptors (PMI, NPR, Asphericity, Spherocity, PBF)
  4. 7 multi-scale fingerprint families (ECFP4/6 count, FCFP4 pharmacophore count,
     AtomPair count, Topological Torsion count, Avalon, MACCS, ErG pharmacophore graph)
  5. Self-supervised SMILES foundation embeddings on GPU (zero bioassay supervision):
     - ibm/MoLFormer-XL-both-10pct (768-d)
     - DeepChem/ChemBERTa-77M-MLM (384-d)
"""

import os
import math
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import (
    AllChem,
    Descriptors,
    Descriptors3D,
    MACCSkeys,
    QED,
    rdFingerprintGenerator,
    rdMolDescriptors,
    rdReducedGraphs,
)
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

DESC_NAMES = [name for name, _ in Descriptors._descList]
DESC_FUNCS = [fn for _, fn in Descriptors._descList]

# Pre-build RDKit generators inside worker lazily
_GENS = None


def _get_gens():
    global _GENS
    if _GENS is None:
        _GENS = {
            "ecfp4": rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024),
            "ecfp6": rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024),
            "fcfp4": rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=1024,
                atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
            ),
            "ap": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=1024),
            "tt": rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=512),
        }
    return _GENS


def _clip_lin(val, lo, hi, reverse=False):
    if reverse:
        if val <= lo:
            return 1.0
        if val >= hi:
            return 0.0
        return (hi - val) / (hi - lo)
    else:
        if val <= lo:
            return 0.0
        if val >= hi:
            return 1.0
        return (val - lo) / (hi - lo)


def compute_cns_mpo(mol, mw, logp, tpsa, hbd):
    """Pfizer CNS Multiparameter Optimization score (0-6, Wager et al. 2010)."""
    s_logp = _clip_lin(logp, 3.0, 5.0, reverse=True)
    s_mw = _clip_lin(mw, 360.0, 500.0, reverse=True)
    # TPSA optimum 40-90, drop off below 20 and above 120
    if 40.0 <= tpsa <= 90.0:
        s_tpsa = 1.0
    elif tpsa < 40.0:
        s_tpsa = _clip_lin(tpsa, 20.0, 40.0, reverse=False)
    else:
        s_tpsa = _clip_lin(tpsa, 90.0, 120.0, reverse=True)
    s_hbd = _clip_lin(hbd, 0.5, 3.5, reverse=True)
    # Basic amine proxy for pKa
    basic_n = sum(
        1
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 7
        and not a.GetIsAromatic()
        and a.GetTotalNumHs() >= 0
        and a.GetFormalCharge() >= 0
    )
    s_pka = _clip_lin(basic_n, 1.0, 3.0, reverse=True)
    # LogD proxy using LogP - 0.5 * ionizable count
    logd_proxy = logp - 0.35 * basic_n
    s_logd = _clip_lin(logd_proxy, 2.0, 4.0, reverse=True)
    return float(s_logp + s_mw + s_tpsa + s_hbd + s_pka + s_logd)


def compute_3d_descriptors(mol, do_3d=True):
    """Fast ETKDGv3 3D shape descriptors with safe fallback for large macrocycles."""
    out = np.zeros(12, dtype=np.float32)
    if not do_3d or mol is None:
        return out
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 4 or n_heavy > 65:
        return out
    try:
        m3 = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 2026
        params.maxIterations = 40
        params.useRandomCoords = False
        rc = AllChem.EmbedMolecule(m3, params)
        if rc != 0:
            params.useRandomCoords = True
            params.maxIterations = 25
            rc = AllChem.EmbedMolecule(m3, params)
        if rc == 0:
            out[0] = math.log1p(max(0.0, float(Descriptors3D.PMI1(m3))))
            out[1] = math.log1p(max(0.0, float(Descriptors3D.PMI2(m3))))
            out[2] = math.log1p(max(0.0, float(Descriptors3D.PMI3(m3))))
            out[3] = float(Descriptors3D.NPR1(m3))
            out[4] = float(Descriptors3D.NPR2(m3))
            out[5] = float(Descriptors3D.Asphericity(m3))
            out[6] = float(Descriptors3D.Eccentricity(m3))
            out[7] = float(Descriptors3D.InertialShapeFactor(m3))
            out[8] = float(Descriptors3D.RadiusOfGyration(m3))
            out[9] = float(Descriptors3D.SpherocityIndex(m3))
            out[10] = float(rdMolDescriptors.CalcPBF(m3))
            out[11] = 1.0  # 3D success flag
    except Exception:
        pass
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def featurize_single_smiles(args):
    smi, do_3d = args
    gens = _get_gens()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {
            "ok": False,
            "canon": smi,
            "inchikey14": f"INVALID::{smi}",
            "scaffold": "",
            "rdkit2d": np.zeros(len(DESC_FUNCS), dtype=np.float32),
            "medchem": np.zeros(22, dtype=np.float32),
            "desc3d": np.zeros(12, dtype=np.float32),
            "ecfp4": np.zeros(1024, dtype=np.uint8),
            "ecfp6": np.zeros(1024, dtype=np.uint8),
            "fcfp4": np.zeros(1024, dtype=np.uint8),
            "ap": np.zeros(1024, dtype=np.uint8),
            "tt": np.zeros(512, dtype=np.uint8),
            "avalon": np.zeros(1024, dtype=np.uint8),
            "maccs": np.zeros(167, dtype=np.uint8),
            "erg": np.zeros(315, dtype=np.float32),
        }

    canon = Chem.MolToSmiles(mol, canonical=True)
    try:
        ik = Chem.MolToInchiKey(mol)
        ik14 = ik[:14] if ik else canon
    except Exception:
        ik14 = canon

    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ""

    # 1. RDKit 2D descriptors
    rd2d = np.zeros(len(DESC_FUNCS), dtype=np.float32)
    for i, fn in enumerate(DESC_FUNCS):
        try:
            v = float(fn(mol))
            if not math.isfinite(v):
                v = 0.0
            rd2d[i] = max(-1e6, min(1e6, v))
        except Exception:
            rd2d[i] = 0.0

    # 2. Medicinal chemistry + Gasteiger electronic + scaffold invariants
    mc = np.zeros(22, dtype=np.float32)
    try:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        hbd = rdMolDescriptors.CalcNumHBD(mol)
        hba = rdMolDescriptors.CalcNumHBA(mol)
        rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        n_heavy = max(1, mol.GetNumHeavyAtoms())
        qed_val = float(QED.qed(mol))
        cns_mpo = compute_cns_mpo(mol, mw, logp, tpsa, hbd)
        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        scaf_ratio = scaf_mol.GetNumHeavyAtoms() / float(n_heavy) if scaf_mol else 0.0
        n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        arom_frac = n_arom / float(n_heavy)
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
        spiro = float(rdMolDescriptors.CalcNumSpiroAtoms(mol))
        bridge = float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
        lipinski_viol = float(
            (mw > 500) + (logp > 5) + (hbd > 5) + (hba > 10)
        )
        veber_ok = float((rot <= 10) and (tpsa <= 140))

        # Gasteiger partial charges
        m_ch = Chem.AddHs(mol)
        AllChem.ComputeGasteigerCharges(m_ch)
        charges = []
        for a in m_ch.GetAtoms():
            try:
                c = float(a.GetProp("_GasteigerCharge"))
                if math.isfinite(c):
                    charges.append(c)
            except Exception:
                pass
        if charges:
            arr = np.array(charges, dtype=np.float32)
            c_min, c_max = float(arr.min()), float(arr.max())
            c_std = float(arr.std())
            c_abs = float(np.abs(arr).mean())
            c_pos = float(arr[arr > 0].sum())
            c_neg = float(arr[arr < 0].sum())
        else:
            c_min = c_max = c_std = c_abs = c_pos = c_neg = 0.0

        mc[:] = [
            cns_mpo,
            qed_val,
            scaf_ratio,
            arom_frac,
            fsp3,
            spiro,
            bridge,
            lipinski_viol,
            veber_ok,
            rot / float(n_heavy),
            tpsa / max(1.0, mw),
            (hbd + hba) / float(n_heavy),
            float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
            float(rdMolDescriptors.CalcNumHeterocycles(mol)),
            float(Chem.GetFormalCharge(mol)),
            c_min,
            c_max,
            c_std,
            c_abs,
            c_pos,
            c_neg,
        ]
    except Exception:
        pass
    mc = np.nan_to_num(mc, nan=0.0, posinf=0.0, neginf=0.0)

    # 3. 3D conformer descriptors
    d3 = compute_3d_descriptors(mol, do_3d=do_3d)

    # 4. Multi-scale fingerprints
    ecfp4 = np.clip(gens["ecfp4"].GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    ecfp6 = np.clip(gens["ecfp6"].GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    fcfp4 = np.clip(gens["fcfp4"].GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    ap = np.clip(gens["ap"].GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    tt = np.clip(gens["tt"].GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    avalon = np.array(pyAvalonTools.GetAvalonFP(mol, nBits=1024), dtype=np.uint8)
    maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
    try:
        erg = np.nan_to_num(
            rdReducedGraphs.GetErGFingerprint(mol).astype(np.float32),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
    except Exception:
        erg = np.zeros(315, dtype=np.float32)

    return {
        "ok": True,
        "canon": canon,
        "inchikey14": ik14,
        "scaffold": scaf,
        "rdkit2d": rd2d,
        "medchem": mc,
        "desc3d": d3,
        "ecfp4": ecfp4,
        "ecfp6": ecfp6,
        "fcfp4": fcfp4,
        "ap": ap,
        "tt": tt,
        "avalon": avalon,
        "maccs": maccs,
        "erg": erg,
    }


def extract_hf_embeddings(smiles_list, model_name, batch_size=256, max_len=256):
    """Extract strictly self-supervised SMILES LM mean-pooled embeddings on GPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    kw = {"trust_remote_code": True} if "MoLFormer" in model_name else {}
    tok = AutoTokenizer.from_pretrained(model_name, **kw)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = AutoModel.from_pretrained(model_name, **kw).to(device).eval()

    all_embs = []
    # MoLFormer-XL custom RoPE/linear attention overflows in FP16; always use FP32 for MoLFormer!
    use_amp = (device == "cuda") and ("MoLFormer" not in model_name)
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i : i + batch_size]
            enc = tok(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = mdl(**enc)
                hs = out.last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            all_embs.append(torch.nan_to_num(emb.float(), nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy())

    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res = np.vstack(all_embs).astype(np.float32)
    print(f"[HF] {model_name}: shape={res.shape} in {time.time() - t0:.1f}s")
    return res


def build_feature_bank(unique_smiles, cache_path, do_3d_set=None, n_workers=None):
    """Featurize all unique SMILES once and persist to compressed NPZ/dict."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        print(f"[Featurizer] Loading cached feature bank from {cache_path}")
        data = np.load(cache_path, allow_pickle=True)
        return {k: data[k] for k in data.files}

    t0 = time.time()
    n = len(unique_smiles)
    n_workers = n_workers or min(12, os.cpu_count() or 4)
    print(f"[Featurizer] Computing RDKit 2D/3D + 7 FPs for {n} unique SMILES on {n_workers} workers...")
    tasks = [
        (smi, (True if do_3d_set is None else (smi in do_3d_set)))
        for smi in unique_smiles
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(featurize_single_smiles, tasks, chunksize=64))

    canon = np.array([r["canon"] for r in results], dtype=object)
    inchikey14 = np.array([r["inchikey14"] for r in results], dtype=object)
    scaffold = np.array([r["scaffold"] for r in results], dtype=object)
    rdkit2d = np.vstack([r["rdkit2d"] for r in results]).astype(np.float32)
    medchem = np.vstack([r["medchem"] for r in results]).astype(np.float32)
    desc3d = np.vstack([r["desc3d"] for r in results]).astype(np.float32)
    ecfp4 = np.vstack([r["ecfp4"] for r in results]).astype(np.uint8)
    ecfp6 = np.vstack([r["ecfp6"] for r in results]).astype(np.uint8)
    fcfp4 = np.vstack([r["fcfp4"] for r in results]).astype(np.uint8)
    ap = np.vstack([r["ap"] for r in results]).astype(np.uint8)
    tt = np.vstack([r["tt"] for r in results]).astype(np.uint8)
    avalon = np.vstack([r["avalon"] for r in results]).astype(np.uint8)
    maccs = np.vstack([r["maccs"] for r in results]).astype(np.uint8)
    erg = np.vstack([r["erg"] for r in results]).astype(np.float32)

    print(f"[Featurizer] RDKit/3D/FP done in {time.time() - t0:.1f}s (3D success: {int(desc3d[:, 11].sum())}/{n})")

    # Extract strictly self-supervised SMILES foundation embeddings on GPU
    canon_list = canon.tolist()
    molformer = extract_hf_embeddings(canon_list, "ibm/MoLFormer-XL-both-10pct", batch_size=256)
    chemberta = extract_hf_embeddings(canon_list, "DeepChem/ChemBERTa-77M-MLM", batch_size=256)

    bank = {
        "smiles": np.array(unique_smiles, dtype=object),
        "canon": canon,
        "inchikey14": inchikey14,
        "scaffold": scaffold,
        "rdkit2d": rdkit2d,
        "medchem": medchem,
        "desc3d": desc3d,
        "ecfp4": ecfp4,
        "ecfp6": ecfp6,
        "fcfp4": fcfp4,
        "ap": ap,
        "tt": tt,
        "avalon": avalon,
        "maccs": maccs,
        "erg": erg,
        "molformer": molformer,
        "chemberta": chemberta,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **bank)
    print(f"[Featurizer] Saved feature bank to {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)")
    return bank
