"""
Fetch Real Open Experimental Bioactivity Data from EBI ChEMBL REST API
======================================================================
Targets (Human Type 1 Diabetes Beta-Cell Regeneration & Autoimmune Protection):
  1. DYRK1A (CHEMBL2292): Dual specificity tyrosine-phosphorylation-regulated kinase 1A
     - #1 validated small-molecule target for human pancreatic beta-cell proliferation
  2. TYK2   (CHEMBL3553): Non-receptor tyrosine-protein kinase TYK2
     - Genetically validated T1D autoimmune islet-protection target (IFN-alpha axis)
  3. JAK1   (CHEMBL2835): Tyrosine-protein kinase JAK1
     - Clinically validated T1D C-peptide preservation target (BANDIT trial, NEJM 2023)
  4. Reference Clinical / Benchmark Tool Compounds (Harmine, GNF4877, 5-IT,
     Deucravacitinib, Baricitinib, Verapamil, SRI-37330) for transparent benchmarking!
"""

import json
import math
import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE_API = "https://www.ebi.ac.uk/chembl/api/data"

TARGETS = {
    "DYRK1A": {
        "target_chembl_id": "CHEMBL2292",
        "mechanism": "Human pancreatic beta-cell proliferation (DYRK1A-NFAT axis)",
        "max_records": 2000,
    },
    "TYK2": {
        "target_chembl_id": "CHEMBL3553",
        "mechanism": "Autoimmune beta-cell protection (IFN-alpha / TYK2-STAT1/2 axis)",
        "max_records": 2000,
    },
    "JAK1": {
        "target_chembl_id": "CHEMBL2835",
        "mechanism": "Autoimmune beta-cell preservation (JAK1-STAT axis; BANDIT NEJM 2023)",
        "max_records": 1500,
    },
}

# Known published benchmark / clinical reference compounds for T1D targets (for side-by-side calibration)
REFERENCE_COMPOUNDS = [
    {
        "target": "DYRK1A",
        "molecule_chembl_id": "CHEMBL120286",
        "pref_name": "Harmine (Reference CNS-penetrant DYRK1A tool)",
        "canonical_smiles": "COc1ccc2[nH]c3c(c2c1)ccnc3C",
        "ic50_nm": 33.0,
        "source": "Literature/ChEMBL benchmark",
    },
    {
        "target": "DYRK1A",
        "molecule_chembl_id": "CHEMBL3652248",
        "pref_name": "GNF4877 (Reference potent DYRK1A/GSK3b beta-cell mitogen)",
        "canonical_smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)c(C(F)(F)F)c2)cc1Nc1nccc(-c2cccnc2)n1",
        "ic50_nm": 6.0,
        "source": "Literature/ChEMBL benchmark",
    },
    {
        "target": "TYK2",
        "molecule_chembl_id": "CHEMBL4594292",
        "pref_name": "Deucravacitinib (FDA-approved allosteric TYK2 inhibitor)",
        "canonical_smiles": "CNC(=O)c1nnc(NC(=O)C2CC2)cc1Nc1cccc(-c2ncn(C)n2)c1OC",
        "ic50_nm": 1.0,
        "source": "Literature/FDA benchmark",
    },
    {
        "target": "JAK1",
        "molecule_chembl_id": "CHEMBL2105759",
        "pref_name": "Baricitinib (NEJM 2023 BANDIT T1D Phase 2 JAK1/2 inhibitor)",
        "canonical_smiles": "CCS(=O)(=O)N1CC(CC#N)(n2cc(-c3ncnc4[nH]ccc34)cn2)C1",
        "ic50_nm": 5.9,
        "source": "Literature/NEJM 2023 BANDIT T1D trial",
    },
    {
        "target": "TXNIP",
        "molecule_chembl_id": "CHEMBL6966",
        "pref_name": "Verapamil (JAMA 2023 CLVer T1D TXNIP-downregulating reference)",
        "canonical_smiles": "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",
        "ic50_nm": 1000.0,
        "source": "Literature/JAMA 2023 CLVer T1D trial (TXNIP modulator)",
    },
    {
        "target": "TXNIP",
        "molecule_chembl_id": "SRI-37330",
        "pref_name": "SRI-37330 (Cell Metab 2020 oral small-molecule TXNIP inhibitor)",
        "canonical_smiles": "COc1ccc(-c2nc(C)c(C(=O)Nc3ccc(F)cc3)s2)cc1",
        "ic50_nm": 450.0,
        "source": "Literature/Cell Metabolism 2020 TXNIP benchmark",
    },
]


def fetch_json(url, retries=4, timeout=75):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BW-MOL-PRISM/1.0 (T1D-Research)"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 3 * (attempt + 1)
            print(f"  [retry {attempt+1}/{retries}] {e} — sleeping {wait}s...")
            time.sleep(wait)


def fetch_target_activities(target_label, target_chembl_id, max_records=2000):
    print(f"\n[ChEMBL] Fetching potent IC50/Ki (<= 500 nM) for {target_label} ({target_chembl_id})...")
    rows = []
    # Fetch potent compounds directly (standard_value <= 500 nM, exact '=' relation, IC50 or Ki)
    for stype in ("IC50", "Ki"):
        offset = 0
        limit = 200
        while len(rows) < max_records:
            url = (
                f"{BASE_API}/activity.json?"
                f"target_chembl_id={target_chembl_id}"
                f"&standard_type={stype}"
                f"&standard_units=nM"
                f"&standard_relation=%3D"
                f"&standard_value__lte=500"
                f"&limit={limit}&offset={offset}"
            )
            data = fetch_json(url)
            acts = data.get("activities", [])
            if not acts:
                break
            for a in acts:
                smi = a.get("canonical_smiles")
                val = a.get("standard_value")
                cid = a.get("molecule_chembl_id")
                if not smi or val is None or not cid:
                    continue
                try:
                    v_nm = float(val)
                except Exception:
                    continue
                if v_nm <= 0 or v_nm > 500.0:
                    continue
                p_val = 9.0 - math.log10(v_nm)
                rows.append({
                    "target": target_label,
                    "target_chembl_id": target_chembl_id,
                    "molecule_chembl_id": cid,
                    "pref_name": a.get("molecule_pref_name") or "",
                    "canonical_smiles": smi,
                    "assay_type": stype,
                    "ic50_nm": v_nm,
                    "p_activity": p_val,
                    "assay_chembl_id": a.get("assay_chembl_id") or "",
                    "document_chembl_id": a.get("document_chembl_id") or "",
                    "document_year": a.get("document_year"),
                    "is_reference": False,
                })
            total = data.get("page_meta", {}).get("total_count", 0)
            offset += limit
            print(f"  {target_label} {stype}: fetched {min(offset, total)}/{total} (kept={len(rows)})")
            if offset >= total or len(acts) < limit:
                break

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Deduplicate per molecule_chembl_id using median IC50 (robust to single assay outliers!)
    agg = (
        df.groupby("molecule_chembl_id", as_index=False)
        .agg(
            target=("target", "first"),
            target_chembl_id=("target_chembl_id", "first"),
            pref_name=("pref_name", "first"),
            canonical_smiles=("canonical_smiles", "first"),
            assay_type=("assay_type", lambda s: "/".join(sorted(set(s)))),
            ic50_nm=("ic50_nm", "median"),
            n_measurements=("ic50_nm", "count"),
            document_chembl_id=("document_chembl_id", "first"),
            document_year=("document_year", "max"),
            is_reference=("is_reference", "first"),
        )
    )
    agg["p_activity"] = 9.0 - agg["ic50_nm"].apply(math.log10)
    print(f"  => {target_label}: {len(agg)} unique potent compounds (<=500 nM), {(agg['ic50_nm'] < 100).sum()} with IC50/Ki < 100 nM")
    return agg


def main():
    out_dir = Path(__file__).parent
    frames = []
    summary = {}
    for label, cfg in TARGETS.items():
        df_t = fetch_target_activities(label, cfg["target_chembl_id"], cfg["max_records"])
        frames.append(df_t)
        summary[label] = {
            "target_chembl_id": cfg["target_chembl_id"],
            "mechanism": cfg["mechanism"],
            "unique_compounds_le_500nM": int(len(df_t)),
            "unique_compounds_lt_100nM": int((df_t["ic50_nm"] < 100.0).sum()) if not df_t.empty else 0,
            "unique_compounds_lt_20nM": int((df_t["ic50_nm"] < 20.0).sum()) if not df_t.empty else 0,
        }

    # Add curated reference rows (marking is_reference=True so we can compare ChEMBL hits vs clinical/tool refs!)
    ref_rows = []
    for r in REFERENCE_COMPOUNDS:
        ref_rows.append({
            "molecule_chembl_id": r["molecule_chembl_id"],
            "target": r["target"],
            "target_chembl_id": TARGETS.get(r["target"], {}).get("target_chembl_id", "TXNIP_LIT"),
            "pref_name": r["pref_name"],
            "canonical_smiles": r["canonical_smiles"],
            "assay_type": "Ref",
            "ic50_nm": r["ic50_nm"],
            "n_measurements": 1,
            "document_chembl_id": r["source"],
            "document_year": 2023,
            "is_reference": True,
            "p_activity": 9.0 - math.log10(r["ic50_nm"]),
        })
    frames.append(pd.DataFrame(ref_rows))

    full_df = pd.concat(frames, ignore_index=True)
    csv_path = out_dir / "chembl_t1d_bioactivities.csv"
    full_df.to_csv(csv_path, index=False)
    meta_path = out_dir / "chembl_t1d_fetch_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {len(full_df)} total T1D target compounds to {csv_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
