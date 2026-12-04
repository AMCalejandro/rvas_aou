#!/usr/bin/env python3
import argparse
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
from scipy import stats

from utils.null_calibration import NullCalibration, null_counts


ALPHA = 2.5e-6
CCT_FILE = "gene_results_cauchy_by_group.tsv.gz"
META_FILE = "gene_results_flexrv_meta.tsv.gz"
PROD_META_FILE = "gene_results.txt.bgz"
PROD_TIER_FILE = re.compile(r"gene_results_exact_expected_p_([0-9][0-9.eE+-]*|Cauchy)\.txt\.bgz")
PROD_TIERS = "gene_results_exact_expected_p_<max_MAF>.txt.bgz"
META_RENAME = {"Pvalue_meta_cct": "Pvalue_cct", "Pvalue_meta_cct_pos": "Pvalue_cct_pos",
               "Pvalue_meta_cct_neg": "Pvalue_cct_neg", "n_sets": "n_tests"}
GROUPS = {"pLoF": "plof", "missenseLC": "mis", "pLoF;missenseLC": "comb"}
GROUP_VALUES = ["MAC", "n_tests", "Pvalue_cct", "Pvalue_cct_pos", "Pvalue_cct_neg", "n_pos", "n_neg",
                "n_pos_nom", "n_neg_nom", "BETA_top", "SE_top", "Z_top", "max_MAF_top",
                "Pvalue_skato_cct"]
REQUIRED = ["Pvalue_cct", "Pvalue_cct_pos", "Pvalue_cct_neg", "n_pos", "n_neg", "n_pos_nom", "n_neg_nom",
            "MAC", "n_tests"]
META_COLS = ["trait_type", "n_cases", "n_controls"]
NULL_REF_MIN_PREV = 0.005
NULL_FPR_MIN_PREV = 5e-4
FPRS = (1e-4, 1e-3)
MB = [0, None, 1e-4, 1e-2, 0.1, 1.0000001]
MBL = ["<alpha", "alpha-1e-4", "1e-4-0.01", "0.01-0.1", ">0.1"]
PLOF_MIN_MAC = 5
MIN_NEFF = 10.0
TIER_FILE = re.compile(r"gene_results_[0-9][0-9.eE+-]*\.txt\.bgz")
SIGN_P = 0.05
CALIBRATED_COLS = ["p_comb_cct", "p_mis_cct"]
ATTR_SET_CALLS = ["LoF_like_strict", "LoF_like_suggestive", "not_LoF_like"]
PROD001_COLS = ["PROD001_plof", "PROD001_mis", "PROD001_plof_mis", "PROD001_SKATO_plof", "PROD001_SKATO_mis",
                "PROD001_SKATO_plof_mis"]
PROD_TIER = 0.001
JOINT_ENTRY = 1e-4
METHODS = ("weighted", "production", "production_001")
AGREE_T = (2.5e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05)


class _GsutilFS:
    """hailtop.fs ls / copy / open through the gsutil command, for a machine without Hail."""

    @staticmethod
    def _run(args, path, binary=False):
        import subprocess
        r = subprocess.run(["gsutil", "-q"] + args, capture_output=True)
        if r.returncode:
            err = r.stderr.decode(errors="replace")
            if "matched no objects" in err or "No URLs matched" in err or "NotFound" in err:
                raise FileNotFoundError(path)
            raise OSError(f"gsutil {' '.join(args)}: {err.strip()[-300:]}")
        return r.stdout if binary else r.stdout.decode()

    @classmethod
    def ls(cls, path):
        from types import SimpleNamespace
        out = cls._run(["ls", path.rstrip("/") + "/"], path)
        return [SimpleNamespace(path=x.strip()) for x in out.splitlines() if x.strip()]

    @classmethod
    def copy(cls, src, dst):
        cls._run(["cp", src, dst], src)

    @classmethod
    def open(cls, path, mode="rb"):
        import io
        b = cls._run(["cat", path], path, binary=True)
        return io.BytesIO(b) if "b" in mode else io.StringIO(b.decode())


class _GcsFS:
    """hailtop.fs ls / copy / open through gcsfs."""

    def __init__(self):
        import gcsfs
        self.fs = gcsfs.GCSFileSystem()

    def ls(self, path):
        from types import SimpleNamespace
        return [SimpleNamespace(path=f"gs://{n}") for n in self.fs.ls(path.rstrip("/"), detail=False, refresh=True)]

    def copy(self, src, dst):
        if src.startswith("gs://"):
            self.fs.get_file(src, dst)
        else:
            self.fs.put_file(src, dst)

    def open(self, path, mode="rb"):
        return self.fs.open(path, mode)


_FS = {}


def _fs():
    """hailtop.fs, else gcsfs, else gsutil; chosen once per process."""
    pid = os.getpid()
    if pid not in _FS:
        try:
            import hailtop.fs as hfs
            _FS[pid] = hfs
        except ImportError:
            try:
                _FS[pid] = _GcsFS()
            except ImportError:
                _FS[pid] = _GsutilFS
    return _FS[pid]


def _names(directory: str) -> set:
    """Base names in a local or gs:// directory; empty if it does not exist."""
    try:
        if directory.startswith("gs://"):
            return {os.path.basename(e.path.rstrip("/")) for e in _fs().ls(directory)}
        return set(os.listdir(directory))
    except FileNotFoundError:
        return set()


def _get_bytes(path: str) -> bytes:
    if path.startswith("gs://"):
        with _fs().open(path, "rb") as f:
            return f.read()
    with open(path, "rb") as f:
        return f.read()


def _put(write: Callable[[str], None], dest: str):
    """write(local_path) produces a file, which is then placed at `dest` (atomically when local)."""
    import tempfile
    if dest.startswith("gs://"):
        with tempfile.TemporaryDirectory() as tmp:
            local = os.path.join(tmp, os.path.basename(dest))
            write(local)
            _fs().copy(local, dest)
    else:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        tmp = f"{dest}.tmp{os.getpid()}"
        write(tmp)
        os.replace(tmp, dest)


def list_cct_files(root: str) -> Dict[str, str]:
    """{phenotype: path} under a results root (ancestry, FlexRV META, production META or flat directory)."""
    out = {}
    if root.startswith("gs://"):
        names = [e.path.rstrip("/") for e in _fs().ls(root)]
    else:
        names = [os.path.join(root, n) for n in os.listdir(root)]
    for p in sorted(names):
        b = os.path.basename(p)
        if b.startswith("phenotype_"):
            out[b[len("phenotype_"):]] = f"{p}/{CCT_FILE}|{p}/{META_FILE}|{p}/{PROD_META_FILE}|{p}/{PROD_TIERS}"
        elif b.endswith(".tsv.gz"):
            out[b[:-len(".tsv.gz")]] = p
    return out


def read_cct(path: str, nrows: int = None, prod_tier: Optional[float] = None) -> Optional[pd.DataFrame]:
    """One phenotype's per-group CCT table, restricted to the columns used; None if absent."""
    want = set(["phenoname", "gene_id", "gene_symbol", "Group"] + GROUP_VALUES + META_COLS) | set(META_RENAME)
    kw = dict(sep="\t", usecols=lambda c: c in want, dtype={"phenoname": str, "trait_type": str}, nrows=nrows)
    for one in path.split("|"):
        if os.path.basename(one) in (PROD_META_FILE, PROD_TIERS):
            meta_export = os.path.basename(one) == PROD_META_FILE
            c = (production_meta_cct(one, nrows, prod_tier) if meta_export
                 else production_ancestry_cct(os.path.dirname(one), nrows, prod_tier))
            if c is None:
                continue
            c.attrs["is_meta"] = "production" if meta_export else "production_ancestry"
            c.attrs["directory"] = os.path.dirname(one)
            return c
        try:
            if one.startswith("gs://"):
                with _fs().open(one, "rb") as f:
                    c = pd.read_csv(f, compression="gzip", **kw)
            else:
                c = pd.read_csv(one, **kw)
        except FileNotFoundError:
            continue
        c = c.rename(columns=META_RENAME)
        c.attrs["is_meta"] = os.path.basename(one) == META_FILE
        c.attrs["directory"] = os.path.dirname(one) if os.path.basename(one) in (META_FILE, CCT_FILE) else None
        miss = [k for k in REQUIRED if k not in c.columns]
        if miss:
            raise ValueError(f"{one} lacks {', '.join(miss)}: " + (
                "this meta-analysis table predates the direction summaries, rerun --create-flexrv-meta "
                "--overwrite-meta" if os.path.basename(one) == META_FILE else
                "rerun the load (or the group-Cauchy backfill) of this phenotype"))
        return c
    return None


def _cauchy_t(p):
    """Per-test Cauchy contribution tan((0.5-p)pi), with the 1/(p pi) small-p limit."""
    p = np.clip(np.asarray(p, dtype=float), 1e-300, 1 - 1e-15)
    small = p < 1e-16
    return np.where(small, 1 / (np.where(small, p, 1) * np.pi), np.tan((0.5 - p) * np.pi))


def _cauchy_p(T):
    """Equal-weight CCT p from the mean Cauchy statistic."""
    T = np.asarray(T, dtype=float)
    return np.where(T > 1e15, 1 / (np.where(T > 1e15, T, 1) * np.pi), stats.cauchy.sf(T))


def read_weight_sets(directory: str) -> Optional[pd.DataFrame]:
    """Per-weight-set burden tests of one phenotype (flexRV_native exports); None if absent."""
    try:
        if directory.startswith("gs://"):
            names = [os.path.basename(e.path.rstrip("/")) for e in _fs().ls(directory)]
        else:
            names = os.listdir(directory)
    except FileNotFoundError:
        return None
    want = {"gene_id", "gene_symbol", "Run_group", "Weight", "max_MAF", "Pvalue_Burden", "Pvalue_Burden_log10",
            "BETA_Burden", "SE_Burden", "nEff_Burden", "MAC"}
    kw = dict(sep="\t", usecols=lambda c: c in want, compression="gzip", na_values=["NA"],
              dtype={"Run_group": "category", "Weight": "category"})
    parts = []
    for n in sorted(n for n in names if TIER_FILE.fullmatch(n)):
        parts.append(_read_tsv(f"{directory}/{n}", kw))
    if not parts or not {"Run_group", "nEff_Burden"} <= set(parts[0].columns):
        return None
    d = pd.concat(parts, ignore_index=True)
    for c in ("Run_group", "Weight"):
        d[c] = d[c].astype(str)
    return d


def _p_log10(d: pd.DataFrame, col: str) -> np.ndarray:
    """p-value column `col`, with p == 0 taken from `col`_log10."""
    p = d[col].to_numpy(dtype=float)
    if f"{col}_log10" in d.columns:
        lg = d[f"{col}_log10"].to_numpy(dtype=float)
        p = np.where((p == 0) & ~np.isnan(lg), np.power(10.0, -lg), p)
    return p


def _read_tsv(path: str, kw: dict, tries: int = 4) -> pd.DataFrame:
    """Local or gs:// table; a gs:// object is downloaded whole before parsing, with retries."""
    kw = dict(kw, low_memory=False)
    if not path.startswith("gs://"):
        return pd.read_csv(path, **kw)
    import tempfile
    import time
    for i in range(tries):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                local = os.path.join(tmp, os.path.basename(path))
                _fs().copy(path, local)
                return pd.read_csv(local, **kw)
        except (TimeoutError, OSError):
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


_LAST_READ = {}


def _cached_read(key, read):
    """Last production table read, so the all-tier and one-tier methods share a download."""
    if key not in _LAST_READ:
        d = read()
        _LAST_READ.clear()
        _LAST_READ[key] = d
    return _LAST_READ[key]


def production_cct(d: pd.DataFrame, tier: Optional[float] = None) -> pd.DataFrame:
    """Per-group table of the unweighted production run from its per-tier rows.
    tier: use this max MAF tier alone, with no combination over tiers."""
    cauchy = d[d.annotation == "Cauchy"]
    d = d[(d.annotation != "Cauchy") & (d.max_MAF > 0) & d.BETA_Burden.notna()]
    if tier:
        cauchy, d = cauchy.iloc[:0], d[np.isclose(pd.to_numeric(d.max_MAF, errors="coerce"), tier, rtol=1e-6, atol=0)]
    d = d.sort_values("max_MAF", kind="stable").drop_duplicates(["gene_id", "annotation", "MAC"])
    d = d.sort_values("MAC", ascending=False, kind="stable").drop_duplicates(["gene_id", "annotation", "max_MAF"])
    d = d.rename(columns={"annotation": "Run_group"}).assign(Weight="Beta_1_25", nEff_Burden=np.nan)
    out = neff_floor_cct(d, 0)[0]
    if "Pvalue" in d.columns:
        s = pd.DataFrame({"gene_id": d.gene_id.to_numpy(), "Group": d.Run_group.to_numpy(),
                          "p": _p_log10(d, "Pvalue")}).dropna(subset=["p"])
        t = s.assign(_t=_cauchy_t(s.p)).groupby(["gene_id", "Group"])._t.mean()
        out = out.merge(pd.Series(_cauchy_p(t.to_numpy()), index=t.index, name="Pvalue_skato_cct"),
                        left_on=["gene_id", "Group"], right_index=True, how="left")
    if len(cauchy):
        g = pd.DataFrame({"gene_id": cauchy.gene_id.to_numpy(),
                          "Pvalue_cauchy_burden": _p_log10(cauchy, "Pvalue_Burden"),
                          "Pvalue_cauchy_skato": _p_log10(cauchy, "Pvalue") if "Pvalue" in cauchy.columns
                          else np.nan}).groupby("gene_id").min()
        out = out.merge(g, left_on="gene_id", right_index=True, how="left")
    return out


def production_meta_cct(path: str, nrows: int = None, tier: Optional[float] = None) -> Optional[pd.DataFrame]:
    """Per-group table from the production cross-ancestry meta-analysis export; None if absent."""
    want = {"gene_id", "gene_symbol", "annotation", "max_MAF", "MAC", "META_Stats_Burden", "Pvalue_Burden",
            "Pvalue_Burden_log10", "Pvalue", "Pvalue_log10"}
    kw = dict(sep="\t", usecols=lambda c: c in want, compression="gzip", na_values=["NA"], nrows=nrows)
    try:
        d = _cached_read((path, nrows), lambda: _read_tsv(path, kw))
    except FileNotFoundError:
        return None
    if "META_Stats_Burden" not in d.columns:
        return None
    return production_cct(d.rename(columns={"META_Stats_Burden": "BETA_Burden"}).assign(SE_Burden=1.0), tier)


def production_ancestry_cct(directory: str, nrows: int = None,
                            tier: Optional[float] = None) -> Optional[pd.DataFrame]:
    """Per-group table from a production v8 ancestry directory's per-tier exports; None if absent."""
    try:
        if directory.startswith("gs://"):
            names = [os.path.basename(e.path.rstrip("/")) for e in _fs().ls(directory)]
        else:
            names = os.listdir(directory)
    except FileNotFoundError:
        return None
    names = sorted(n for n in names if PROD_TIER_FILE.fullmatch(n))
    if not names:
        return None
    want = {"gene_id", "gene_symbol", "annotation", "max_MAF", "MAC", "BETA_Burden", "SE_Burden", "Pvalue_Burden",
            "Pvalue_Burden_log10", "Pvalue", "Pvalue_log10"}
    kw = dict(sep="\t", usecols=lambda c: c in want, compression="gzip", na_values=["NA"], nrows=nrows)
    d = _cached_read((directory, nrows), lambda: pd.concat([_read_tsv(f"{directory}/{n}", kw) for n in names],
                                                           ignore_index=True))
    return production_cct(d, tier)


def neff_floor_cct(d: pd.DataFrame, min_neff: float) -> (pd.DataFrame, dict):
    """Per-group table recomputed over the weight sets with nEff_Burden >= min_neff.
    Returns the table and the counts of tests read / dropped."""
    d = d.assign(p=_p_log10(d, "Pvalue_Burden"))
    d = d[d.p.notna()]
    key = ["gene_id", "Run_group", "Weight", "max_MAF"]
    if d.duplicated(key).any():
        d = d.sort_values("MAC", ascending=False, kind="stable").drop_duplicates(key)
    sparse = (d.nEff_Burden < min_neff).to_numpy()
    counts = dict(tests=len(d), dropped=int(sparse.sum()),
                  groups=d.groupby(["gene_id", "Run_group"], observed=True).ngroups)
    d = d[~sparse]
    p, sg = d.p.to_numpy(), np.sign(d.BETA_Burden.to_numpy(dtype=float))
    nom = p < SIGN_P
    t = pd.DataFrame({
        "gene_id": d.gene_id.to_numpy(), "Group": d.Run_group.to_numpy(), "p": p, "MAC": d.MAC.to_numpy(),
        "_t": _cauchy_t(p), "_pos": sg > 0, "_neg": sg < 0, "_pos_nom": (sg > 0) & nom, "_neg_nom": (sg < 0) & nom,
        "_t_pos": _cauchy_t(np.where(sg > 0, p / 2, 1 - p / 2)),
        "_t_neg": _cauchy_t(np.where(sg < 0, p / 2, 1 - p / 2)),
    }, index=d.index)
    g = t.groupby(["gene_id", "Group"])
    out = g.agg(n_tests=("_t", "size"), MAC=("MAC", "max"), cct=("_t", "mean"),
                n_pos=("_pos", "sum"), n_neg=("_neg", "sum"), n_pos_nom=("_pos_nom", "sum"),
                n_neg_nom=("_neg_nom", "sum"), t_pos=("_t_pos", "mean"), t_neg=("_t_neg", "mean"))
    out["Pvalue_cct"] = _cauchy_p(out.cct)
    out["Pvalue_cct_pos"] = _cauchy_p(out.t_pos)
    out["Pvalue_cct_neg"] = _cauchy_p(out.t_neg)
    top = d.loc[g.p.idxmin()]
    top = top.set_index([top.gene_id, top.Run_group.rename("Group")])
    out["BETA_top"], out["SE_top"], out["max_MAF_top"] = top.BETA_Burden, top.SE_Burden, top.max_MAF
    out = out.drop(columns=["cct", "t_pos", "t_neg"]).reset_index()
    counts["groups_lost"] = counts["groups"] - len(out)
    sym = d.drop_duplicates("gene_id").set_index("gene_id").gene_symbol
    out.insert(1, "gene_symbol", out.gene_id.map(sym))
    return out, counts


def cct_meta(c: pd.DataFrame) -> dict:
    """trait_type / n_cases / n_controls written by the pipeline (empty for older tables)."""
    return {k: c[k].iloc[0] for k in META_COLS if k in c.columns and len(c) and pd.notna(c[k].iloc[0])}


def gene_table(c: pd.DataFrame, pheno: str, plof_min_mac: float = PLOF_MIN_MAC) -> pd.DataFrame:
    """Per-gene table of one phenotype: pLoF / missense / combined CCTs and the directional pLoF p.
    pLoF tests with MAC < `plof_min_mac` are set to missing; missense and combined p are never filtered."""
    c = c[c.Group.isin(GROUPS)]
    w = c[["gene_id", "gene_symbol"]].drop_duplicates("gene_id")
    for grp, tag in GROUPS.items():
        x = c[c.Group == grp].drop_duplicates("gene_id").set_index("gene_id")
        x = x[[v for v in GROUP_VALUES if v in x.columns]].add_suffix(f"_{tag}")
        w = w.merge(x, left_on="gene_id", right_index=True, how="left")
    any_nom = (w.n_pos_nom_mis + w.n_neg_nom_mis) > 0
    pos = np.where(any_nom, w.n_pos_nom_mis, w.n_pos_mis)
    neg = np.where(any_nom, w.n_neg_nom_mis, w.n_neg_mis)
    s = np.where((pos > 0) & (neg == 0), 1, np.where((neg > 0) & (pos == 0), -1, 0))
    w = w.reset_index(drop=True)

    def v(name):
        return w[name].to_numpy() if name in w.columns else np.full(len(w), np.nan)

    out = pd.DataFrame({
        "pheno": pheno, "gene_id": w.gene_id.values, "symbol": w.gene_symbol.values,
        "gene": (w.gene_id + "_" + w.gene_symbol.fillna("nan").astype(str)).values,
        "p_plof_cct": w.Pvalue_cct_plof.values, "p_mis_cct": w.Pvalue_cct_mis.values,
        "p_comb_cct": w.Pvalue_cct_comb.values,
        "s_mis": np.where(w.n_tests_mis.notna(), s, np.nan),
        "n_sign_tests": np.where(any_nom, w.n_pos_nom_mis + w.n_neg_nom_mis, w.n_pos_mis + w.n_neg_mis),
        "MAC_plof": w.MAC_plof.values, "MAC_mis": w.MAC_mis.values, "n_plof_tests": w.n_tests_plof.values,
        "BETA_top_comb": v("BETA_top_comb"), "SE_top_comb": v("SE_top_comb"),
        "max_MAF_top_comb": v("max_MAF_top_comb"),
        "p_plof_skato": v("Pvalue_skato_cct_plof"), "p_mis_skato": v("Pvalue_skato_cct_mis"),
        "p_comb_skato": v("Pvalue_skato_cct_comb"),
    })
    out["Z_top_comb"] = v("Z_top_comb") if "Z_top_comb" in w.columns else out.BETA_top_comb / out.SE_top_comb
    out["p_plof_dir"] = np.select([out.s_mis == 1, out.s_mis == -1],
                                  [w.Pvalue_cct_pos_plof.values, w.Pvalue_cct_neg_plof.values], np.nan)
    out["p_plof_opp"] = np.select([out.s_mis == 1, out.s_mis == -1],
                                  [w.Pvalue_cct_neg_plof.values, w.Pvalue_cct_pos_plof.values], np.nan)
    pp, pn = w.Pvalue_cct_pos_plof.to_numpy(dtype=float), w.Pvalue_cct_neg_plof.to_numpy(dtype=float)
    out["s_plof"] = np.where(np.isnan(pp) | np.isnan(pn), np.nan, np.where(pp < pn, 1.0, np.where(pn < pp, -1.0, 0.0)))
    out["p_plof_cct_all"] = out.p_plof_cct
    for col, name in (("Pvalue_cauchy_burden", "p_cauchy_burden"), ("Pvalue_cauchy_skato", "p_cauchy_skato")):
        out[name] = (out.gene_id.map(c.drop_duplicates("gene_id").set_index("gene_id")[col])
                     if col in c.columns else np.nan)
    low = (out.MAC_plof < plof_min_mac).to_numpy()
    out.loc[low, ["p_plof_cct", "p_plof_dir", "p_plof_opp"]] = np.nan
    out["plof_mac_lt5"] = out.p_plof_cct.isna() & (low | ((w.MAC_comb - w.MAC_mis.fillna(0)).values > 0))
    return out


def cct_loader(root: str, plof_min_mac: float = PLOF_MIN_MAC, min_neff: float = MIN_NEFF,
               prod_tier: Optional[float] = None, cache: Optional[str] = None,
               label: str = "weighted", plof_root: Optional[str] = None,
               cct_sets: Optional[tuple] = None) -> Callable[[str], Optional[pd.DataFrame]]:
    """pheno -> gene_table reader for `root`, with optional pLoF root, nEff floor and cache."""
    import json
    files = list_cct_files(root)
    plof_files = list_cct_files(plof_root) if plof_root else {}
    neff = dict(min_neff=min_neff, phenotypes=0, tests=0, dropped=0, groups=0, groups_lost=0, unfiltered=[],
                meta=0, production_meta=0, production_ancestry=0)
    key = dict(root=root.rstrip("/"), plof_min_mac=float(plof_min_mac), min_neff=float(min_neff),
               prod_tier=float(prod_tier) if prod_tier else None)
    if plof_root:
        key["plof_root"] = plof_root.rstrip("/")
    if cct_sets:
        key["cct_sets"] = list(cct_sets)
    cdir = f"{cache.rstrip('/')}/{label}" if cache else None

    def build(pheno):
        c = read_cct(files[pheno], prod_tier=prod_tier) if pheno in files else None
        if c is None:
            return None, {}
        n = {}
        if c.attrs.get("is_meta"):
            n[{"production": "production_meta", "production_ancestry": "production_ancestry"}.get(
                c.attrs["is_meta"], "meta")] = 1
        elif min_neff > 0:
            sets = read_weight_sets(c.attrs["directory"]) if c.attrs.get("directory") else None
            if sets is None:
                n["unfiltered"] = [pheno]
            else:
                if cct_sets and "Weight" in sets.columns:
                    sets = sets[sets.Weight.isna() | sets.Weight.isin(cct_sets)]
                f, k = neff_floor_cct(sets, min_neff)
                for col in META_COLS + ["phenoname"]:
                    if col in c.columns and len(c):
                        f[col] = c[col].iloc[0]
                c = f
                n = dict(phenotypes=1, **{x: int(k[x]) for x in ("tests", "dropped", "groups", "groups_lost")})
        if plof_root:
            q = read_cct(plof_files[pheno]) if pheno in plof_files else None
            if q is None:
                raise FileNotFoundError(f"no pLoF table for {pheno} under --plof-root {plof_root}")
            q = q[q.Group == "pLoF"].drop(columns=[k for k in META_COLS + ["phenoname"] if k in q.columns])
            for col in META_COLS + ["phenoname"]:
                if col in c.columns and len(c):
                    q[col] = c[col].iloc[0]
            attrs = dict(c.attrs)
            c = pd.concat([c[c.Group != "pLoF"], q], ignore_index=True)
            c.attrs.update(attrs)
        return gene_table(c, pheno, plof_min_mac), n

    def load(pheno):
        if cdir and pheno in load.cached:
            import io
            info = json.loads(_get_bytes(f"{cdir}/{pheno}.json"))
            if info["key"] != key:
                raise ValueError(f"{cdir}/{pheno}.json was built with {info['key']}, this run asks for {key}: "
                                 f"use another --cache directory")
            d, n = pd.read_parquet(io.BytesIO(_get_bytes(f"{cdir}/{pheno}.parquet"))), info["neff"]
        else:
            d, n = build(pheno)
            if cdir and d is not None:
                _put(lambda path: d.to_parquet(path, index=False), f"{cdir}/{pheno}.parquet")
                _put(lambda path: open(path, "w").write(json.dumps(dict(key=key, neff=n))), f"{cdir}/{pheno}.json")
                load.cached.add(pheno)
        for k, v in n.items():
            neff[k] += v
        return d

    def meta(pheno):
        c = read_cct(files[pheno], nrows=1) if pheno in files else None
        return {} if c is None else cct_meta(c)

    def refresh():
        load.cached = {x[:-len(".json")] for x in _names(cdir) if x.endswith(".json")} if cdir else set()

    load.phenotypes = list(files)
    load.meta = meta
    load.neff = neff
    load.refresh = refresh
    refresh()
    return load


_WORKER_LOADERS = {}


def _fill_one(specs: tuple, pheno: str):
    """Worker of fill_cache: build one phenotype's cache entries for every method."""
    try:
        for spec in specs:
            if spec not in _WORKER_LOADERS:
                label, root, plof_min_mac, min_neff, prod_tier, cache, plof_root, cct_sets = spec
                _WORKER_LOADERS[spec] = cct_loader(root, plof_min_mac, min_neff, prod_tier, cache, label, plof_root,
                                                   cct_sets)
            f = _WORKER_LOADERS[spec]
            if pheno not in f.cached:
                f(pheno)
        return pheno, None
    except Exception as e:
        return pheno, f"{type(e).__name__}: {e}"


def fill_cache(specs: tuple, loaders: Dict[str, Callable], phenos, jobs: int = 1, log=print) -> list:
    """Build the missing cache entries of `phenos` in parallel; returns the phenotypes that failed."""
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    todo = [p for p in phenos if any(p in f.phenotypes and p not in f.cached for f in loaders.values())]
    log(f"cache: {len(phenos) - len(todo)} of {len(phenos)} phenotypes present, {len(todo)} to build "
        f"({jobs} at a time)")
    failed, t0 = [], time.time()
    if not todo:
        return failed

    def done(i, pheno, err):
        if err:
            failed.append(pheno)
            log(f"  cache: {pheno} FAILED: {err}")
        if i % 10 == 0 or i == len(todo):
            log(f"  cache: {i}/{len(todo)} built, {(time.time() - t0) / 60:.1f} min")

    if jobs <= 1:
        for i, p in enumerate(todo, 1):
            done(i, *_fill_one(specs, p))
    else:
        import multiprocessing
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
            for i, fut in enumerate(as_completed([ex.submit(_fill_one, specs, p) for p in todo]), 1):
                done(i, *fut.result())
    for f in loaders.values():
        f.refresh()
    return failed


def is_null_name(pheno: str) -> bool:
    return pheno.startswith("random_")


def read_manifest(path: str, ancestry: Optional[str] = None) -> pd.DataFrame:
    """phenoname, trait_type, n_cases, n_controls[, is_null, ancestry]."""
    m = pd.read_csv(path, dtype={"phenoname": str})
    if ancestry and "ancestry" in m.columns:
        m = m[m.ancestry.str.upper() == ancestry.upper()]
    m = m.drop_duplicates("phenoname").set_index("phenoname")
    if "is_null" not in m.columns:
        m["is_null"] = [is_null_name(p) or c == "random_phenotype"
                        for p, c in zip(m.index, m.get("category", pd.Series("", index=m.index)))]
    return m[["trait_type", "n_cases", "n_controls", "is_null"]]


def classify(meta: pd.DataFrame) -> pd.DataFrame:
    """Adds kind, binary, case_frac and the fit / test role of each binary null."""
    m = meta.copy()
    binary = m.trait_type.astype(str).str.lower().eq("binary")
    m["binary"] = binary
    m["kind"] = np.where(m.is_null, np.where(binary, "null_binary", "null_continuous"),
                         np.where(binary, "binary", "quantitative"))
    nc, nn = pd.to_numeric(m.n_cases, errors="coerce"), pd.to_numeric(m.n_controls, errors="coerce")
    m["case_frac"] = np.where(binary, nc / (nc + nn), np.nan)
    pool = m[(m.kind == "null_binary") & (m.case_frac >= NULL_REF_MIN_PREV)].sort_values("case_frac")
    m["null_ref_pool"] = m.index.isin(pool.index)
    m["null_ref_role"] = ""
    m.loc[pool.index[0::2], "null_ref_role"] = "fit"
    m.loc[pool.index[1::2], "null_ref_role"] = "test"
    m["null_fpr_pool"] = (m.kind == "null_continuous") | ((m.kind == "null_binary") &
                                                          (m.case_frac >= NULL_FPR_MIN_PREV))
    return m


def null_ref(nulls: pd.DataFrame, phenos, col: str = "p_plof_dir") -> dict:
    """Binary empirical reference: sorted directional pLoF p of binary-null genes, per direction."""
    n = nulls[nulls.pheno.isin(phenos) & nulls[col].notna()]
    return {s: np.sort(n.loc[n.s_mis == s, col].values) for s in (1, -1)}


def emp_p(p, s, ref):
    """(1 + #null <= p) / (1 + n_null), against null genes with the same missense direction."""
    p = np.asarray(p, float)
    s = np.asarray(s)
    out = np.full(len(p), np.nan)
    for sv in (1, -1):
        r = ref[sv]
        if len(r) == 0:
            continue
        k = (s == sv) & ~np.isnan(p)
        out[k] = (np.searchsorted(r, p[k], side="right") + 1) / (len(r) + 1)
    return out


NOVELTY_TESTS = [("PROD_plof", "prod_pLoF"), ("PROD_plof_mis", "prod_pLoF;missenseLC"),
                 ("PROD_mis", "prod_missenseLC"), ("PROD_SKATO_plof", "prod_SKATO_pLoF"),
                 ("PROD_SKATO_plof_mis", "prod_SKATO_pLoF;missenseLC"), ("PROD_SKATO_mis", "prod_SKATO_missenseLC"),
                 ("PROD_cauchy", "prod_Cauchy"), ("PROD_SKATO_cauchy", "prod_SKATO_Cauchy")]


def novelty(d: pd.DataFrame, alpha: float, has_ref: bool):
    """"new" unless some production test of the gene (burden, SKAT-O or Cauchy row) is < alpha."""
    if not has_ref:
        return np.full(len(d), "NA", dtype=object)
    t = [(c, lab) for c, lab in NOVELTY_TESTS if c in d.columns]
    return np.select([d[c] < alpha for c, _ in t], [lab for _, lab in t], "new")


def evidence(d: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Steps 1-2: combined-mask hits on real phenotypes, by which single-mask CCTs are < alpha."""
    H = d[~d.kind.str.startswith("null") & (d.p_comb_cct < alpha)].copy()
    ps, ms = H.p_plof_cct < alpha, H.p_mis_cct < alpha
    H["evidence"] = np.select([ps & ms, ps, ms], ["both", "pLoF_only", "missense_only"], "joint_only")
    return H


def attribution(d: pd.DataFrame, ref: Optional[dict], alpha: float, has_ref: bool, entry: Optional[float] = None,
                lo: float = 0.0, ref_opp: Optional[dict] = None):
    """Step 3: genes with missense CCT < entry get one directional pLoF test each.
    Binary traits use the empirical p against the binary nulls."""
    A = d[~d.kind.str.startswith("null") & (d.p_mis_cct < (alpha if entry is None else entry))
          & (d.p_mis_cct >= lo)].copy()
    use_emp = A.binary.values & (ref is not None)
    A["p_attr"] = A.p_plof_dir.values
    if ref is not None:
        A.loc[use_emp, "p_attr"] = emp_p(A.p_plof_dir.values[use_emp], A.s_mis.values[use_emp], ref)
    A["p_attr_source"] = np.where(use_emp, "binary_empirical", np.where(A.binary, "binary_raw", "raw"))
    has_plof = A.p_plof_cct.notna()
    ambiguous = has_plof & (A.s_mis == 0)
    tested = has_plof & ~ambiguous & A.p_attr.notna()
    n_test = int(tested.sum())
    A["tested"] = tested
    A["attr"] = np.select(
        [~has_plof & A.plof_mac_lt5, ~has_plof, ambiguous,
         tested & (A.p_attr < 0.05 / max(n_test, 1)), tested & (A.p_attr < 0.05)],
        ["pLoF_MAC_lt5", "no_pLoF_test", "direction_ambiguous", "LoF_like_strict", "LoF_like_suggestive"],
        "not_LoF_like")
    A["p_attr_opp"] = A.p_plof_opp.values if "p_plof_opp" in A.columns else np.nan
    if ref_opp is not None and "p_plof_opp" in A.columns:
        A.loc[use_emp, "p_attr_opp"] = emp_p(A.p_plof_opp.values[use_emp], A.s_mis.values[use_emp], ref_opp)
    A["opposite_direction"] = (A.attr == "not_LoF_like") & (A.p_attr_opp < 0.05 / max(n_test, 1))
    A["novelty"] = novelty(A, alpha, has_ref)
    return A, n_test


@dataclass
class Collected:
    nulls: Dict[str, list] = field(default_factory=dict)
    cand: Dict[str, list] = field(default_factory=dict)
    conc: Dict[str, list] = field(default_factory=dict)
    fpr: list = field(default_factory=list)
    check: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    calib: Optional[NullCalibration] = None


def _annotate(d, pheno, mrow):
    d = d.assign(kind=mrow.kind, binary=bool(mrow.binary), case_frac=mrow.case_frac)
    d["E_plof"] = d.MAC_plof * d.case_frac
    return d


def _cross(tables: dict) -> dict:
    """Production p-values (novelty) and the other method's combined p onto each method's table."""
    prod = tables.get("production")
    if prod is not None:
        ref = prod[["gene_id", "p_plof_cct_all", "p_mis_cct", "p_comb_cct", "p_plof_skato", "p_mis_skato",
                    "p_comb_skato", "p_cauchy_burden", "p_cauchy_skato"]].drop_duplicates("gene_id").rename(
            columns={"p_plof_cct_all": "PROD_plof", "p_mis_cct": "PROD_mis", "p_comb_cct": "PROD_plof_mis",
                     "p_plof_skato": "PROD_SKATO_plof", "p_mis_skato": "PROD_SKATO_mis",
                     "p_comb_skato": "PROD_SKATO_plof_mis", "p_cauchy_burden": "PROD_cauchy",
                     "p_cauchy_skato": "PROD_SKATO_cauchy"})
    p1 = tables.get("production_001")
    if p1 is not None:
        ref1 = p1[["gene_id", "p_plof_cct_all", "p_mis_cct", "p_comb_cct", "p_plof_skato", "p_mis_skato",
                   "p_comb_skato"]].drop_duplicates("gene_id").rename(
            columns={"p_plof_cct_all": "PROD001_plof", "p_mis_cct": "PROD001_mis", "p_comb_cct": "PROD001_plof_mis",
                     "p_plof_skato": "PROD001_SKATO_plof", "p_mis_skato": "PROD001_SKATO_mis",
                     "p_comb_skato": "PROD001_SKATO_plof_mis"})
    out = {}
    for m, d in tables.items():
        d = d.merge(ref1, on="gene_id", how="left") if p1 is not None else d.assign(**{c: np.nan for c in PROD001_COLS})
        if prod is not None:
            d = d.merge(ref, on="gene_id", how="left")
            other = [o for o in tables if o != m]
            if other:
                o = tables[other[0]][["gene_id", "p_comb_cct"]].drop_duplicates("gene_id")
                d = d.merge(o.rename(columns={"p_comb_cct": "other_p_comb_cct"}), on="gene_id", how="left")
        else:
            d = d.assign(PROD_plof=np.nan, PROD_mis=np.nan, PROD_plof_mis=np.nan, PROD_SKATO_plof=np.nan,
                         PROD_SKATO_mis=np.nan, PROD_SKATO_plof_mis=np.nan, PROD_cauchy=np.nan,
                         PROD_SKATO_cauchy=np.nan)
        out[m] = d
    return out


def _conc_counts(d, alpha):
    x = d[d.p_plof_dir.notna() & (d.s_mis != 0)]
    mb = list(MB)
    mb[1] = alpha
    b = pd.cut(x.p_mis_cct, mb, labels=MBL, right=False)
    g = (x.p_plof_dir < 0.5).groupby(b, observed=True).agg(["size", "sum"]).reset_index()
    return g.rename(columns={"p_mis_cct": "mbin"}).assign(
        tt="binary" if bool(d.binary.iloc[0]) else "quantitative", real=not d.kind.iloc[0].startswith("null"))


def collect(loaders: Dict[str, Callable], meta: pd.DataFrame, alpha: float = ALPHA, keep_p: float = None,
            check_n: int = 5000, log=print, calibrate: bool = False) -> (Collected, dict):
    """Two passes over the phenotypes: nulls (kept in full), then real phenotypes (reduced).
    Returns the collected pieces and the matched-FPR thresholds."""
    keep_p = alpha if keep_p is None else max(keep_p, alpha)
    col = Collected()
    for m in loaders:
        col.nulls[m], col.cand[m], col.conc[m] = [], [], []

    raw_null = {}

    def load(pheno):
        tables = {}
        for m, f in loaders.items():
            d = raw_null.pop(pheno) if m == "weighted" and pheno in raw_null else f(pheno)
            if d is not None and len(d):
                tables[m] = d
        if "weighted" not in tables:
            col.missing.append(pheno)
            return None
        if col.calib is not None:
            tables["weighted"] = col.calib.apply(tables["weighted"], pheno)
        return {m: _annotate(d, pheno, meta.loc[pheno]) for m, d in _cross(tables).items()}

    nulls = [p for p in meta.index if meta.loc[p, "kind"].startswith("null")]
    reals = [p for p in meta.index if p not in set(nulls)]
    log(f"phenotypes: {len(nulls)} null, {len(reals)} real")
    if calibrate:
        counts = {}
        for p in nulls:
            d = loaders["weighted"](p)
            if d is None or not len(d):
                continue
            raw_null[p] = d
            if meta.loc[p, "null_fpr_pool"]:
                counts[p] = {c: null_counts(d[c].to_numpy()) for c in CALIBRATED_COLS}
        cal = NullCalibration(counts, CALIBRATED_COLS)
        if cal.ok:
            col.calib = cal
            log(f"null calibration: fitted on {len(counts)} null phenotypes; weighted "
                f"{' and '.join(CALIBRATED_COLS)} are calibrated (raw values in *_raw)")
        else:
            log(f"null calibration SKIPPED: {len(counts)} null phenotypes in the pool are too few to fit "
                f"the tail (about 50,000 null genes needed); p-values used as read")
    for i, p in enumerate(nulls):
        t = load(p)
        if t is None:
            continue
        for m, d in t.items():
            col.nulls[m].append(d)
            col.conc[m].append(_conc_counts(d, alpha).assign(method=m))
    thr = {}
    for m in loaders:
        n = pd.concat(col.nulls[m]) if col.nulls[m] else None
        for tt, kind in [("quantitative", "null_continuous"), ("binary", "null_binary")]:
            if n is None:
                continue
            ok = meta.index[meta.null_fpr_pool & (meta.kind == kind)]
            nl = n[n.pheno.isin(ok)].p_comb_cct.dropna()
            for f in FPRS:
                if len(nl):
                    thr[(m, tt, f)] = (float(np.quantile(nl, f)), len(nl))

    rng = np.random.default_rng(0)
    for i, p in enumerate(reals):
        if i % 100 == 0:
            log(f"  real phenotypes read: {i}/{len(reals)}")
        t = load(p)
        if t is None:
            continue
        for m, d in t.items():
            col.cand[m].append(d[(d.p_comb_cct < keep_p) | (d.p_mis_cct < keep_p) | (d.p_plof_cct < alpha)
                                 | (d.PROD_plof < alpha)])
            col.conc[m].append(_conc_counts(d, alpha).assign(method=m))
            tt = "binary" if bool(d.binary.iloc[0]) else "quantitative"
            for f in FPRS:
                if (m, tt, f) in thr:
                    col.fpr.append(dict(trait_type=tt, fpr=f, method=m, pheno=p,
                                        real_hits=int((d.p_comb_cct < thr[(m, tt, f)][0]).sum())))
        w = t["weighted"]
        x = w.dropna(subset=["p_plof_cct", "PROD_plof"])
        if len(x):
            idx = rng.choice(len(x), size=min(check_n, len(x)), replace=False) if check_n < len(x) else slice(None)
            col.check.append(x.iloc[idx][["pheno", "gene_id", "symbol", "kind", "p_plof_cct", "PROD_plof"]])
    for d in col.nulls.get("weighted", []):
        x = d.dropna(subset=["p_plof_cct", "PROD_plof"])
        if len(x):
            col.check.append(x[["pheno", "gene_id", "symbol", "kind", "p_plof_cct", "PROD_plof"]])
    if col.missing:
        log(f"no weighted CCT table for {len(col.missing)} phenotypes: {', '.join(col.missing[:20])}"
            + (" ..." if len(col.missing) > 20 else ""))
    return col, thr
class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def build_meta(args, loaders):
    """Phenotype metadata: the manifest if given, else the columns written by the pipeline."""
    phenos = loaders["weighted"].phenotypes
    if args.phenotypes:
        keep = set(args.phenotypes.split(","))
        phenos = [p for p in phenos if p in keep]
    if args.manifest:
        m = read_manifest(args.manifest, args.ancestry)
        miss = [p for p in phenos if p not in m.index]
        if miss:
            print(f"WARNING: {len(miss)} phenotypes not in the manifest are skipped: {', '.join(miss[:20])}")
        return classify(m.loc[[p for p in phenos if p in m.index]])
    rows = {}
    for p in phenos:
        md = loaders["weighted"].meta(p)
        if "trait_type" not in md:
            print(f"WARNING: {p}: no trait_type column (table predates the pipeline metadata); pass --manifest")
            continue
        rows[p] = dict(trait_type=md["trait_type"], n_cases=md.get("n_cases"), n_controls=md.get("n_controls"),
                       is_null=is_null_name(p))
    return classify(pd.DataFrame.from_dict(rows, orient="index"))


def report(col: Collected, thr: dict, meta: pd.DataFrame, out: str, alpha: float, say,
           entry: Optional[float] = None, joint_entry: float = JOINT_ENTRY):
    """Main report: null calibration, discovery, attribution and concordance tables."""
    entry = alpha if entry is None else entry
    if col.calib is not None:
        ct = col.calib.table(alpha)
        ct.to_csv(os.path.join(out, "b_null_calibration.tsv"), sep="\t", index=False)
        say("\n## Null calibration of the weighted CCT p-values (factor = observed / expected null genes)")
        say(ct.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        say("Every weighted missense / combined p below is calibrated; null phenotypes with the curve "
            "fitted on the other nulls.")
    methods = [m for m in METHODS if col.nulls.get(m) or col.cand.get(m)]
    has_prod = "production" in methods
    nulls = {m: pd.concat(col.nulls[m], ignore_index=True) if col.nulls[m] else None for m in methods}
    cand = {m: pd.concat(col.cand[m], ignore_index=True) for m in methods}
    pool = list(meta.index[meta.null_ref_pool])
    fit, test = list(meta.index[meta.null_ref_role == "fit"]), list(meta.index[meta.null_ref_role == "test"])
    meta.to_csv(os.path.join(out, "phenotypes.tsv"), sep="\t", index_label="pheno")
    say(f"alpha = {alpha}")
    say(meta.groupby("kind").size().to_string())
    say(f"binary null reference pool (case fraction >= cutoff): {', '.join(pool) or 'none'}")
    for m in methods:
        if nulls[m] is not None:
            nulls[m].to_parquet(os.path.join(out, f"gene_table_null_{m}.parquet"), index=False)
        cand[m].to_parquet(os.path.join(out, f"candidates_{m}.parquet"), index=False)

    say("\n## 0. Weighted-run pLoF CCT vs production pLoF burden CCT (sampled gene x pheno, real + null)")
    rows = []
    if col.check:
        chk = pd.concat(col.check, ignore_index=True)
        la, lb = -np.log10(chk.p_plof_cct), -np.log10(chk.PROD_plof)
        r = dict(comparison="pLoF CCT vs production pLoF burden", n=len(chk),
                 spearman=stats.spearmanr(chk.p_plof_cct, chk.PROD_plof)[0],
                 pearson_log10=np.corrcoef(la, lb)[0, 1], med_abs_dlog10=np.median(np.abs(la - lb)))
        rows.append(r)
        say(f"n={r['n']:,} spearman={r['spearman']:.4f} pearson(-log10)={r['pearson_log10']:.4f} "
            f"median|dlog10|={r['med_abs_dlog10']:.3f}")
    else:
        say("no production run given / no overlapping pLoF tests")
    pd.DataFrame(rows).to_csv(os.path.join(out, "z_data_checks.tsv"), sep="\t", index=False)

    say("\n## A. Null phenotypes")
    for m in methods:
        n = nulls[m]
        if n is None:
            say(f"{m}: no null phenotypes")
            continue
        say(f"{m}: null hits at alpha  combined {(n.p_comb_cct < alpha).sum()}  missense {(n.p_mis_cct < alpha).sum()}"
            f"  pLoF {(n.p_plof_cct < alpha).sum()}   (null gene x pheno: {len(n):,})")

    say("\n## B. Directional pLoF p on null phenotypes (expected 0.05 / 0.01 / 0.001)")
    say("method | set | n | <0.05 | <0.01 | <0.001")
    rows, refs = [], {}
    for m in methods:
        refs[m] = None
        if nulls[m] is None:
            continue
        n = nulls[m][nulls[m].p_plof_dir.notna()]
        nc, nb = n.kind == "null_continuous", n.pheno.isin(pool)
        risk, prot = n.s_mis == 1, n.s_mis == -1
        sets = [("continuous, all", nc, "raw"), ("continuous, missense +", nc & risk, "raw"),
                ("continuous, missense -", nc & prot, "raw"),
                ("continuous, missense p<0.01", nc & (n.p_mis_cct < 0.01), "raw"),
                ("binary, risk (missense +)", nb & risk, "raw"), ("binary, protective (missense -)", nb & prot, "raw")]
        held = None
        if fit and test:
            held = emp_p(n.p_plof_dir.values, n.s_mis.values, null_ref(nulls[m], fit))
            tst = n.pheno.isin(test)
            sets += [("binary, risk, empirical p, held-out", tst & risk, "held"),
                     ("binary, protective, empirical p, held-out", tst & prot, "held"),
                     ("binary, risk, empirical p, held-out, missense p<0.01", tst & risk & (n.p_mis_cct < 0.01), "held")]
        for name, msk, src in sets:
            x = n.loc[msk, "p_plof_dir"] if src == "raw" else pd.Series(held[msk.values])
            if not len(x):
                continue
            r = dict(method=m, set=name, n=len(x), lt05=(x < .05).mean(), lt01=(x < .01).mean(),
                     lt001=(x < .001).mean())
            rows.append(r)
            say(f"{m} | {name} | {r['n']:,} | {r['lt05']:.4f} | {r['lt01']:.4f} | {r['lt001']:.5f}")
        say(f"{m}: null genes with ambiguous missense direction: {(nulls[m].s_mis == 0).mean():.3f}")
        if pool:
            refs[m] = null_ref(nulls[m], pool)
            say(f"{m}: binary empirical reference size  risk {len(refs[m][1]):,}  protective {len(refs[m][-1]):,}  "
                f"-> p floor {1 / (len(refs[m][1]) + 1):.1e}")
        else:
            say(f"{m}: WARNING no binary null phenotypes in the reference pool; binary attribution uses the raw "
                "directional p (risk tail inflated, see README)")
    pd.DataFrame(rows).to_csv(os.path.join(out, "b_calibration_null.tsv"), sep="\t", index=False)

    say("\n## C. Discovery hits (combined CCT < alpha, real phenotypes) by evidence pattern")
    ev = {m: evidence(cand[m], alpha) for m in methods}
    t = pd.concat([h.assign(method=m) for m, h in ev.items()], ignore_index=True)
    if len(t):
        say(pd.crosstab([t.method, t.kind], t.evidence, margins=True).to_string())
    t.groupby(["method", "kind", "evidence"]).size().rename("n").reset_index() \
     .to_csv(os.path.join(out, "c_hits_by_evidence.tsv"), sep="\t", index=False)
    H = ev["weighted"].copy()
    H["novelty"] = novelty(H, alpha, has_prod)
    if has_prod:
        say("\nweighted hits: novelty vs production")
        say(pd.crosstab(H.novelty, H.kind, margins=True).to_string())
        hp = ev["production"].set_index(["pheno", "gene_id"]).index
        hw = H.set_index(["pheno", "gene_id"]).index
        say(f"overlap with production combined hits: weighted {len(hw)}, production {len(hp)}, "
            f"both {len(hw.intersection(hp))}, production-only {len(hp.difference(hw))}")
        if "production_001" in ev:
            h1 = ev["production_001"].set_index(["pheno", "gene_id"]).index
            say(f"overlap with production combined hits at the {PROD_TIER:g} tier alone: weighted {len(hw)}, "
                f"production_001 {len(h1)}, both {len(hw.intersection(h1))}, production_001-only "
                f"{len(h1.difference(hw))}")
            say(f"production-only hits (all tiers) that are still hits at the {PROD_TIER:g} tier alone: "
                f"{len(hp.difference(hw).intersection(h1))} of {len(hp.difference(hw))} "
                "(NOTE: the production-only hits are not followed up in this report)")
        po = ev["production"][~hp.isin(hw)]
        say("production-only hits: " + ", ".join(
            f"{r.symbol}/{r.pheno} (w={r.other_p_comb_cct:.1e})" for r in po.sort_values("p_comb_cct").itertuples()))

    say("\nmatched-FPR sensitivity: threshold = FPR quantile of the null combined CCTs, per trait type")
    F = pd.DataFrame(col.fpr, columns=["trait_type", "fpr", "method", "pheno", "real_hits"])
    rows = []
    for (m, tt, f), (th, n_null) in thr.items():
        k = int(F[(F.method == m) & (F.trait_type == tt) & (F.fpr == f)].real_hits.sum())
        rows.append(dict(trait_type=tt, fpr=f, method=m, n_null=n_null, threshold=th, real_hits=k))
    R = pd.DataFrame(rows, columns=["trait_type", "fpr", "method", "n_null", "threshold", "real_hits"])
    say(R.to_string(index=False))
    R.to_csv(os.path.join(out, "c_matched_fpr.tsv"), sep="\t", index=False)

    say(f"\n## D. Attribution set (missense CCT < {entry:g}, real phenotypes)")
    for m in methods:
        n = nulls[m]
        if n is None or entry == alpha:
            continue
        e = n[(n.p_mis_cct < entry) & (n.s_mis != 0) & n.p_plof_dir.notna()]
        q = e[e.kind == "null_continuous"].p_plof_dir.values
        b = e[(e.kind == "null_binary") & e.pheno.isin(test)]
        bp = emp_p(b.p_plof_dir.values, b.s_mis.values, null_ref(n, fit)) if fit and len(b) else np.array([])
        for lab, x in (("quantitative", q), ("binary held-out", bp)):
            say(f"{m}: null entry check ({lab}, missense < {entry:g}): n={len(x)}  pLoF dir p<0.05 "
                f"{np.mean(x < 0.05) if len(x) else np.nan:.3f}  p<0.01 {np.mean(x < 0.01) if len(x) else np.nan:.3f}"
                "  (expected 0.05 / 0.01)")
    att = {}
    for m in methods:
        A, n_test = attribution(cand[m], refs[m], alpha, has_prod, entry)
        att[m] = A
        say(f"\n### {m}: {len(A)} gene x pheno; {n_test} tested; strict = 0.05/{n_test} = {0.05 / max(n_test, 1):.2e}")
        if not len(A):
            continue
        say(f"in combined hits: {(A.p_comb_cct < alpha).sum()} / {len(A)}")
        say(pd.crosstab(A.kind, A.attr, margins=True).to_string())
        if has_prod:
            say("\nnovelty x attr:")
            say(pd.crosstab(A.novelty, A.attr, margins=True).to_string())
        for cls in ["direction_ambiguous", "pLoF_MAC_lt5", "no_pLoF_test"]:
            z = A[A.attr == cls]
            if len(z):
                say(f"{cls}: {', '.join(z.symbol.fillna('nan').astype(str) + '/' + z.pheno)}")
        cols = ["pheno", "kind", "gene", "gene_id", "symbol", "attr", "novelty", "p_mis_cct", "p_comb_cct",
                "p_plof_cct", "PROD_plof", "PROD_SKATO_plof", "s_mis", "n_sign_tests", "p_plof_dir", "p_attr",
                "p_attr_source", "n_plof_tests", "MAC_plof", "E_plof"]
        A[cols].sort_values(["attr", "p_attr"]).to_csv(os.path.join(out, f"d_attribution_{m}.tsv"), sep="\t",
                                                       index=False)
    Aw = att["weighted"]
    if has_prod and len(Aw):
        for cls in ["LoF_like_strict", "LoF_like_suggestive"]:
            z = Aw[(Aw.attr == cls) & (Aw.novelty == "new")].sort_values("p_attr")
            say(f"\nweighted, new (no production burden or SKAT-O test < alpha) {cls}: "
                + ", ".join(f"{r.symbol}/{r.pheno} (p={r.p_attr:.1e})" for r in z.itertuples()))
        z = Aw[Aw.attr.str.startswith("LoF_like") & (Aw.novelty != "prod_pLoF")].sort_values("p_attr")
        say(f"\nweighted LoF-like that production pLoF burden misses ({len(z)}): "
            + ", ".join(f"{r.symbol}/{r.pheno}[{r.attr.replace('LoF_like_', '')}]" for r in z.itertuples()))
    if len(Aw):
        pb = Aw[Aw.binary & (Aw.s_mis == -1) & Aw.attr.str.startswith("LoF_like")]
        say("binary protective LoF-like calls (unconfirmed, O2): "
            + (", ".join(pb.symbol.fillna("nan").astype(str) + "/" + pb.pheno) if len(pb) else "none"))
    if has_prod:
        say("\n## D2. Weighted vs production attribution (gene x pheno)")
        kw = Aw.set_index(["pheno", "gene_id"]).attr
        kp = att["production"].set_index(["pheno", "gene_id"]).attr
        both = pd.concat([kw.rename("weighted"), kp.rename("production")], axis=1).fillna("not_in_set")
        if len(both):
            say(pd.crosstab(both.weighted, both.production, margins=True).to_string())

    say("\n## E. Concordance by missense bin: share of genes with p_plof_dir < 0.5 (pLoF leans the missense way)")
    C = pd.concat([c for m in methods for c in col.conc[m]], ignore_index=True)
    E = C.groupby(["method", "tt", "real", "mbin"], observed=True)[["size", "sum"]].sum().reset_index()
    E["mean"] = E["sum"] / E["size"]
    E = E[["tt", "real", "mbin", "size", "mean", "method"]]
    say(E.pivot_table(index=["method", "tt", "mbin"], columns="real", values=["size", "mean"], observed=True)
        .round(3).to_string())
    E.to_csv(os.path.join(out, "f_concordance_by_missense_bin.tsv"), sep="\t", index=False)

    say("\n## G. Joint-only weighted hits (descriptive, NOT selection-adjusted)")
    J = H[H.evidence == "joint_only"].copy()
    J["weighting_needed"] = ~(J.PROD_plof_mis < alpha) if has_prod else np.nan
    J["parts_concordant_nominal"] = (J.s_mis != 0) & (J.p_plof_dir < 0.05) & (J.p_mis_cct < 0.05)
    say(f"n={len(J)}  parts concordant (nominal): {J.parts_concordant_nominal.sum()}"
        + (f"  weighting needed: {J.weighting_needed.sum()}" if has_prod else ""))
    cols = ["pheno", "kind", "gene", "gene_id", "symbol", "p_comb_cct", "p_plof_cct", "p_mis_cct", "s_mis",
            "p_plof_dir", "parts_concordant_nominal", "PROD_plof_mis", "weighting_needed", "novelty"]
    J = J[cols].sort_values("p_comb_cct")
    if len(J):
        say(J.to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    J.to_csv(os.path.join(out, "g_joint_only_weighted.tsv"), sep="\t", index=False)

    Hx = H.merge(Aw[["pheno", "gene_id", "attr", "p_attr"]], on=["pheno", "gene_id"], how="left") if len(Aw) \
        else H.assign(attr=np.nan, p_attr=np.nan)
    Hx["attr"] = Hx.attr.fillna("not_in_attribution_set")
    raw_cols = [f"{c}_raw" for c in CALIBRATED_COLS if f"{c}_raw" in Hx.columns]
    Hx[["pheno", "kind", "gene", "gene_id", "symbol", "evidence", "novelty", "attr", "p_attr", "p_comb_cct",
        "p_plof_cct", "p_mis_cct", *raw_cols, "s_mis", "p_plof_dir", "BETA_top_comb", "SE_top_comb", "Z_top_comb",
        "max_MAF_top_comb",
        "MAC_plof", "PROD_plof", "PROD_mis", "PROD_plof_mis", "PROD_SKATO_plof", "PROD_SKATO_mis",
        "PROD_SKATO_plof_mis", "PROD_cauchy", "PROD_SKATO_cauchy"]].sort_values("p_comb_cct") \
        .to_csv(os.path.join(out, "h_hits_weighted.tsv"), sep="\t", index=False)
    report_v2(cand, nulls, refs, att, H, meta, out, alpha, say, joint_entry, pool, fit, test)


NOVELTY001_TESTS = [("PROD001_plof", "prod001_pLoF"), ("PROD001_plof_mis", "prod001_pLoF;missenseLC"),
                    ("PROD001_mis", "prod001_missenseLC"), ("PROD001_SKATO_plof", "prod001_SKATO_pLoF"),
                    ("PROD001_SKATO_plof_mis", "prod001_SKATO_pLoF;missenseLC"),
                    ("PROD001_SKATO_mis", "prod001_SKATO_missenseLC")]
GROUPS_V2 = {"G1": "missense-driven, LoF-like strict", "G2": "missense-driven, LoF-like suggestive",
             "G3": "missense-driven, not LoF-like", "G4": "missense-driven, pLoF not testable",
             "G5": "joint-only, missense in the entry tier", "G6": "joint-only, pLoF-led",
             "G7": "pLoF-only"}


def _bh(p) -> np.ndarray:
    """Benjamini-Hochberg q over the non-missing p."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    n = int(ok.sum())
    if n == 0:
        return out
    o = np.argsort(p[ok])
    r = np.minimum.accumulate((p[ok][o] * n / np.arange(1, n + 1))[::-1])[::-1]
    q = np.empty(n)
    q[o] = np.minimum(r, 1)
    out[ok] = q
    return out


def report_v2(cand, nulls, refs, att, H, meta, out, alpha, say, joint_entry, pool, fit, test):
    """Second part of the report: reporting groups, nominations, one-tier production, missense-pLoF agreement."""
    methods = list(cand)
    has_prod, has_p1 = "production" in methods, "production_001" in methods
    key = ["pheno", "gene_id"]
    W = cand["weighted"]
    fl = lambda v: f"{v:.2e}"
    say("\n\n# ======================= v2: reporting groups, nominations, matched-tier comparison =======================")

    say(f"\n## V1. Null tail of the combined p per method (observed / expected null genes; production_001 = "
        f"production at the {PROD_TIER:g} tier alone)")
    rows = []
    fpr_pool = meta.index[meta.null_fpr_pool]
    for m in methods:
        n = nulls[m]
        if n is None:
            continue
        n = n[n.pheno.isin(fpr_pool)]
        for colname, lab in (("p_comb_cct", "burden"), ("p_comb_skato", "SKAT-O")):
            x = n[colname].dropna() if colname in n.columns else pd.Series(dtype=float)
            if not len(x):
                continue
            r = dict(method=m, test=lab, n_null=len(x), null_hits=int((x < alpha).sum()))
            for t in (1e-2, 1e-3, 1e-4):
                r[f"oe_{t:g}"] = float((x < t).mean() / t)
            rows.append(r)
    V1 = pd.DataFrame(rows)
    if len(V1):
        say(V1.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    V1.to_csv(os.path.join(out, "v_null_tail_by_method.tsv"), sep="\t", index=False)

    H = H.copy()
    if has_p1:
        t = [(c, lab) for c, lab in NOVELTY001_TESTS if c in H.columns]
        H["novelty_001"] = np.select([H[c] < alpha for c, _ in t], [lab for _, lab in t], "new")
    else:
        H["novelty_001"] = "NA"
    if has_prod:
        H["new_scope"] = np.where(H.novelty == "new", "new_all_tiers",
                                  np.where(H.novelty_001 == "new", "new_at_tier_only", "known"))
    else:
        H["new_scope"] = "NA"
    H["known_via_cauchy_only"] = H.novelty.isin(["prod_Cauchy", "prod_SKATO_Cauchy"])
    say(f"\n## V2. Weighted hits: new in every production tier / new only at the {PROD_TIER:g} tier / known")
    say("new_all_tiers = no production test < alpha in any tier, mask or method (the report's 'new'); "
        "new_at_tier_only = production has it, but not at the tier FlexRV tests")
    say(pd.crosstab(H.new_scope, H.evidence, margins=True).to_string())
    say(f"known only through production's gene-level Cauchy row (all masks incl. synonymous, all tiers): "
        f"{int(H.known_via_cauchy_only.sum())}: "
        + ", ".join(f"{r.symbol}/{r.pheno}" for r in H[H.known_via_cauchy_only].itertuples()))

    nw = nulls["weighted"]
    ref_opp = null_ref(nw, pool, "p_plof_opp") if (pool and nw is not None and "p_plof_opp" in nw.columns) else None
    A1, n1 = attribution(W, refs["weighted"], alpha, has_prod, alpha, 0.0, ref_opp)
    A2, n2 = attribution(W, refs["weighted"], alpha, has_prod, joint_entry, alpha, ref_opp)
    for A, tier in ((A1, 1), (A2, 2)):
        A["tier"] = tier
        A["q_attr"] = _bh(np.where(A.tested, A.p_attr, np.nan))
        A["hit"] = A.p_comb_cct < alpha
    say(f"\n## V3. Two-tier attribution (weighted). Tier 1: missense < {alpha:g}. Tier 2: {alpha:g} <= missense < "
        f"{joint_entry:g}, entered on the missense test alone")
    say(f"tier 1: {len(A1)} gene x pheno, {n1} tested, strict = 0.05/{n1} = {0.05 / max(n1, 1):.2e}")
    say(pd.crosstab(A1.attr, A1.hit.map({True: "combined_hit", False: "not_hit"}), margins=True).to_string())
    opp = A1[A1.opposite_direction]
    say(f"tier 1 not_LoF_like with pLoF significant AGAINST the missense direction: {len(opp)}"
        + (": " + ", ".join(f"{r.symbol}/{r.pheno} (p={r.p_attr_opp:.1e})" for r in opp.itertuples()) if len(opp) else ""))
    say(f"tier 2: {len(A2)} gene x pheno, {n2} tested, strict = 0.05/{n2} = {0.05 / max(n2, 1):.2e}")
    if len(A2):
        say(pd.crosstab(A2.attr, A2.hit.map({True: "combined_hit", False: "not_hit"}), margins=True).to_string())
        opp = A2[A2.opposite_direction]
        say(f"tier 2 opposite direction: {len(opp)}"
            + (": " + ", ".join(f"{r.symbol}/{r.pheno} (p={r.p_attr_opp:.1e})" for r in opp.itertuples()) if len(opp) else ""))
    if nw is not None:
        e = nw[(nw.p_mis_cct >= alpha) & (nw.p_mis_cct < joint_entry) & (nw.s_mis != 0) & nw.p_plof_dir.notna()]
        q = e[e.kind == "null_continuous"].p_plof_dir.values
        b = e[(e.kind == "null_binary") & e.pheno.isin(test)]
        bp = emp_p(b.p_plof_dir.values, b.s_mis.values, null_ref(nw, fit)) if fit and len(b) else np.array([])
        for lab, x in (("quantitative", q), ("binary held-out", bp)):
            say(f"tier 2 null entry check ({lab}): n={len(x)}  pLoF dir p<0.05 "
                f"{np.mean(x < 0.05) if len(x) else np.nan:.3f}  p<0.01 {np.mean(x < 0.01) if len(x) else np.nan:.3f}"
                "  (expected 0.05 / 0.01)")
    acols = ["tier", "pheno", "kind", "gene", "gene_id", "symbol", "attr", "opposite_direction", "hit", "novelty",
             "p_mis_cct", "p_comb_cct", "p_plof_cct", "s_mis", "p_plof_dir", "p_attr", "q_attr", "p_attr_source",
             "p_plof_opp", "p_attr_opp", "MAC_plof", "PROD_plof", "PROD_plof_mis"]
    pd.concat([A1, A2], ignore_index=True)[acols].sort_values(["tier", "attr", "p_attr"]) \
        .to_csv(os.path.join(out, "d2_attribution_tiers_weighted.tsv"), sep="\t", index=False)

    def side(A, sfx):
        c = ["attr", "p_attr", "q_attr", "opposite_direction", "p_attr_opp"]
        return A[key + c].drop_duplicates(key).rename(columns={k: f"{k}_{sfx}" for k in c})
    R = H.merge(side(A1, "t1"), on=key, how="left").merge(side(A2, "t2"), on=key, how="left")
    assert len(R) == len(H)
    md = R.evidence.isin(["both", "missense_only"])
    jo = R.evidence == "joint_only"
    R["report_group"] = np.select(
        [md & (R.attr_t1 == "LoF_like_strict"), md & (R.attr_t1 == "LoF_like_suggestive"),
         md & (R.attr_t1 == "not_LoF_like"), md, jo & (R.p_mis_cct < joint_entry), jo],
        ["G1", "G2", "G3", "G4", "G5", "G6"], "G7")
    R["report_group_label"] = R.report_group.map(GROUPS_V2)
    R["call"] = np.where(md, R.attr_t1, np.where(R.report_group == "G5", R.attr_t2, None))
    R["p_attr"] = np.where(md, R.p_attr_t1, R.p_attr_t2)
    R["q_attr"] = np.where(md, R.q_attr_t1, R.q_attr_t2)
    R["opposite_direction"] = np.where(md, R.opposite_direction_t1 == True, R.opposite_direction_t2 == True)
    R["weighting_needed"] = ~(R.PROD_plof_mis < alpha) if has_prod else np.nan
    say("\n## V4. Reporting groups: every weighted hit in exactly one group")
    for g, lab in GROUPS_V2.items():
        say(f"  {g}  {lab}")
    say(pd.crosstab(R.report_group, R.new_scope, margins=True).to_string())
    g5 = R[R.report_group == "G5"]
    if len(g5):
        say(f"\nG5 by tier-2 call (strict = 0.05/{n2}):")
        say(pd.crosstab(g5.call.fillna("none"), g5.new_scope, margins=True).to_string())
    say(f"group accounting: {len(R)} hits, {int((R.new_scope == 'new_all_tiers').sum())} new in all tiers")
    raw_cols = [c for c in ("p_comb_cct_raw", "p_mis_cct_raw") if c in R.columns]
    rcols = ["report_group", "report_group_label", "call", "opposite_direction", "new_scope", "novelty", "novelty_001",
             "known_via_cauchy_only", "pheno", "kind", "gene", "gene_id", "symbol", "evidence", "p_comb_cct",
             "p_plof_cct", "p_mis_cct", *raw_cols, "s_mis", "p_plof_dir", "p_attr", "q_attr", "MAC_plof",
             "weighting_needed", "PROD_plof", "PROD_mis", "PROD_plof_mis", "PROD_SKATO_plof", "PROD_SKATO_mis",
             "PROD_SKATO_plof_mis", "PROD_cauchy", "PROD_SKATO_cauchy", *PROD001_COLS]
    R[rcols].sort_values(["report_group", "p_comb_cct"]).to_csv(os.path.join(out, "n_reporting_groups.tsv"),
                                                                sep="\t", index=False)

    lof = R.call.fillna("").astype(str).str.startswith("LoF_like")
    Ncand = R[lof & R.report_group.isin(["G1", "G2", "G5"])].copy()
    Ncand["route"] = np.where(Ncand.report_group == "G5", "B_joint", "A_missense_driven")
    Ncand["call_tier"] = Ncand.call.str.replace("LoF_like_", "")
    N = Ncand[Ncand.new_scope == "new_all_tiers"].sort_values(["route", "call_tier", "p_attr"], ascending=[True, False, True])
    say("\n## V5. Nominations: combined hit, missense < "
        f"{joint_entry:g} on its own test, LoF-like call, new in every production tier")
    say("route A = missense test itself < alpha; route B = joint hit, missense in the entry tier. In a route B hit "
        "the pLoF variants are part of the combined test, so a high LoF-like share among route B hits is expected "
        "by construction; the call per pair is valid (pLoF tested on every tier-2 entrant, hit or not).")
    if len(N):
        say(pd.crosstab(N.route, N.call_tier, margins=True).to_string())
        for (route, tier), z in N.groupby(["route", "call_tier"], sort=False):
            say(f"{route} / {tier} ({len(z)}): "
                + ", ".join(f"{r.symbol}/{r.pheno} (comb {r.p_comb_cct:.1e}, mis {r.p_mis_cct:.1e}, pLoF dir {r.p_attr:.1e})"
                            for r in z.itertuples()))
    else:
        say("none")
    z = Ncand[Ncand.new_scope == "new_at_tier_only"]
    say(f"LoF-like and new only at the {PROD_TIER:g} tier (production has the gene through another tier; not nominated): "
        f"{len(z)}" + (": " + ", ".join(f"{r.symbol}/{r.pheno}[{r.route[0]},{r.call_tier}]" for r in z.itertuples()) if len(z) else ""))
    N[["route", "call_tier", *rcols]].to_csv(os.path.join(out, "m_nominations.tsv"), sep="\t", index=False)
    if nw is not None:
        nh = nw[nw.p_comb_cct < alpha]
        ok = nh[(nh.p_mis_cct < joint_entry) & (nh.s_mis != 0) & (nh.p_plof_dir < 0.05)]
        say(f"null phenotypes: {len(nh)} combined hits; {int((nh.p_mis_cct < joint_entry).sum())} with missense < "
            f"{joint_entry:g}; {len(ok)} would also pass a LoF-like call at raw directional p < 0.05 (upper bound "
            "for binary nulls, whose raw risk tail is inflated)")
        if len(nh):
            say(nh[["pheno", "kind", "symbol", "p_comb_cct", "p_mis_cct", "p_plof_cct", "s_mis", "p_plof_dir"]]
                .to_string(index=False, float_format=fl))

    if "p_comb_cct_raw" in W.columns:
        B = W[(W.p_comb_cct_raw < alpha) & ~(W.p_comb_cct < alpha)]
        say(f"\n## V6. Borderline: {len(B)} gene x pheno pass on the p as read and not after the null calibration")
        say(", ".join(f"{r.symbol}/{r.pheno} ({r.p_comb_cct:.1e})" for r in B.sort_values("p_comb_cct").itertuples()))
        B[["pheno", "kind", "gene", "gene_id", "symbol", "p_comb_cct", "p_comb_cct_raw", "p_plof_cct", "p_mis_cct",
           "PROD_plof_mis"]].sort_values("p_comb_cct").to_csv(os.path.join(out, "borderline_calibration.tsv"),
                                                              sep="\t", index=False)

    if has_prod:
        P = cand["production"]
        ref = P[(P.PROD_plof < alpha) & P.s_plof.isin([1, -1])][key + ["kind", "symbol", "s_plof", "PROD_plof"]] \
            .drop_duplicates(key).rename(columns={"s_plof": "s_ref"})
        wide = ref.copy()
        for m in methods:
            x = cand[m][key + ["p_mis_cct", "s_mis"]].drop_duplicates(key)
            wide = wide.merge(x.rename(columns={"p_mis_cct": f"p_mis_{m}", "s_mis": f"s_mis_{m}"}), on=key, how="left")
        common = np.logical_and.reduce([wide[f"p_mis_{m}"].notna().to_numpy() for m in methods])
        rows = []
        for m in methods:
            p, s = wide[f"p_mis_{m}"], wide[f"s_mis_{m}"]
            for scope, msk in (("all_reference", np.ones(len(wide), bool)), ("tested_in_all_methods", common)):
                for t in AGREE_T:
                    sig = ((p < t) & msk).to_numpy()
                    rows.append(dict(method=m, scope=scope, threshold=t, n_ref=int(msk.sum()),
                                     n_tested=int((p.notna() & msk).sum()),
                                     same=int((sig & (s == wide.s_ref)).sum()),
                                     opposite=int((sig & (s == -wide.s_ref)).sum()),
                                     ambiguous=int((sig & (s == 0)).sum())))
        K = pd.DataFrame(rows)
        K["share_same"] = K.same / K.n_ref.clip(lower=1)
        K["share_opposite"] = K.opposite / K.n_ref.clip(lower=1)
        say("\n## V7. Recovery of established pLoF signal by the missense test")
        say(f"reference = real gene x pheno with production pLoF burden < alpha (all tiers): {len(wide)}; "
            f"missense tested in every method: {int(common.sum())}. share_same = missense < threshold AND in the "
            "pLoF direction; share_opposite is the control")
        say(K[K.scope == "tested_in_all_methods"].pivot(index="threshold", columns="method",
                                                        values=["share_same", "share_opposite"])
            .round(3).to_string())
        K.to_csv(os.path.join(out, "k_lof_agreement.tsv"), sep="\t", index=False)
        wide.to_csv(os.path.join(out, "k_lof_agreement_pairs.tsv"), sep="\t", index=False)
        say("\nprecision side (tier 1 attribution per method, from section D):")
        for m in methods:
            A = att[m]
            tested = A.attr.isin(ATTR_SET_CALLS)
            lofl = A.attr.str.startswith("LoF_like")
            say(f"  {m}: {len(A)} missense-driven; {int(tested.sum())} tested; LoF-like {int(lofl.sum())} "
                f"({lofl.sum() / max(tested.sum(), 1):.1%} of tested); strict {int((A.attr == 'LoF_like_strict').sum())} "
                f"({(A.attr == 'LoF_like_strict').sum() / max(tested.sum(), 1):.1%})")
    say("\n## V8. Deferred (noted, not analysed here): the production-only hits, and production SKAT-O-only "
        "hits that a burden-type test is expected to miss")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weighted-root",
                    help="ht_results ancestry root of the weighted run (phenotype_<X>/ subdirectories), "
                         "or a local directory of <X>.tsv.gz copies")
    ap.add_argument("--plof-root", help="take the weighted run's pLoF rows from this root's per-group tables "
                                        "(same layout as --weighted-root): for a run without a pLoF-only group "
                                        "(weighted_slim), from the flexRV_native run of the same variant set, "
                                        "whose pLoF group is one Beta(1,25) burden test")
    ap.add_argument("--cct-sets", help="comma-separated weight sets the weighted per-group CCT is recomputed over "
                                       "under the nEff floor (weighted_slim: WEIGHT,Beta_1_25); default all")
    ap.add_argument("--production-root", help="same, for the unweighted production run (novelty labels and "
                                              "side-by-side comparison); omitted = weighted-only report")
    ap.add_argument("--manifest", help="phenotype CSV: phenoname, trait_type, n_cases, n_controls "
                                       "[, ancestry, category, is_null]. Default: metadata columns of the tables")
    ap.add_argument("--ancestry", help="filter the manifest's ancestry column")
    ap.add_argument("--phenotypes", help="comma-separated subset of phenotypes")
    ap.add_argument("--out", required=True, help="local output directory")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--keep-p", type=float, default=None,
                    help="also keep real-phenotype genes with combined or missense CCT below this in "
                         "candidates_*.parquet (default: alpha)")
    ap.add_argument("--attr-entry-p", type=float, default=None,
                    help="missense CCT threshold for entering attribution (default: alpha); entry is on "
                         "missense alone. Also raises --keep-p to at least this")
    ap.add_argument("--joint-entry-p", type=float, default=JOINT_ENTRY,
                    help="second attribution tier: alpha <= missense CCT < this, entered on the missense test "
                         "alone; its LoF-like calls on new combined hits are the route B nominations")
    ap.add_argument("--production-tier", type=float, default=PROD_TIER,
                    help="also compare against the production run at this max MAF tier alone (method "
                         "production_001; the variant set of a FlexRV run). 0 = off")
    ap.add_argument("--check-n", type=int, default=5000,
                    help="gene x pheno pairs sampled per real phenotype for the pLoF-vs-production check")
    ap.add_argument("--plof-min-mac", type=float, default=PLOF_MIN_MAC,
                    help="pLoF tests with fewer minor alleles are treated as not run (class pLoF_MAC_lt5); "
                         "applied to both runs, real and null phenotypes. 0 keeps every test")
    ap.add_argument("--min-neff", type=float, default=MIN_NEFF,
                    help="FlexRV weight sets with nEff_Burden below this are dropped and the per-group CCTs "
                         "recomputed from the per-weight-set exports (gene_results_<max_MAF>.txt.bgz); applied "
                         "to both runs where those exports exist. 0 uses the per-group tables as written")
    ap.add_argument("--null-calibration", action="store_true",
                    help="calibrate the weighted missense and combined CCT p-values on the null phenotypes "
                         "of --weighted-root (see utils/null_calibration.py); raw values are kept in *_raw")
    ap.add_argument("--cache", help="local or gs:// directory for the per-phenotype gene tables of this run "
                                    "(one directory per results root, e.g. per ancestry). A phenotype is read "
                                    "from the large exports once and from the cache afterwards; a stopped run "
                                    "resumes. Delete the directory after a pipeline rerun of its phenotypes")
    ap.add_argument("--jobs", type=int, default=1,
                    help="with --cache: phenotypes read at the same time while the cache is built (one "
                         "process each; a per-ancestry FlexRV phenotype needs a few GB of memory)")
    ap.add_argument("--cache-only", action="store_true", help="with --cache: build the cache and stop")
    args = ap.parse_args(argv)

    if not args.weighted_root:
        ap.error("--weighted-root is required")
    if args.out.startswith("gs://"):
        ap.error("--out must be a local directory")
    os.makedirs(args.out, exist_ok=True)
    say = Log(os.path.join(args.out, "report_log.txt"))
    if (args.jobs > 1 or args.cache_only) and not args.cache:
        ap.error("--jobs and --cache-only need --cache")
    cct_sets = tuple(x for x in args.cct_sets.split(",") if x) if args.cct_sets else None
    specs = [("weighted", args.weighted_root, args.plof_min_mac, args.min_neff, None, args.cache,
              args.plof_root, cct_sets)]
    if args.production_root:
        specs.append(("production", args.production_root, args.plof_min_mac, args.min_neff, None, args.cache,
                      None, None))
        if args.production_tier > 0:
            specs.append(("production_001", args.production_root, args.plof_min_mac, args.min_neff,
                          args.production_tier, args.cache, None, None))
    specs = tuple(specs)
    loaders = {label: cct_loader(root, mac, floor, tier, cache, label, plof, sets)
               for label, root, mac, floor, tier, cache, plof, sets in specs}
    meta = build_meta(args, loaders)
    if args.cache:
        say(f"cache: {args.cache}")
        failed = fill_cache(specs, loaders, list(meta.index), args.jobs, log=say)
        if failed:
            raise SystemExit(f"{len(failed)} phenotypes could not be read (see above); rerun to retry them")
        if args.cache_only:
            return
    say(f"weighted: {args.weighted_root}\nproduction: {args.production_root or '-'}")
    if args.plof_root:
        say(f"weighted pLoF rows taken from --plof-root {args.plof_root}")
    if cct_sets:
        say(f"weighted per-group CCT recomputed over the weight sets {', '.join(cct_sets)} (--cct-sets)")
    say(f"pLoF tests with MAC < {args.plof_min_mac:g} are treated as not run (--plof-min-mac)")
    say(f"FlexRV weight sets with nEff_Burden < {args.min_neff:g} are dropped (--min-neff)" if args.min_neff > 0
        else "no nEff_Burden floor (--min-neff 0): per-group tables used as written")
    keep_p = max(v for v in (args.keep_p, args.attr_entry_p, args.joint_entry_p, args.alpha) if v is not None)
    col, thr = collect(loaders, meta, args.alpha, keep_p, args.check_n, log=say,
                       calibrate=args.null_calibration)
    for m, f in loaders.items():
        n = f.neff
        if n["phenotypes"]:
            say(f"{m}: nEff floor applied to {n['phenotypes']} phenotypes: {n['dropped']:,} of {n['tests']:,} "
                f"weight-set tests dropped ({n['dropped'] / max(n['tests'], 1):.1%}); {n['groups_lost']:,} of "
                f"{n['groups']:,} gene x group left with no test")
        if n["meta"]:
            say(f"{m}: {n['meta']} meta-analysis tables used as written (any nEff floor was applied per "
                f"ancestry by --create-flexrv-meta; see their min_nEff column, absent when the run has no "
                f"nEff_Burden, e.g. weighted_slim)")
        if n["production_meta"]:
            say(f"{m}: {n['production_meta']} production meta-analysis tables (Beta(1,25) burden per mask and "
                f"max MAF tier, no weight sets: the nEff floor does not apply)")
        if n["production_ancestry"]:
            say(f"{m}: {n['production_ancestry']} production per-ancestry tables read from the per-tier exports "
                f"({PROD_TIERS}; Beta(1,25) burden + SKAT-O, no weight sets: the nEff floor does not apply)")
        if args.min_neff > 0 and n["unfiltered"]:
            u = sorted(set(n["unfiltered"]))
            say(f"{m}: NO nEff floor for {len(u)} phenotypes (no per-weight-set exports next to the "
                f"per-group table): {', '.join(u[:20])}" + (" ..." if len(u) > 20 else ""))
    report(col, thr, meta, args.out, args.alpha, say, args.attr_entry_p, args.joint_entry_p)


if __name__ == "__main__":
    main()
