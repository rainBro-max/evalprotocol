"""Curated corpus of published comparison tables on UJIIndoorLoc.

Every entry was transcribed from the open-access full text of the cited
article (MDPI HTML, retrieved 2026-12-31).  Each row records the method
label exactly as printed, a canonical name used to line methods up across
papers, the reported error in metres, and whether the row is the paper's own
method.

The ``metric`` and ``dimension`` fields are copied from the table caption.
Papers whose table reports a *subset* of the building (one floor) are marked
``subset: True`` and are excluded from the cross-paper dispersion statistics.

Reporting flags (``reports_test``, ``reports_dispersion``) were established
by searching the full text for test names (Wilcoxon, t-test, ANOVA, ...),
p-value patterns, "±", "standard deviation" and "confidence interval" and
then inspecting every hit.  In all nine papers the hits refer to something
other than a comparison between the reported methods (dropout rates, Gaussian
noise levels, RSSI field statistics), so both flags are False.
"""
from __future__ import annotations

from typing import Any, Dict, List

CORPUS_QUERY = ("OpenAlex works matching 'UJIIndoorLoc', open access, "
                "published 2021 or later, sorted by citations; landing pages "
                "on mdpi.com were screened for a numeric comparison table on "
                "the UJIIndoorLoc dataset.")

PAPERS: List[Dict[str, Any]] = [
    {
        "id": "ccpos2021",
        "doi": "10.3390/s21041114",
        "venue": "Sensors",
        "year": 2021,
        "title": "CCpos: WiFi Fingerprint Indoor Positioning System Based on CDAE-CNN",
        "dataset": "UJIIndoorLoc",
        "metric": "mean positioning error (m)",
        "dimension": "2D",
        "table": "Table 10",
        "own_method": "CCpos",
        "split": "k-means-derived validation set (K=110) drawn from the all-training data; the random split gives 13.1 m vs 12.4 m (their Table 9)",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "KNN", "method": "kNN", "value": 18.6, "own": False},
            {"label": "WKNN", "method": "WKNN", "value": 18.4, "own": False},
            {"label": "gradient", "method": "gradient boosting", "value": 18.5, "own": False},
            {"label": "random forests", "method": "RF", "value": 15.9, "own": False},
            {"label": "CNNloc", "method": "CNNLoc", "value": 16.9, "own": False},
            {"label": "CCpos", "method": "CCpos", "value": 12.4, "own": True},
        ],
    },
    {
        "id": "deeplocbox2021",
        "doi": "10.3390/s21062000",
        "venue": "Sensors",
        "year": 2021,
        "title": "DeepLocBox: Reliable Fingerprinting-Based Indoor Area Localization",
        "dataset": "UJIIndoorLoc",
        "metric": "3D mean error (m)",
        "dimension": "3D",
        "table": "Table 5",
        "own_method": "DeepLocBox",
        "split": "building 0 as validation subset; 5-fold CV on single-floor subsets",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "MOSAIC", "method": "MOSAIC", "value": 11.64, "own": False},
            {"label": "HFTS", "method": "HFTS", "value": 8.49, "own": False},
            {"label": "RTLS@UM", "method": "RTLS@UM", "value": 6.20, "own": False},
            {"label": "ICSL", "method": "ICSL", "value": 7.67, "own": False},
            {"label": "CNNLoc", "method": "CNNLoc", "value": 11.78, "own": False},
            {"label": "Scalable DNN", "method": "Scalable DNN", "value": 9.29, "own": False},
            {"label": "DeepLocBox", "method": "DeepLocBox", "value": 9.07, "own": True},
        ],
    },
    {
        "id": "onuse2024",
        "doi": "10.3390/s24123827",
        "venue": "Sensors",
        "year": 2024,
        "title": "On the Use and Construction of Wi-Fi Fingerprint Databases for Large-Scale Multi-Building and Multi-Floor Indoor Localization",
        "dataset": "UJIIndoorLoc",
        "metric": "3D error (m)",
        "dimension": "3D",
        "table": "Table 5 (WAP-absent records: without)",
        "own_method": None,
        "split": "official training/validation files (19,937 / 1,111)",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "RNN", "method": "RNN", "value": 8.54, "own": False},
            {"label": "SIMO DNN", "method": "SIMO DNN", "value": 9.37, "own": False},
            {"label": "Simple DNN", "method": "Simple DNN", "value": 10.43, "own": False},
            {"label": "Simple CNN", "method": "Simple CNN", "value": 10.78, "own": False},
        ],
    },
    {
        "id": "semtcaeloc2026",
        "doi": "10.3390/s26030945",
        "venue": "Sensors",
        "year": 2026,
        "title": "SE-MTCAELoc: SE-Aided Multi-Task Convolutional Autoencoder for Indoor Localization",
        "dataset": "UJIIndoorLoc",
        "metric": "MAE (m)",
        "dimension": "2D",
        "table": "Table 7",
        "own_method": "SE-MTCAELoc",
        "split": "official training/validation files (19,937 / 1,111)",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "HADNN (2022)", "method": "HADNN", "value": 14.93, "own": False},
            {"label": "CCpos (2021)", "method": "CCpos", "value": 12.4, "own": False},
            {"label": "CAE+CNN (2024)", "method": "CAE+CNN", "value": 9.50, "own": False},
            {"label": "LCVAE-CNN (2025)", "method": "LCVAE-CNN", "value": 6.79, "own": False},
            {"label": "Ours", "method": "SE-MTCAELoc", "value": 5.23, "own": True},
        ],
    },
    {
        "id": "xgbloc2022",
        "doi": "10.3390/s22176629",
        "venue": "Sensors",
        "year": 2022,
        "title": "XGBLoc: XGBoost-Based Indoor Localization in Multi-Building Multi-Floor Environments",
        "dataset": "UJIIndoorLoc",
        "metric": "2-D average positioning error (m)",
        "dimension": "2D",
        "table": "Table 8",
        "own_method": "XGBLoc",
        "split": "official training re-split 85/15 into train/validation (16,946 / 2,991); official validation (1,111) used as test",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "KNN", "method": "kNN", "value": 7.9, "own": False},
            {"label": "WKNN", "method": "WKNN", "value": 6.2, "own": False},
            {"label": "HybLoc", "method": "HybLoc", "value": 6.46, "own": False},
            {"label": "RF", "method": "RF", "value": 10.2, "own": False},
            {"label": "CNNLoc", "method": "CNNLoc", "value": 11.78, "own": False},
            {"label": "CCpos", "method": "CCpos", "value": 12.4, "own": False},
            {"label": "XGBLoc", "method": "XGBLoc", "value": 4.93, "own": True},
        ],
    },
    {
        "id": "feataug2025",
        "doi": "10.3390/electronics14142807",
        "venue": "Electronics",
        "year": 2025,
        "title": "A Wi-Fi Fingerprinting Indoor Localization Framework Using Feature-Level Augmentation via Variational Graph Autoencoders",
        "dataset": "UJIIndoorLoc",
        "metric": "mean error (m)",
        "dimension": "2D",
        "table": "Table 2",
        "own_method": "MLP with FALoc (VGAE)",
        "split": "80/20 training/validation split of the training data",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "MLP with FALoc (VGAE)", "method": "FALoc-MLP", "value": 7.135, "own": True},
            {"label": "MLP with FALoc (VAE)", "method": "FALoc-MLP (VAE)", "value": 7.808, "own": False},
            {"label": "MLP without FALoc (Baseline)", "method": "MLP", "value": 8.191, "own": False},
        ],
    },
    {
        "id": "wknnsa2024",
        "doi": "10.3390/electronics13224448",
        "venue": "Electronics",
        "year": 2024,
        "title": "WKNN-Based Wi-Fi Fingerprinting with Deep Distance Metric Learning via Siamese Network",
        "dataset": "UJIIndoorLoc",
        "metric": "mean error (m)",
        "dimension": "2D",
        "table": "Table 5 (UJI rows)",
        "own_method": "Our WKNN",
        "split": "official training/testing files (19,937 / 1,111)",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": False,
        "rows": [
            {"label": "Euc-WKNN", "method": "WKNN", "value": 8.68, "own": False},
            {"label": "Man-WKNN", "method": "WKNN (Manhattan)", "value": 10.02, "own": False},
            {"label": "SAWKNN", "method": "SAWKNN", "value": 9.98, "own": False},
            {"label": "APD-WKNN", "method": "APD-WKNN", "value": 6.77, "own": False},
            {"label": "Our WKNN", "method": "Siamese-WKNN", "value": 6.53, "own": True},
        ],
    },
    {
        "id": "gpaug2024",
        "doi": "10.3390/s24031026",
        "venue": "Sensors",
        "year": 2024,
        "title": "Multi-Dimensional Wi-Fi Received Signal Strength Indicator Data Augmentation Based on Multi-Output Gaussian Process for Large-Scale Indoor Localization",
        "dataset": "UJIIndoorLoc (building 1, floor 2)",
        "metric": "localization error (m)",
        "dimension": "2D",
        "table": "Table 12",
        "own_method": "MOGP augmentation",
        "split": "training split 70:30 into train/validation, validation used as test; single floor (building 1, floor 2)",
        "reports_test": False,
        "reports_dispersion": False,
        "subset": True,
        "rows": [
            {"label": "s-GAN", "method": "s-GAN", "value": 4.1, "own": False},
            {"label": "s-GAN with augmentation", "method": "s-GAN+aug", "value": 3.47, "own": False},
            {"label": "Hierarchical RNN", "method": "Hierarchical RNN", "value": 4.2, "own": False},
            {"label": "proposed", "method": "MOGP augmentation", "value": 3.40, "own": True},
        ],
    },
]


def rows(include_subsets: bool = False) -> List[Dict[str, Any]]:
    """Flatten the corpus into one record per reported value."""
    out = []
    for p in PAPERS:
        if p["subset"] and not include_subsets:
            continue
        for r in p["rows"]:
            out.append({"paper": p["id"], "doi": p["doi"], "year": p["year"],
                        "venue": p["venue"], "dataset": p["dataset"],
                        "dimension": p["dimension"], "metric": p["metric"],
                        "table": p["table"], **r})
    return out
