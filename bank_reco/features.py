import numpy as np
import pandas as pd


PRODUCTS = (
    "ind_ahor_fin_ult1",
    "ind_aval_fin_ult1",
    "ind_cco_fin_ult1",
    "ind_cder_fin_ult1",
    "ind_cno_fin_ult1",
    "ind_ctju_fin_ult1",
    "ind_ctma_fin_ult1",
    "ind_ctop_fin_ult1",
    "ind_ctpp_fin_ult1",
    "ind_deco_fin_ult1",
    "ind_deme_fin_ult1",
    "ind_dela_fin_ult1",
    "ind_ecue_fin_ult1",
    "ind_fond_fin_ult1",
    "ind_hip_fin_ult1",
    "ind_plan_fin_ult1",
    "ind_pres_fin_ult1",
    "ind_reca_fin_ult1",
    "ind_tjcr_fin_ult1",
    "ind_valo_fin_ult1",
    "ind_viv_fin_ult1",
    "ind_nomina_ult1",
    "ind_nom_pens_ult1",
    "ind_recibo_ult1",
)

PROFILE_NUMERIC = ("antiguedad", "ind_actividad_cliente", "ind_nuevo")
PROFILE_CATEGORICAL = ("tiprel_1mes", "segmento", "canal_entrada")
PROFILE = PROFILE_NUMERIC + PROFILE_CATEGORICAL
MISSING_CATEGORY = "__missing__"


def clean_category(values):
    cleaned = values.astype("string").str.strip()
    return cleaned.mask(cleaned.eq("")).fillna(MISSING_CATEGORY)


def clean_numeric(values, name):
    result = pd.to_numeric(values, errors="coerce").astype("float32")
    if name == "antiguedad":
        return result.where(np.isfinite(result) & result.ge(0))
    return result.where(result.isin((0, 1)))


def prepare_features(frame):
    features = frame.reindex(columns=PROFILE)
    for column in PROFILE_NUMERIC:
        features[column] = clean_numeric(features[column], column)
    for column in PROFILE_CATEGORICAL:
        features[column] = clean_category(features[column]).astype(object)
    for column in PRODUCTS:
        features[column] = frame[column].astype("int8")

    features["owned_count"] = features[list(PRODUCTS)].sum(axis=1).astype("int8")
    return features
