#!/usr/bin/env python
# -*- coding: utf-8 -*-


__doc__ = """
This module contains the systematics functions for the FAIR Challenge.
Originally written by David Rousseau, and Victor Estrade.
"""
__version__ = "4.0"
__author__ = "David Rousseau, and Victor Estrade "

import pandas as pd
import numpy as np

from .utils import V4


def ttbar_bkg_weight_norm(weights, detailed_labels, bkg_norm_syst):
    """
    Apply a scaling to the weight. For ttbar background

    Args:
        * weights (array-like): The weights to be scaled
        * detailed_labels (array-like): The detailed labels
        * bkg_norm_syst (float): The scaling factor

    Returns:
        array-like: The scaled weights
    """
    weights[detailed_labels == "ttbar"] = (
        weights[detailed_labels == "ttbar"] * bkg_norm_syst
    )
    return weights


def diboson_bkg_weight_norm(weights, detailed_labels, bkg_norm_syst):
    """
    Apply a scaling to the weight. For Diboson background

    Args:
        * weights (array-like): The weights to be scaled
        * detailed_labels (array-like): The detailed labels
        * bkg_norm_syst (float): The scaling factor


    Returns:
        array-like: The scaled weights

    """
    weights[detailed_labels == "diboson"] = (
        weights[detailed_labels == "diboson"] * bkg_norm_syst
    )
    return weights


def all_bkg_weight_norm(weights, label, bkg_norm_syst):
    """
    Apply a scaling to the weight.

    Args:
        weights (array-like): The weights to be scaled
        label (array-like): The labels
        bkg_norm_syst (float): The scaling factor

    Returns:
        array-like: The scaled weights

    """
    weights[label == 0] = weights[label == 0] * bkg_norm_syst
    return weights


# ==================================================================================
# Manipulate the 4-momenta
# ==================================================================================
def apply_feature_distortion(
    data, tau_energy_scale_syst, jet_energy_scale_syst, soft_met, seed=31415
):
    """
    Manipulate primary inputs : the PRI_had_pt PRI_jet_leading_pt
    PRI_jet_subleading_pt and recompute the others values accordingly.

    Args:
        * data (pandas.DataFrame): The dataset to be manipulated
        * tau_energy_scale_syst (float): The factor applied to PRI_had_pt
        * jet_energy_scale_syst (float): The factor applied to all jet pt
        * soft_met (float): The additional soft MET energy
        * seed (int): The random seed

    Returns:
        pandas.DataFrame: The manipulated dataset

    """

    vmet = V4()
    vmet.setPtEtaPhiM(data["PRI_met"], 0.0, data["PRI_met_phi"], 0.0)
    # met_sumet=data["PRI_met_sumet"]

    if tau_energy_scale_syst != 1.0:
        data["PRI_had_pt"] *= tau_energy_scale_syst

        vtau = V4()
        vtau.setPtEtaPhiM(
            data["PRI_had_pt"], data["PRI_had_eta"], data["PRI_had_phi"], 0.8
        )

        vtauDeltaMinus = vtau.copy()
        vtauDeltaMinus.scaleFixedM(
            (1.0 - tau_energy_scale_syst) / tau_energy_scale_syst
        )
        vmet += vtauDeltaMinus
        vmet.pz = 0.0
        vmet.e = vmet.eWithM(0.0)

    if jet_energy_scale_syst != 1.0:
        data["PRI_jet_leading_pt"] = np.where(
            data["PRI_n_jets"] > 0,
            data["PRI_jet_leading_pt"] * jet_energy_scale_syst,
            data["PRI_jet_leading_pt"],
        )

        data["PRI_jet_subleading_pt"] = np.where(
            data["PRI_n_jets"] > 1,
            data["PRI_jet_subleading_pt"] * jet_energy_scale_syst,
            data["PRI_jet_subleading_pt"],
        )

        data["PRI_jet_all_pt"] *= jet_energy_scale_syst

        vj1 = V4()
        vj1.setPtEtaPhiM(
            data["PRI_jet_leading_pt"].where(data["PRI_n_jets"] > 0, other=0),
            data["PRI_jet_leading_eta"].where(data["PRI_n_jets"] > 0, other=0),
            data["PRI_jet_leading_phi"].where(data["PRI_n_jets"] > 0, other=0),
            0.0,
        )

        vj1DeltaMinus = vj1.copy()
        vj1DeltaMinus.scaleFixedM((1.0 - jet_energy_scale_syst) / jet_energy_scale_syst)
        vmet += vj1DeltaMinus
        vmet.pz = 0.0
        vmet.e = vmet.eWithM(0.0)

        vj2 = V4()
        vj2.setPtEtaPhiM(
            data["PRI_jet_subleading_pt"].where(data["PRI_n_jets"] > 1, other=0),
            data["PRI_jet_subleading_eta"].where(data["PRI_n_jets"] > 1, other=0),
            data["PRI_jet_subleading_phi"].where(data["PRI_n_jets"] > 1, other=0),
            0.0,
        )

        vj2DeltaMinus = vj2.copy()
        vj2DeltaMinus.scaleFixedM((1.0 - jet_energy_scale_syst) / jet_energy_scale_syst)
        vmet += vj2DeltaMinus
        vmet.pz = 0.0
        vmet.e = vmet.eWithM(0.0)

    if soft_met > 0:
        random_state = np.random.RandomState(seed=seed)
        SIZE = data.shape[0]
        v4_soft_term = V4()
        v4_soft_term.px = random_state.normal(0, soft_met, size=SIZE)
        v4_soft_term.py = random_state.normal(0, soft_met, size=SIZE)
        v4_soft_term.pz = np.zeros(SIZE)
        v4_soft_term.e = v4_soft_term.eWithM(0.0)
        vmet = vmet + v4_soft_term

    data["PRI_met"] = vmet.pt()
    data["PRI_met_phi"] = vmet.phi()

    DECIMALS = 3

    data["PRI_had_pt"] = data["PRI_had_pt"].round(decimals=DECIMALS)
    data["PRI_had_eta"] = data["PRI_had_eta"].round(decimals=DECIMALS)
    data["PRI_had_phi"] = data["PRI_had_phi"].round(decimals=DECIMALS)
    data["PRI_lep_pt"] = data["PRI_lep_pt"].round(decimals=DECIMALS)
    data["PRI_lep_eta"] = data["PRI_lep_eta"].round(decimals=DECIMALS)
    data["PRI_lep_phi"] = data["PRI_lep_phi"].round(decimals=DECIMALS)
    data["PRI_met"] = data["PRI_met"].round(decimals=DECIMALS)
    data["PRI_met_phi"] = data["PRI_met_phi"].round(decimals=DECIMALS)
    data["PRI_jet_leading_pt"] = data["PRI_jet_leading_pt"].round(decimals=DECIMALS)
    data["PRI_jet_leading_eta"] = data["PRI_jet_leading_eta"].round(decimals=DECIMALS)
    data["PRI_jet_leading_phi"] = data["PRI_jet_leading_phi"].round(decimals=DECIMALS)
    data["PRI_jet_subleading_pt"] = data["PRI_jet_subleading_pt"].round(
        decimals=DECIMALS
    )
    data["PRI_jet_subleading_eta"] = data["PRI_jet_subleading_eta"].round(
        decimals=DECIMALS
    )
    data["PRI_jet_subleading_phi"] = data["PRI_jet_subleading_phi"].round(
        decimals=DECIMALS
    )
    data["PRI_jet_all_pt"] = data["PRI_jet_all_pt"].round(decimals=DECIMALS)

    return data


def make_unweighted_set(data_set):
    keys = ["htautau", "ztautau", "ttbar", "diboson"]
    unweighted_set = {}
    for key in keys:
        unweighted_set[key] = data_set["data"][
            data_set["detailed_labels"] == key
        ].sample(frac=1, random_state=31415)

    return unweighted_set


def postprocess(data):
    """
    Select the events with the following conditions:
    * PRI_had_pt > 26
    * PRI_jet_leading_pt > 26
    * PRI_jet_subleading_pt > 26
    * PRI_lep_pt > 20

    This is applied to the dataset after the systematics are applied

    Args:
        data (pandas.DataFrame): The manipulated dataset

    Returns:
        pandas.DataFrame: The postprocessed dataset
    """
    # apply higher threshold on had pt (dropping events)
    data = data.drop(data[data.PRI_had_pt < 26].index)

    # need to reindex
    data.reset_index(drop=True, inplace=True)

    # apply threshold on leading and subleading jets if they exist
    # note that it is assumed that the systematics transformation
    # is monotonous in pt so that leading and subleading jet
    #  should never be swapped

    # if subleading jet pt below high threshold, do so it never existed
    mask = data["PRI_jet_subleading_pt"].between(0, 26)
    data.loc[mask, "PRI_jet_all_pt"] -= data["PRI_jet_subleading_pt"]
    data.loc[mask, "PRI_jet_subleading_pt"] = -25
    data.loc[mask, "PRI_jet_subleading_eta"] = -25
    data.loc[mask, "PRI_jet_subleading_phi"] = -25
    data.loc[mask, "PRI_n_jets"] -= 1

    # if leading jet pt below high threshold, do so it never existed
    mask = data["PRI_jet_leading_pt"].between(0, 26)
    data.loc[mask, "PRI_jet_all_pt"] -= data["PRI_jet_leading_pt"]
    data.loc[mask, "PRI_jet_leading_pt"] = -25
    data.loc[mask, "PRI_jet_leading_eta"] = -25
    data.loc[mask, "PRI_jet_leading_phi"] = -25
    data.loc[mask, "PRI_n_jets"] -= 1

    # apply low threshold on lepton pt (does nothing)
    data = data.drop(data[data.PRI_lep_pt < 20].index)

    return data


def systematics(
    data_set=None,
    tes=1.0,
    jes=1.0,
    soft_met=0.0,
    seed=31415,
    ttbar_scale=None,
    diboson_scale=None,
    bkg_scale=None,
    dopostprocess=True,
):
    """
    Apply systematics to the dataset

    Args:
        * data_set (dict)/(df): The dataset to apply systematics to
        * tes (float): The factor applied to PRI_had_pt
        * jes (float): The factor applied to all jet pt
        * soft_met (float): The additional soft MET energy
        * seed (int): The random seed
        * ttbar_scale (float): The scaling factor for ttbar background
        * diboson_scale (float): The scaling factor for diboson background
        * bkg_scale (float): The scaling factor for other backgrounds

    Returns:
        dict: The dataset with applied systematics
    """
    if isinstance(data_set, pd.DataFrame):
        data_df = data_set.copy()
        data_type = "df"
    elif isinstance(data_set, dict):
        if "data" not in data_set.keys():
            raise ValueError("data_set must contain a 'data' key")
        if "weights" not in data_set.keys():
            raise ValueError("data_set must contain a 'weights' key")

        data_type = "dict"

        data_df = data_set["data"].copy()
        for key in data_set.keys():
            if key not in ["data", "settings"]:
                data_df[key] = data_set[key]
    else:
        raise ValueError("data_set must be a pandas DataFrame or a dictionary")

    # modify primary features according to tes, jes softmet
    data_syst = apply_feature_distortion(
        data=data_df.copy(),
        tau_energy_scale_syst=tes,
        jet_energy_scale_syst=jes,
        soft_met=soft_met,
        seed=seed,
    )

    if dopostprocess:
        # deal with thresholds on had pt and jet pt
        # possibly remove sub leading jet
        # possibly remove events
        data_syst = postprocess(data_syst)

    if "detailed_labels" in data_syst.columns:
        if "weights" in data_syst.columns:
            weights = data_syst["weights"].copy()
        else:
            weights = np.ones(data_syst.shape[0])

        if ttbar_scale is not None:
            weights = ttbar_bkg_weight_norm(
                weights, data_syst["detailed_labels"], ttbar_scale
            )

        if diboson_scale is not None:
            weights = diboson_bkg_weight_norm(
                weights, data_syst["detailed_labels"], diboson_scale
            )

        if bkg_scale is not None:
            weights = all_bkg_weight_norm(weights, data_syst["labels"], bkg_scale)

        data_syst["weights"] = weights

    # build resulting dictionary / dataframe

    from HiggsML.derived_quantities import add_derived_variables

    if data_type == "df":
        return add_derived_variables(data_syst)
    else:
        data_syst_set = {}
        for key in data_set.keys():
            if key not in ["data", "settings"]:
                data_syst_set[key] = data_syst.pop(key)
        # compute DERived features
        data_syst_set["data"] = add_derived_variables(data_syst)
        if "settings" in data_set.keys():
            data_syst_set["settings"] = data_set["settings"]

        return data_syst_set


def get_bootstrapped_dataset(
    test_set,
    mu=1.0,
    seed=31415,
    ttbar_scale=None,
    diboson_scale=None,
    bkg_scale=None,
    poisson=True,
):
    """
    Generate a bootstrapped dataset

    Args:
        * test_set (dict): The original test dataset
        * mu (float): The scaling factor for htautau background
        * seed (int): The random seed
        * ttbar_scale (float): The scaling factor for ttbar background
        * diboson_scale (float): The scaling factor for diboson background
        * bkg_scale (float): The scaling factor for other backgrounds

    Returns:
        pandas.DataFrame: The bootstrapped dataset
    """
    bkg_norm = {
        "ztautau": 1.0,
        "diboson": 1.0,
        "ttbar": 1.0,
        "htautau": 1.0,
    }

    if bkg_scale is not None:
        bkg_scale_ = bkg_scale
    else:
        bkg_scale_ = 1.0

    if ttbar_scale is not None:
        bkg_norm["ttbar"] = ttbar_scale * bkg_scale_

    if diboson_scale is not None:
        bkg_norm["diboson"] = diboson_scale * bkg_scale_

    if bkg_scale is not None:
        bkg_norm["ztautau"] = bkg_scale_

    bkg_norm["htautau"] = mu

    pseudo_data = []
    test_set_seed = seed
    for i, key in enumerate(test_set.keys()):
        test_set_seed = test_set_seed + i

        if poisson:
            random_state = np.random.RandomState(seed=test_set_seed)
            new_weights = random_state.poisson(bkg_norm[key] * test_set[key]["weights"])
        else:
            new_weights = bkg_norm[key] * test_set[key]["weights"]

        temp_data = test_set[key][new_weights > 0]

        temp_data.loc[:, "weights"] = new_weights[new_weights > 0]

        pseudo_data.append(temp_data)

    pseudo_data = pd.concat(pseudo_data)

    pseudo_data.reset_index(drop=True, inplace=True)

    unweighted_data = repeat_rows_by_weight(pseudo_data.copy(), seed=seed)

    return unweighted_data


def get_systematics_dataset(
    data,
    tes=1.0,
    jes=1.0,
    soft_met=0.0,
):

    weights = np.ones(data.shape[0])

    data_syst = systematics(
        data_set={"data": data, "weights": weights},
        tes=tes,
        jes=jes,
        soft_met=soft_met,
    )

    return data_syst


def generate_pseudo_exp_data(data, set_mu=1.0, dict_systematics=None, seed=0):

    if dict_systematics is None:
        dict_systematics = {
            "tes": False,
            "jes": False,
            "soft_met": False,
            "ttbar_scale": False,
            "diboson_scale": False,
            "bkg_scale": False,
        }

    random_state = np.random.RandomState(seed)

    if dict_systematics["tes"]:
        tes = np.clip(random_state.normal(loc=1.0, scale=0.001), a_min=0.99, a_max=1.01)
    else:
        tes = 1.0
    if dict_systematics["jes"]:
        jes = np.clip(random_state.normal(loc=1.0, scale=0.001), a_min=0.99, a_max=1.01)
    else:
        jes = 1.0
    if dict_systematics["soft_met"]:
        soft_met = np.clip(
            random_state.lognormal(mean=0.0, sigma=1.0), a_min=0.0, a_max=5.0
        )
    else:
        soft_met = 0.0

    if dict_systematics["ttbar_scale"]:
        ttbar_scale = np.clip(
            random_state.normal(loc=1.0, scale=0.02), a_min=0.8, a_max=1.2
        )
    else:
        ttbar_scale = None

    if dict_systematics["diboson_scale"]:
        diboson_scale = np.clip(
            random_state.normal(loc=1.0, scale=0.25), a_min=0.0, a_max=2.0
        )
    else:
        diboson_scale = None

    if dict_systematics["bkg_scale"]:
        bkg_scale = np.clip(
            random_state.normal(loc=1.0, scale=0.001), a_min=0.99, a_max=1.01
        )
    else:
        bkg_scale = None

    # get bootstrapped dataset from the original test set
    pesudo_exp_data = get_bootstrapped_dataset(
        data,
        mu=set_mu,
        ttbar_scale=ttbar_scale,
        diboson_scale=diboson_scale,
        bkg_scale=bkg_scale,
        seed=seed,
    )

    test_set = get_systematics_dataset(
        pesudo_exp_data,
        tes=tes,
        jes=jes,
        soft_met=soft_met,
    )

    return test_set


# Assuming 'data_set' is a DataFrame with a 'weights' column
def repeat_rows_by_weight(data_set, seed=31415):

    # Ensure 'weights' column is integer, as fractional weights don't make
    # sense for row repetition
    data_set["weights"] = data_set["weights"].astype(int)

    # Repeat rows based on the 'weights' column
    repeated_data_set = data_set.loc[data_set.index.repeat(data_set["weights"])]

    # Reset index to avoid duplicate indices
    repeated_data_set.reset_index(drop=True, inplace=True)

    repeated_data_set = repeated_data_set.sample(frac=1, random_state=seed).reset_index(
        drop=True
    )

    repeated_data_set.drop(columns="weights", inplace=True)

    return repeated_data_set
