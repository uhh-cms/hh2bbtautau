# coding: utf-8

"""
Definition of variables.
"""

from __future__ import annotations

import abc
import functools
import itertools

import order as od

from columnflow.columnar_util import (
    EMPTY_FLOAT, Route, attach_coffea_behavior, optional_column, has_ak_column, full_like, ak_concatenate_safe,
)
from columnflow.util import maybe_import
from columnflow.types import Sequence, Callable, Type, Any

from hbt.util import (
    create_lvector_xyz, stack_lvectors, rotate_px_py, delta_r12, delta_eta12, delta_phi12, with_type, logit,
)

np = maybe_import("numpy")
ak = maybe_import("awkward")


def add_variables(config: od.Config) -> None:
    """
    Adds all variables to a *config*.
    """
    # helper that automatically adds null_value and under/overflow flags if not specified
    def add_variable(*args, **kwargs) -> od.Variable:
        kwargs.setdefault("null_value", EMPTY_FLOAT)
        # create the variable
        variable = config.add_variable(*args, **kwargs)
        # defaults
        if not variable.has_aux("underflow"):
            variable.x.underflow = True
        if not variable.has_aux("overflow"):
            variable.x.overflow = True
        # return result
        return variable

    add_variable(
        name="event",
        expression="event",
        binning=(100, 0.0, 1.0e9),
        x_title="Event number",
    )
    add_variable(
        name="run",
        expression="run",
        binning=(100, 100000.0, 500000.0),
        x_title="Run number",
    )
    add_variable(
        name="lumi",
        expression="luminosityBlock",
        binning=(100, 0.0, 5000.0),
        x_title="Luminosity block",
    )
    add_variable(
        name="npvs",
        expression="PV.npvs",
        binning=(50, 0.0, 100.0),
        x_title="N PVs",
    )
    add_variable(
        name="ht",
        expression=(var_ht := VarHt()),
        aux={"inputs": var_ht.uses},
        binning=[0, 80, 120, 160, 200, 240, 280, 320, 400, 500, 600, 800],
        unit="GeV",
        x_title="HT",
    )
    add_variable(
        name="jet_pt",
        expression="Jet.pt",
        binning=(40, 0.0, 400.0),
        unit="GeV",
        x_title=r"all Jet $p_{T}$",
    )
    add_variable(
        name="jet1_pt",
        expression="Jet.pt[:,0]",
        binning=(40, 0.0, 400.0),
        unit="GeV",
        x_title=r"Leading jet $p_{T}$",
    )
    add_variable(
        name="jet1_eta",
        expression="Jet.eta[:,0]",
        binning=(30, -3.0, 3.0),
        x_title=r"Leading jet $\eta$",
    )
    add_variable(
        name="jet1_phi",
        expression="Jet.phi[:,0]",
        binning=(66, -3.3, 3.3),
        x_title=r"Leading jet $\phi$",
    )
    add_variable(
        name="jet1_chEmEF",
        expression="Jet.chEmEF[:,0]",
        binning=(40, 0.0, 0.2),
        x_title="Leading jet chEmEF",
    )
    add_variable(
        name="jet1_muEF",
        expression="Jet.muEF[:,0]",
        binning=(40, 0.6, 1.0),
        x_title="Leading jet muEF",
    )
    add_variable(
        name="jet1_btag",
        expression=f"Jet.{config.x.btag_default.jet_column}[:,0]",
        binning=(40, 0.0, 1.0),
        x_title=f"Leading jet {config.x.btag_default.btv_name} b-tag score",
    )
    add_variable(
        name="jet2_pt",
        expression="Jet.pt[:,1]",
        binning=(40, 0.0, 400.0),
        unit="GeV",
        x_title=r"Subleading jet $p_{T}$",
    )
    add_variable(
        name="jet2_eta",
        expression="Jet.eta[:,1]",
        binning=(30, -3.0, 3.0),
        x_title=r"Subleading jet $\eta$",
    )
    add_variable(
        name="jet2_phi",
        expression="Jet.phi[:,1]",
        binning=(66, -3.3, 3.3),
        x_title=r"Subleading jet $\phi$",
    )

    add_variable(
        name="n_hhbtag",
        expression="n_hhbtag",
        binning=(4, -0.5, 3.5),
        x_title="Number of HH b-tags",
        discrete_x=True,
    )
    add_variable(
        name="njets",
        expression=lambda events: ak.num(events.Jet["pt"], axis=1),
        aux={"inputs": {"Jet.pt"}},
        binning=(11, -0.5, 10.5),
        x_title=r"Number of jets",
    )
    add_variable(
        name="nbjets_deepjet",
        expression=(var_nbjets := VarNBTags()).partial(config_inst=config, attr="btagDeepFlavB"),
        aux={"inputs": var_nbjets.uses},
        binning=(11, -0.5, 10.5),
        x_title=r"Number of b-jets (DeepJet medium)",
        discrete_x=True,
    )
    add_variable(
        name="nbjets_pnet",
        expression=(var_nbjets := VarNBTags()).partial(config_inst=config, attr="btagPNetB"),
        aux={"inputs": var_nbjets.uses},
        binning=(11, -0.5, 10.5),
        x_title=r"Number of b-jets (PNet medium)",
        discrete_x=True,
    )

    add_variable(
        name="nbjets_pnet_overflow",
        expression=config.variables.n.nbjets_pnet.expression,
        aux={**config.variables.n.nbjets_pnet.aux, "overflow": True},
        binning=(4, -0.5, 3.5),
        x_title=r"Number of b-jets (PNet medium)",
        discrete_x=True,
    )
    add_variable(
        name="nbjets_upart",
        expression=(var_nbjets := VarNBTags()).partial(config_inst=config, attr="btagUParTAK4B"),
        aux={"inputs": var_nbjets.uses},
        binning=(11, -0.5, 10.5),
        x_title=r"Number of b-jets (UParT medium)",
        discrete_x=True,
    )
    add_variable(
        name="nbjets_upart_overflow",
        expression=config.variables.n.nbjets_upart.expression,
        aux={**config.variables.n.nbjets_upart.aux, "overflow": True},
        binning=(4, -0.5, 3.5),
        x_title=r"Number of b-jets (UParT medium)",
        discrete_x=True,
    )

    # regression variables
    for n in range(1, 2 + 1):
        for v in ["px", "py", "pz"]:
            add_variable(
                name=f"reg_dnn_nu{n}_{v}",
                expression=f"reg_dnn_moe_nu{n}_{v}",
                binning=(40, -150, 150),
                x_title=rf"Regressed $\nu_{n} {v}$",
            )

    add_variable(
        name="reg_met_px",
        expression=(var_met_reg := VarMETReg()).partial(attr="px"),
        aux={"inputs": var_met_reg.uses},
        binning=(50, -250.0, 250.0),
        x_title=r"$\nu_1 p_x + \nu_2 p_x$ (regressed)",
    )
    add_variable(
        name="reg_met_py",
        expression=var_met_reg.partial(attr="py"),
        aux={"inputs": var_met_reg.uses},
        binning=(50, -250.0, 250.0),
        x_title=r"$\nu_1 p_y + \nu_2 p_y$ (regressed)",
    )

    # weights
    add_variable(
        name="mc_weight",
        expression="mc_weight",
        binning=(200, -10, 10),
        x_title="MC weight",
    )
    add_variable(
        name="pu_weight",
        expression="pu_weight",
        binning=(40, 0, 2),
        x_title="Pileup weight",
    )
    add_variable(
        name="normalized_pu_weight",
        expression="normalized_pu_weight",
        binning=(40, 0, 2),
        x_title="Normalized pileup weight",
    )
    add_variable(
        name="btag_weights_pnet",
        expression="btag_weights_pnet",
        binning=(60, 0, 3),
        x_title="b-tag weight (PNet)",
    )
    add_variable(
        name="normalized_btag_weight_pnet",
        expression="normalized_btag_weight",
        binning=(60, 0, 3),
        x_title="Normalized b-tag weight (PNet)",
    )
    add_variable(
        name="normalized_njet_btag_weight_pnet",
        expression="normalized_njet_btag_weight_pnet",
        binning=(60, 0, 3),
        x_title="$N_{jet}$ normalized b-tag weight (PNet)",
    )
    add_variable(
        name="btag_weights_upart",
        expression="btag_weights_upart",
        binning=(60, 0, 3),
        x_title="b-tag weight (UParT)",
    )

    # cutflow variables
    add_variable(
        name="cf_njet",
        expression="cutflow.n_jet",
        binning=(17, -0.5, 16.5),
        x_title="Jet multiplicity",
        discrete_x=True,
    )
    add_variable(
        name="cf_ht",
        expression="cutflow.ht",
        binning=(40, 0.0, 400.0),
        unit="GeV",
        x_title=r"$H_{T}$",
    )
    add_variable(
        name="cf_jet1_pt",
        expression="cutflow.jet1_pt",
        binning=(40, 0.0, 400.0),
        unit="GeV",
        x_title=r"Leading jet $p_{T}$",
    )
    add_variable(
        name="cf_jet1_eta",
        expression="cutflow.jet1_eta",
        binning=(40, -5.0, 5.0),
        x_title=r"Leading jet $\eta$",
    )
    add_variable(
        name="cf_jet1_phi",
        expression="cutflow.jet1_phi",
        binning=(66, -3.3, 3.3),
        x_title=r"Leading jet $\phi$",
    )
    add_variable(
        name="cf_jet2_pt",
        expression="cutflow.jet2_pt",
        binning=(40, 0.0, 400.0),
        unit="GeV",
        x_title=r"Subleading jet $p_{T}$",
    )

    # dihhbjet variables
    add_variable(
        name="dihhbjet_energy",
        expression=(var_dihhbjet := VarDiHHBJet()).partial(attr="energy"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(40, 40, 300),
        unit="GeV",
        x_title=r"$E_{bb}$",
    )
    add_variable(
        name="dihhbjet_mass",
        expression=var_dihhbjet.partial(attr="mass"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(30, 0, 300),
        unit="GeV",
        x_title=r"$m_{bb}$",
    )
    add_variable(
        name="dihhbjet_mass_hzoom",
        expression=var_dihhbjet.partial(attr="mass"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(75, 0, 250),
        unit="GeV",
        x_title=r"$m_{bb}$",
    )
    add_variable(
        name="dihhbjet_pt",
        expression=var_dihhbjet.partial(attr="pt"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(40, 0, 200),
        unit="GeV",
        x_title=r"$p_{T,bb}$",
    )
    add_variable(
        name="dihhbjet_eta",
        expression=var_dihhbjet.partial(attr="eta"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(50, -5, 5),
        x_title=r"$\eta_{bb}$",
    )
    add_variable(
        name="dihhbjet_phi",
        expression=var_dihhbjet.partial(attr="phi"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(66, -3.3, 3.3),
        x_title=r"$\phi_{bb}$",
    )
    add_variable(
        name="dihhbjet_dr",
        expression=var_dihhbjet.partial(attr="dr"),
        aux={"inputs": var_dihhbjet.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta R_{bb}$",
    )

    # visible dilepton variables
    add_variable(
        name="dilep_vis_energy",
        expression=(var_dilepvis := VarDiLepVis()).partial(attr="energy"),
        aux={"inputs": var_dilepvis.uses},
        binning=(40, 40, 300),
        unit="GeV",
        x_title=r"$E_{ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_mass",
        expression=var_dilepvis.partial(attr="mass"),
        aux={"inputs": var_dilepvis.uses},
        binning=(50, 0.0, 250.0),
        unit="GeV",
        x_title=r"$m_{ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_pt",
        expression=var_dilepvis.partial(attr="pt"),
        aux={"inputs": var_dilepvis.uses},
        binning=(40, 0, 200),
        unit="GeV",
        x_title=r"$p_{T,ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_pt_low",
        expression=var_dilepvis.partial(attr="pt"),
        aux={"inputs": var_dilepvis.uses, "overflow": False, "underflow": False},
        binning=(50, 0, 50),
        unit="GeV",
        x_title=r"$p_{T,ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_eta",
        expression=var_dilepvis.partial(attr="eta"),
        aux={"inputs": var_dilepvis.uses},
        binning=(50, -5, 5),
        x_title=r"$\eta_{ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_phi",
        expression=var_dilepvis.partial(attr="phi"),
        aux={"inputs": var_dilepvis.uses},
        binning=(66, -3.3, 3.3),
        x_title=r"$\phi_{ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_dr",
        expression=var_dilepvis.partial(attr="dr"),
        aux={"inputs": var_dilepvis.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta R_{ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_deta",
        expression=var_dilepvis.partial(attr="deta"),
        aux={"inputs": var_dilepvis.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta \eta_{ll}$ (visible)",
    )
    add_variable(
        name="dilep_vis_dphi",
        expression=var_dilepvis.partial(attr="dphi"),
        aux={"inputs": var_dilepvis.uses},
        binning=(32, 0.0, 3.2),
        x_title=r"$\Delta \phi_{ll}$ (visible)",
    )

    # regressed dilepton variables
    add_variable(
        name="dilep_reg_energy",
        expression=(var_dilepreg := VarDiLepReg()).partial(attr="energy"),
        aux={"inputs": var_dilepreg.uses},
        binning=(40, 40, 300),
        unit="GeV",
        x_title=r"$E_{ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_mass",
        expression=var_dilepreg.partial(attr="mass"),
        aux={"inputs": var_dilepreg.uses},
        binning=(50, 0.0, 250.0),
        unit="GeV",
        x_title=r"$m_{ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_pt",
        expression=var_dilepreg.partial(attr="pt"),
        aux={"inputs": var_dilepreg.uses},
        binning=(40, 0, 200),
        unit="GeV",
        x_title=r"$p_{T,ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_pt_low",
        expression=var_dilepreg.partial(attr="pt"),
        aux={"inputs": var_dilepreg.uses, "overflow": False, "underflow": False},
        binning=(50, 0, 50),
        unit="GeV",
        x_title=r"$p_{T,ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_eta",
        expression=var_dilepreg.partial(attr="eta"),
        aux={"inputs": var_dilepreg.uses},
        binning=(50, -5, 5),
        x_title=r"$\eta_{ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_phi",
        expression=var_dilepreg.partial(attr="phi"),
        aux={"inputs": var_dilepreg.uses},
        binning=(66, -3.3, 3.3),
        x_title=r"$\phi_{ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_dr",
        expression=var_dilepreg.partial(attr="dr"),
        aux={"inputs": var_dilepreg.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta R_{ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_deta",
        expression=var_dilepreg.partial(attr="deta"),
        aux={"inputs": var_dilepreg.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta \eta_{ll}$ (regressed)",
    )
    add_variable(
        name="dilep_reg_dphi",
        expression=var_dilepreg.partial(attr="dphi"),
        aux={"inputs": var_dilepreg.uses},
        binning=(32, 0.0, 3.2),
        x_title=r"$\Delta \phi_{ll}$ (regressed)",
    )

    add_variable(
        name="min_dr_lep1_jets",
        expression=lambda events: (
            ak.min(stack_lvectors([events.Electron, events.Muon, events.Tau])[..., 0].delta_r(events.Jet), axis=1)
        ),
        aux={"inputs": {"{Electron,Muon,Tau,Jet}.{pt,eta,phi,mass}"}},
        binning=(40, 0.0, 4.0),
        x_title=r"Min $\Delta R_{l_1, jets}$",
    )

    # met variables
    def met_pt_args(x_postfix=None, binning=(40, 0, 200)):
        x_title = r"MET"
        if x_postfix:
            if isinstance(x_postfix, (list, tuple)):
                x_postfix = ", ".join(x_postfix)
            x_title += f" ({x_postfix})"
        return {
            "binning": binning,
            "x_title": x_title,
            "unit": "GeV",
        }

    def met_phi_args(x_postfix=None):
        x_title = r"MET $\phi$"
        if x_postfix:
            if isinstance(x_postfix, (list, tuple)):
                x_postfix = ", ".join(x_postfix)
            x_title += f" ({x_postfix})"
        return {
            "binning": (34, -3.4, 3.4),
            "x_title": x_title,
        }

    add_variable(
        name="met_pt",
        expression="PuppiMET.pt",
        **met_pt_args(),
    )
    add_variable(
        name="met_phi",
        expression="PuppiMET.phi",
        **met_phi_args(),
    )
    add_variable(
        name="met_px",
        expression="PuppiMET.px",
        aux={"inputs": ["PuppiMET.{pt,phi}"]},
        binning=(50, -250, 250),
        x_title=r"MET$_x$",
    )
    add_variable(
        name="met_py",
        expression="PuppiMET.py",
        aux={"inputs": ["PuppiMET.{pt,phi}"]},
        binning=(50, -250, 250),
        x_title=r"MET$_y$",
    )
    add_variable(
        name="met_pt_nosmear",
        expression=(var_met_pt_nosmear := FallbackVarExp(columns=["PuppiMET.pt_unsmeared", "PuppiMET.pt"])),
        aux={"inputs": var_met_pt_nosmear.uses},
        **met_pt_args(x_postfix="unsmeared"),
    )
    add_variable(
        name="met_pt_nophi",
        expression=(var_met_pt_nophi := FallbackVarExp(columns=["PuppiMET.pt_metphi_uncorrected", "PuppiMET.pt"])),
        aux={"inputs": var_met_pt_nophi.uses},
        **met_pt_args(x_postfix="phi uncorr."),
    )
    add_variable(
        name="met_pt_norecoil",
        expression=(var_met_pt_norecoil := FallbackVarExp(columns=["PuppiMET.pt_recoil_uncorrected", "PuppiMET.pt"])),
        aux={"inputs": var_met_pt_norecoil.uses},
        **met_pt_args(x_postfix="recoil uncorr."),
    )
    for i in range(2):
        add_variable(
            name=f"met_pt_reglep{i + 1}_parallel",
            expression=(lambda i: lambda events: (
                events.PuppiMET.pt * np.cos(events.PuppiMET.delta_phi(var_dilepreg(events, "raw")[:, i]))
            ))(i),
            aux={"inputs": var_dilepreg.uses | {"PuppiMET.{pt,phi}"}},
            **met_pt_args(binning=(40, -200, 200), x_postfix=rf"$\parallel$ reg. lep$_{i + 1}$"),
        )
        add_variable(
            name=f"met_pt_reglep{i + 1}_perpendicular",
            expression=(lambda i: lambda events: (
                events.PuppiMET.pt * np.sin(events.PuppiMET.delta_phi(var_dilepreg(events, "raw")[:, i]))
            ))(i),
            aux={"inputs": var_dilepreg.uses | {"PuppiMET.{pt,phi}"}},
            **met_pt_args(binning=(40, -200, 200), x_postfix=rf"$\perp$ reg. lep$_{i + 1}$"),
        )

    # visible hh variables
    add_variable(
        name="hh_vis_energy",
        expression=(var_hhvis := VarHHVis()).partial(attr="energy"),
        aux={"inputs": var_hhvis.uses},
        binning=(35, 100, 800),
        unit="GeV",
        x_title=r"$E_{ll+bb}$ (visible)",
    )
    add_variable(
        name="hh_vis_mass",
        expression=var_hhvis.partial(attr="mass"),
        aux={"inputs": var_hhvis.uses},
        binning=(60, 0, 1200),
        unit="GeV",
        x_title=r"$m_{ll+bb}$ (visible)",
    )
    add_variable(
        name="hh_vis_pt",
        expression=var_hhvis.partial(attr="pt"),
        aux={"inputs": var_hhvis.uses},
        binning=(40, 0, 400),
        unit="GeV",
        x_title=r"$p_{T,ll+bb}$ (visible)",
    )
    add_variable(
        name="hh_vis_eta",
        expression=var_hhvis.partial(attr="eta"),
        aux={"inputs": var_hhvis.uses},
        binning=(50, -5, 5),
        x_title=r"$\eta_{ll+bb}$ (visible)",
    )
    add_variable(
        name="hh_vis_phi",
        expression=var_hhvis.partial(attr="phi"),
        aux={"inputs": var_hhvis.uses},
        binning=(66, -3.3, 3.3),
        x_title=r"$\phi_{ll+bb}$ (visible)",
    )
    add_variable(
        name="hh_vis_dr",
        expression=var_hhvis.partial(attr="dr"),
        aux={"inputs": var_hhvis.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta R_{ll,bb}$ (visible)",
    )

    # regressed hh variables
    add_variable(
        name="hh_reg_energy",
        expression=(var_hhreg := VarHHReg()).partial(attr="energy"),
        aux={"inputs": var_hhreg.uses},
        binning=(35, 100, 800),
        unit="GeV",
        x_title=r"$E_{ll+bb}$ (regressed)",
    )
    add_variable(
        name="hh_reg_mass",
        expression=var_hhreg.partial(attr="mass"),
        aux={"inputs": var_hhreg.uses},
        binning=(60, 0, 1200),
        unit="GeV",
        x_title=r"$m_{ll+bb}$ (regressed)",
        # x_title=r"$m_{ll+bb}$ (bb x, ll x, reg y)",
    )
    add_variable(
        name="hh_reg_pt",
        expression=var_hhreg.partial(attr="pt"),
        aux={"inputs": var_hhreg.uses},
        binning=(40, 0, 400),
        unit="GeV",
        x_title=r"$p_{T,ll+bb}$ (regressed)",
    )
    add_variable(
        name="hh_reg_eta",
        expression=var_hhreg.partial(attr="eta"),
        aux={"inputs": var_hhreg.uses},
        binning=(50, -5, 5),
        x_title=r"$\eta_{ll+bb}$ (regressed)",
    )
    add_variable(
        name="hh_reg_phi",
        expression=var_hhreg.partial(attr="phi"),
        aux={"inputs": var_hhreg.uses},
        binning=(66, -3.3, 3.3),
        x_title=r"$\phi_{ll+bb}$ (regressed)",
    )
    add_variable(
        name="hh_reg_dr",
        expression=var_hhreg.partial(attr="dr"),
        aux={"inputs": var_hhreg.uses},
        binning=(30, 0, 6),
        x_title=r"$\Delta R_{ll,bb}$ (regressed)",
    )

    # hh kinfit variables
    add_variable(
        name="hh_kinfit_mass",
        expression="h_kinfit.hh.mass",
        binning=(60, 0, 1200),
        unit="GeV",
        x_title=r"$m_{ll+bb}$ (bb y, ll y, reg y)",
    )
    add_variable(
        name="hh_kinfit_vis_mass",
        expression="h_kinfit_vis.hh.mass",
        binning=(60, 0, 1200),
        unit="GeV",
        x_title=r"$m_{ll+bb}$ (bb y, ll y, reg x)",
    )
    add_variable(
        name="hh_kinfit_ll_mass",
        expression="h_kinfit_ll.hh.mass",
        binning=(60, 0, 1200),
        unit="GeV",
        x_title=r"$m_{ll+bb}$ (bb x, ll y, reg y)",
    )
    add_variable(
        name="hh_kinfit_b_scale",
        expression="h_kinfit.b_scale",
        binning=(30, 0, 3),
        x_title=r"$b$ scale",
    )
    add_variable(
        name="hh_kinfit_l_scale",
        expression="h_kinfit.l_scale",
        binning=(30, 0, 3),
        x_title=r"$l$ scale",
    )

    # hh generator variables
    add_variable(
        name="hh_gen_mass",
        expression=(var_hhgen := VarHHGen()).partial(attr="mass"),
        aux={"inputs": var_hhgen.uses},
        binning=(60, 0, 1200),
        unit="GeV",
        x_title=r"$m_{ll+bb}$ (Gen)",
    )

    # single lepton variables
    # single electron
    add_variable(
        name="e1_pt",
        expression="Electron.pt[:, 0]",
        binning=(30, 0, 150),
        x_title=r"Leading electron $p_{T}$",
    )
    add_variable(
        name="e2_pt",
        expression="Electron.pt[:,1]",
        binning=(30, 0, 150),
        x_title=r"Subleading electron $p_{T}$",
    )
    add_variable(
        name="e1_eta",
        expression="Electron.eta[:,0]",
        binning=(50, -2.5, 2.5),
        x_title=r"Leading electron $\eta$",
    )
    add_variable(
        name="e2_eta",
        expression="Electron.eta[:,1]",
        binning=(50, -2.5, 2.5),
        x_title=r"Subleading electron $\eta$",
    )
    add_variable(
        name="e1_phi",
        expression="Electron.phi[:,0]",
        binning=(66, -3.3, 3.3),
        x_title=r"Leading electron $\phi$",
    )
    add_variable(
        name="e2_phi",
        expression="Electron.phi[:,1]",
        binning=(66, -3.3, 3.3),
        x_title=r"Subleading electron $\phi$",
    )

    # single tau
    add_variable(
        name="tau1_pt",
        expression="Tau.pt[:, 0]",
        binning=(30, 0, 150),
        x_title=r"Leading tau p$_{T}$",
    )
    add_variable(
        name="tau2_pt",
        expression="Tau.pt[:,1]",
        binning=(30, 0, 150),
        x_title=r"Subleading tau $p_{T}$",
    )
    add_variable(
        name="tau1_eta",
        expression="Tau.eta[:,0]",
        binning=(50, -2.5, 2.5),
        x_title=r"Leading tau $\eta$",
    )
    add_variable(
        name="tau2_eta",
        expression="Tau.eta[:,1]",
        binning=(50, -2.5, 2.5),
        x_title=r"Subleading tau $\eta$",
    )
    add_variable(
        name="tau1_phi",
        expression="Tau.phi[:,0]",
        binning=(66, -3.3, 3.3),
        x_title=r"Leading tau $\phi$",
    )
    add_variable(
        name="tau2_phi",
        expression="Tau.phi[:,1]",
        binning=(66, -3.3, 3.3),
        x_title=r"Subleading tau $\phi$",
    )

    # single mu
    add_variable(
        name="mu1_pt",
        expression="Muon.pt[:,0]",
        binning=(30, 0, 150),
        x_title=r"Leading muon $p_{T}$",
    )
    add_variable(
        name="mu2_pt",
        expression="Muon.pt[:,1]",
        binning=(30, 0, 150),
        x_title=r"Subleading muon $p_{T}$",
    )
    add_variable(
        name="mu1_eta",
        expression="Muon.eta[:,0]",
        binning=(50, -2.5, 2.5),
        x_title=r"Leading muon $\eta$",
    )
    add_variable(
        name="mu2_eta",
        expression="Muon.eta[:,1]",
        binning=(50, -2.5, 2.5),
        x_title=r"Subleading muon $\eta$",
    )
    add_variable(
        name="mu1_phi",
        expression="Muon.phi[:,0]",
        binning=(66, -3.3, 3.3),
        x_title=r"Leading muon $\phi$",
    )
    add_variable(
        name="mu2_phi",
        expression="Muon.phi[:,1]",
        binning=(66, -3.3, 3.3),
        x_title=r"Subleading muon $\phi$",
    )

    # generator variables
    add_variable(
        name="dilep_gen_pt",
        expression="gen_dilepton_pt",
        binning=(50, 0, 500),
        x_title=r"Gen $p_{T,ll}$",
    )

    # weights
    add_variable(
        name="trigger_weight",
        expression="trigger_weight",
        binning=(40, 0.0, 2.0),
        x_title=r"Trigger weight",
    )

    # DNN outputs
    for proc in ["hh", "tt", "dy"]:
        # outputs of the resonant pDNN at SM-like mass and spin values
        add_variable(
            name=f"res_pdnn_{proc}",
            expression=f"res_pdnn_s0_m500_{proc}",
            binning=(25, 0.0, 1.0),
            x_title=rf"{proc.upper()} output node, res. pDNN$_{{m_{{HH}}=500\,GeV,s=0}}$",
        )

        # outputs of the resonant DNN trained over flat masses
        add_variable(
            name=f"res_dnn_{proc}",
            expression=f"res_dnn_{proc}",
            binning=(25, 0.0, 1.0),
            x_title=rf"{proc.upper()} output node, res. DNN",
        )

        add_variable(
            name=f"res_dnn_{proc}_fine",
            expression=f"res_dnn_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"{proc.upper()} output bin, res. DNN",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

        add_variable(
            name=f"run3_dnn_moe_{proc}",
            expression=f"run3_dnn_moe_{proc}",
            binning=(25, 0.0, 1.0),
            x_title=rf"DNN {proc.upper()} output",
        )

        add_variable(
            name=f"run3_dnn_moe_{proc}_10",
            expression=f"run3_dnn_moe_{proc}",
            binning=(10, 0.0, 1.0),
            x_title=rf"DNN {proc.upper()} output",
        )

        add_variable(
            name=f"run3_dnn_moe_{proc}_fine",
            expression=f"run3_dnn_moe_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

        add_variable(
            name=f"run3_dnn_moe_{proc}_logit",
            expression=functools.partial(logit, col=f"run3_dnn_moe_{proc}"),
            binning=(30, -15, 15),
            x_title=rf"logit(DNN {proc.upper()} output)",
            aux={"inputs": [f"run3_dnn_moe_{proc}"]},
        )

        add_variable(
            name=f"run3_dnn_moe_{proc}_logit_fine",
            expression=functools.partial(logit, col=f"run3_dnn_moe_{proc}"),
            binning=(2000, -15, 15),
            x_title=rf"logit(DNN {proc.upper()} output)",
            aux={
                "inputs": [f"run3_dnn_moe_{proc}"],
                "x_transformations": "equal_distance_with_indices",
            },
        )

        if proc == "hh":
            signal_proc_ids = [p.id for p, *_ in config.walk_processes() if p.has_tag("signal")]

            def shift(events: ak.Array, col: str, frac: float = 0.5) -> ak.Array | np.ndarray:
                is_signal = np.isin(events.process_id, signal_proc_ids)
                x = events[col]
                x = ak.where(is_signal, x + frac * (1 - x), x)
                return logit(x)

            for frac in [0.5, 0.7, 0.9]:
                frac_str = str(frac).replace(".", "p")
                add_variable(
                    name=f"run3_dnn_moe_{proc}_logit_fine_shift{frac_str}",
                    expression=functools.partial(shift, col=f"run3_dnn_moe_{proc}", frac=frac),
                    binning=(2000, -15, 15),
                    x_title=rf"logit(DNN {proc.upper()} output, shift{frac_str})",
                    aux={
                        "inputs": [f"run3_dnn_moe_{proc}"],
                        "x_transformations": "equal_distance_with_indices",
                    },
                )

        add_variable(
            name=f"run3_dnn_moe_{proc}_fine_5k",
            expression=f"run3_dnn_moe_{proc}",
            binning=(5000, 0.0, 1.0),
            x_title=rf"DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

        add_variable(
            name=f"run3_dnn_simple_{proc}",
            expression=f"run3_dnn_simple_{proc}",
            binning=(25, 0.0, 1.0),
            x_title=rf"DNN {proc.upper()} output",
        )

        add_variable(
            name=f"run3_dnn_simple_{proc}_fine",
            expression=f"run3_dnn_simple_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

        add_variable(
            name=f"run3_dnn_simple_kl1_{proc}_fine",
            expression=f"run3_dnn_simple_kl1_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

        add_variable(
            name=f"run3_dnn_simple_kl0_{proc}_fine",
            expression=f"run3_dnn_simple_kl0_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

        add_variable(
            name=f"run3_dnn_simple_allkl_{proc}_fine",
            expression=f"run3_dnn_simple_allkl_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )

    # vbf dnn variables
    for proc in ["hh_ggf", "hh_vbf", "tt", "dy"]:
        add_variable(
            name=f"vbf_dnn_moe_{proc}_fine",
            expression=f"vbf_dnn_moe_{proc}",
            binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
            x_title=rf"VBF DNN {proc.upper()} output",
            aux={"x_transformations": "equal_distance_with_indices"},
        )
        add_variable(
            name=f"vbf_dnn_moe_{proc}_logit_fine",
            expression=functools.partial(logit, col=f"vbf_dnn_moe_{proc}"),
            binning=(2000, -15, 15),
            x_title=rf"logit(VBF DNN {proc.upper()} output)",
            aux={
                "inputs": [f"vbf_dnn_moe_{proc}"],
                "x_transformations": "equal_distance_with_indices",
            },
        )

    # end-to-end DNN outputs
    add_variable(
        name="e2e_model1_hh_fine",
        expression="e2e_model1_hh",
        binning=np.linspace(0.0, 0.8, 801).tolist() + np.linspace(0.8, 1.0, 1001)[1:].tolist(),
        x_title=rf"E2E DNN {proc.upper()} output",
        aux={"x_transformations": "equal_distance_with_indices"},
    )

    # to be use with --hist-producer e2e
    add_variable(
        name="e2e_model1_bins",
        expression=(lambda events: [events[f"e2e_model1_bin{i}"] for i in range(50)]),
        binning=(50, -0.5, 49.5),
        x_title="E2E latent space bins",
        aux={"inputs": ["e2e_model1_bin*"]},
    )

    # triggers
    for startid, triggergroup in [
        (100, "single muon triggers"),
        (200, "single electron triggers"),
        (300, "mu-tau triggers"),
        (400, "e-tau triggers"),
        (500, "tau-tau triggers"),
        (600, "vbf triggers"),
        (700, "tau tau jet triggers"),
        (800, "quadjet triggers"),
    ]:
        add_variable(
            name=triggergroup.replace("-", "").replace(" ", "_"),
            expression="matched_trigger_ids",
            binning=(20, startid, startid + 20),
            x_title=triggergroup,
            aux={"overflow": False, "underflow": False},
        )

    #
    # add variations for different variables with different selections
    #

    def add_extended_variable(name, postfix, selection, x_postfix):
        v = config.get_variable(name).copy(
            name=f"{name}{postfix}",
            id="+",
            selection=selection,
        )
        v.x.inputs = set(v.x("inputs", [])) | set(selection.uses)
        v.x_title = f"{v.x_title[:-1]}, {x_postfix})" if v.x_title.endswith(")") else f"{v.x_title} ({x_postfix})"

        # if f"{name}{postfix}" == "dilep_vis_pt_lep1pt0to40":
        #     from IPython import embed; embed(header="wuuut")
        return config.add_variable(v)

    extensions = itertools.chain(
        itertools.product(
            [
                "met_pt", "met_phi", "met_pt_nosmear", "met_pt_nophi", "met_pt_norecoil", "met_pt_reglep1_parallel",
                "met_pt_reglep2_parallel", "met_pt_reglep1_perpendicular", "met_pt_reglep2_perpendicular",
                "dilep_vis_pt", "dilep_reg_pt", "dilep_vis_dr", "dilep_reg_dr",
                "mu1_pt",
            ], [
                ("_mll70to110", MaskDiLepPtVis(m_min=70.0, m_max=110.0), r"$70 \leq m_{ll} < 110$"),
                ("_mllreg70to110", MaskDiLepPtReg(m_min=70.0, m_max=110.0), r"reg. $70 \leq m_{ll} < 110$"),
                ("_mllreg10", MaskDiLepPtReg(m_min=10.0), r"reg. $m_{ll} \geq 10$"),
                ("_mllreg12", MaskDiLepPtReg(m_min=12.0), r"reg. $m_{ll} \geq 12$"),
                ("_mllreg15", MaskDiLepPtReg(m_min=15.0), r"reg. $m_{ll} \geq 15$"),
                ("_ptl20", MaskAllLepPtVis(pt_min=20.0), r"$p_{T,l} \geq 20$"),
                ("_ptl30", MaskAllLepPtVis(pt_min=30.0), r"$p_{T,l} \geq 30$"),
                ("_ptl40", MaskAllLepPtVis(pt_min=40.0), r"$p_{T,l} \geq 40$"),
                ("_ptl50", MaskAllLepPtVis(pt_min=50.0), r"$p_{T,l} \geq 50$"),
            ],
        ),
        itertools.product(
            ["dilep_vis_pt", "dilep_vis_dr"],
            [
                *[
                    (
                        f"_lep{i + 1}pt{pt_min}to{pt_max}",
                        MaskSingleLepPtVis(lep_index=i, pt_min=pt_min, pt_max=pt_max),
                        rf"${pt_min} \leq p_{{T,l{i + 1}}} < {pt_max}$",
                    )
                    for i in range(2)
                    for pt_min, pt_max in [(0, 40), (40, 80), (80, 120), (120, 160), (160, 200)]
                ],
                *[
                    (
                        f"_lep{i + 1}dm{dm if dm >= 0 else 'm1'}",
                        MaskSingleLepDecayMode(lep_index=i, dm=dm),
                        rf"DM$_{{{i + 1}}} = {dm}$",
                    )
                    for i in range(2)
                    for dm in [-1, 0, 1, 10, 11]
                ],
            ],
        ),
    )
    for name, (name_postfix, selection, x_postfix) in extensions:
        add_extended_variable(name, name_postfix, selection, x_postfix)


#
# tools for defining variable functions
#

class VarExp(metaclass=abc.ABCMeta):

    uses: set[str | Route] | None = None
    compose: dict[str, Type[VarExp]] | None = None

    def __init__(
        self,
        *,
        uses: Sequence[str | Route] | set[str | Route] | None = None,
        compose: dict[str, Type[VarExp]] | None = None,
    ) -> None:
        super().__init__()

        # store used columns
        self.uses = set(uses or self.__class__.uses or set())

        # create sub expressions for composing
        for attr, cls in (compose or self.__class__.compose or {}).items():
            assert attr not in {"uses", "compose"}
            inst = cls()
            setattr(self, attr, inst)
            self.uses.update(inst.uses)

    def partial(self, *args, **kwargs) -> Callable[[ak.Array], ak.Array | np.ndarray]:
        return functools.partial(self.__call__, *args, **kwargs) if args or kwargs else self.__call__

    def __call__(self, events: ak.Array) -> ak.Array | np.ndarray:
        raise NotImplementedError

    def raise_unknown_attr(self, attr) -> None:
        raise ValueError(f"unknown {self.__class__.__name__} attr: {attr}")

    def var_kwargs(
        self,
        *args,
        inputs: Sequence[str | Route] | set[str | Route] | None = None,
        aux: dict[str, Any] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        # default aux fields
        if aux is None:
            aux = {}
        # evaluate inputs
        inputs = (inputs or set())
        inputs.update(aux.get("inputs") or set())
        inputs.update(self.uses)
        # add back to aux
        if inputs:
            aux["inputs"] = inputs
        # build arguments
        return {
            "expression": self.partial(*args, **kwargs),
            "aux": aux,
        }


class FallbackVarExp(VarExp):

    def __init__(self, *, columns: Sequence[str | Route], **kwargs) -> None:
        super().__init__(**kwargs)

        # store columns in order as routes
        self.columns = list(map(optional_column, columns))

        # set uses to columns on instance-level
        self.uses = set(self.columns)

    def __call__(
        self,
        events: ak.Array,
        prepend: Sequence[str | Route] | None = None,
        append: Sequence[str | Route] | None = None,
    ) -> ak.Array | np.ndarray:
        columns = [
            *(map(optional_column, prepend) if prepend else []),
            *self.columns,
            *(map(optional_column, append) if append else []),
        ]
        for c in columns:
            if has_ak_column(events, c):
                return c.apply(events)
        raise ValueError(f"none of the columns exist in the events: {columns}")


#
# advanced variables
#

class VarHt(VarExp):

    uses = {"{Electron,Muon,Tau,Jet}.{pt,eta,phi,mass}"}

    def __call__(self, events: ak.Array) -> ak.Array:
        vectors = stack_lvectors([events.Electron, events.Muon, events.Tau, events.Jet])
        return vectors.sum(axis=-1).pt


class VarDiHHBJet(VarExp):

    uses = {"HHBJet.{pt,eta,phi,mass}"}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        events = attach_coffea_behavior(events, {"HHBJet": "Jet"})
        hhbjets = events.HHBJet[:, :2]

        if attr == "raw":
            return hhbjets
        if attr == "dr":
            return delta_r12(hhbjets)

        dijet = hhbjets.sum(axis=1)

        if attr is None:
            return dijet
        if attr == "mass":
            return dijet.mass
        if attr == "pt":
            return dijet.pt
        if attr == "eta":
            return dijet.eta
        if attr == "abs_eta":
            return abs(dijet.eta)
        if attr == "phi":
            return dijet.phi
        if attr == "energy":
            return dijet.energy

        self.raise_unknown_attr()


class VarDiLepVis(VarExp):

    uses = {"{Electron,Muon,Tau}.{pt,eta,phi,mass}"}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        leps = stack_lvectors([events.Electron, events.Muon, events.Tau])[..., :2]

        if attr == "raw":
            return leps
        if attr == "dr":
            return delta_r12(leps)
        if attr == "deta":
            return delta_eta12(leps)
        if attr == "dphi":
            return delta_phi12(leps)

        dilep = leps.sum(axis=-1)

        if attr is None:
            return dilep
        if attr == "mass":
            return dilep.mass
        if attr == "pt":
            return dilep.pt
        if attr == "eta":
            return dilep.eta
        if attr == "abs_eta":
            return abs(dilep.eta)
        if attr == "phi":
            return dilep.phi
        if attr == "energy":
            return dilep.energy

        self.raise_unknown_attr(attr)


class VarDiLepReg(VarExp):

    uses = {"reg_dnn_moe_nu{1,2}_p{x,y,z}"}
    compose = {"dilepvis": VarDiLepVis}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        dilepvis = self.dilepvis(events, attr="raw")

        # regressed nu components are relative to the visible dilep system and need to be rotated back
        ref_phi = dilepvis.sum(axis=-1).phi
        nu1 = create_lvector_xyz(
            *rotate_px_py(events.reg_dnn_moe_nu1_px, events.reg_dnn_moe_nu1_py, ref_phi),
            events.reg_dnn_moe_nu1_pz,
        )
        nu2 = create_lvector_xyz(
            *rotate_px_py(events.reg_dnn_moe_nu2_px, events.reg_dnn_moe_nu2_py, ref_phi),
            events.reg_dnn_moe_nu2_pz,
        )

        if attr == "nus":
            return nu1, nu2

        # build the two lep+nu pairs
        lnu1 = stack_lvectors([nu1, dilepvis[:, 0]]).sum(axis=-1)
        lnu2 = stack_lvectors([nu2, dilepvis[:, 1]]).sum(axis=-1)

        # build the full system
        dilep = stack_lvectors([lnu1, lnu2])

        if attr == "raw":
            return dilep
        if attr == "dr":
            return delta_r12(dilep)
        if attr == "deta":
            return delta_eta12(dilep)
        if attr == "dphi":
            return delta_phi12(dilep)

        dilep = dilep.sum(axis=-1)

        if attr is None:
            return dilep
        if attr == "mass":
            return dilep.mass
        if attr == "pt":
            return dilep.pt
        if attr == "eta":
            return dilep.eta
        if attr == "abs_eta":
            return abs(dilep.eta)
        if attr == "phi":
            return dilep.phi
        if attr == "energy":
            return dilep.energy

        self.raise_unknown_attr(attr)


class VarMETReg(VarExp):

    compose = {"dilepreg": VarDiLepReg}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        # build met
        nu1, nu2 = self.dilepreg(events, attr="nus")
        met = stack_lvectors([nu1, nu2]).sum(axis=-11)

        if attr in {None, "raw"}:
            return met
        if attr == "px":
            return met.px
        if attr == "py":
            return met.py + met.py
        if attr == "phi":
            return met.phi

        self.raise_unknown_attr(attr)


class VarHHVis(VarExp):

    compose = {"dihhbjet": VarDiHHBJet, "dilepvis": VarDiLepVis}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        dihhbjet = self.dihhbjet(events)
        dilepvis = self.dilepvis(events)
        hs = stack_lvectors([dihhbjet, dilepvis])

        if attr == "raw":
            return hs
        if attr == "dr":
            return delta_r12(hs)
        if attr == "deta":
            return delta_eta12(hs)
        if attr == "dphi":
            return delta_phi12(hs)

        hh = hs.sum(axis=1)

        if attr is None:
            return hh * 1
        if attr == "mass":
            return hh.mass
        if attr == "pt":
            return hh.pt
        if attr == "eta":
            return hh.eta
        if attr == "abs_eta":
            return abs(hh.eta)
        if attr == "phi":
            return hh.phi
        if attr == "energy":
            return hh.energy

        self.raise_unknown_attr(attr)


class VarHHReg(VarExp):

    compose = {"dihhbjet": VarDiHHBJet, "dilepreg": VarDiLepReg}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        dihhbjet = self.dihhbjet(events)
        dilepreg = self.dilepreg(events)
        hs = stack_lvectors([dihhbjet, dilepreg])

        if attr == "raw":
            return hs
        if attr == "dr":
            return delta_r12(hs)
        if attr == "deta":
            return delta_eta12(hs)
        if attr == "dphi":
            return delta_phi12(hs)

        hh = hs.sum(axis=1)

        if attr is None:
            return hh * 1
        if attr == "mass":
            return hh.mass
        if attr == "pt":
            return hh.pt
        if attr == "eta":
            return hh.eta
        if attr == "abs_eta":
            return abs(hh.eta)
        if attr == "phi":
            return hh.phi
        if attr == "energy":
            return hh.energy

        self.raise_unknown_attr(attr)


class VarHHGen(VarExp):

    uses = {"gen_higgs.h.{pt,eta,phi,mass}"}

    def __call__(self, events: ak.Array, attr: str | None = None) -> ak.Array:
        assert ak.all(ak.num(events.gen_higgs.h, axis=-1) == 2)
        hh = with_type("LorentzVector", events.gen_higgs.h)

        if attr == "raw":
            return hh
        if attr == "dr":
            return delta_r12(hh)
        if attr == "deta":
            return delta_eta12(hh)
        if attr == "dphi":
            return delta_phi12(hh)

        hh = hh.sum(axis=1)

        if attr is None:
            return hh * 1
        if attr == "mass":
            return hh.mass
        if attr == "pt":
            return hh.pt
        if attr == "eta":
            return hh.eta
        if attr == "abs_eta":
            return abs(hh.eta)
        if attr == "phi":
            return hh.phi
        if attr == "energy":
            return hh.energy

        self.raise_unknown_attr(attr)


class VarNBTags(VarExp):

    uses = {"Jet.{btagPNetB,btagDeepFlavB,btagUParTAK4B}"}

    def __call__(self, events: ak.Array, config_inst: od.Config, attr: str | None = None) -> ak.Array:
        wp = "medium"
        if attr == "btagPNetB":
            wp_value = config_inst.x.btag_working_points["particleNet"][wp]
        elif attr == "btagDeepFlavB":
            wp_value = config_inst.x.btag_working_points["deepjet"][wp]
        elif attr == "btagUParTAK4B":
            wp_value = config_inst.x.btag_working_points["upart"][wp]
        else:
            self.raise_unknown_attr(attr)

        return ak.sum(events.Jet[attr] >= wp_value, axis=1)


class _MultiMask(VarExp):

    @abc.abstractmethod
    def select(self, mask: ak.Array) -> ak.Array | np.ndarray:
        return


class _MaskLepPt(_MultiMask):

    def __init__(
        self,
        *,
        pt_min: int | float = 0.0,
        pt_max: int | float = -1.0,
        negate: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.pt_min = pt_min
        self.pt_max = pt_max
        self.negate = False

    def __call__(
        self,
        events: ak.Array,
        pt_min: int | float | None = None,
        pt_max: int | float | None = None,
        negate: bool | None = None,
    ) -> ak.Array:
        pt_min = pt_min if pt_min is not None else self.pt_min
        pt_max = pt_max if pt_max is not None else self.pt_max
        negate = negate if negate is not None else self.negate

        leps = self.dilep(events, attr="raw")
        mask = full_like(leps.pt, True, dtype=bool)

        if pt_min > 0.0:
            mask = mask & (leps.pt >= pt_min)
        if pt_max > 0.0:
            mask = mask & (leps.pt < pt_max)

        # select leptons to make final decision
        mask = self.select(mask)
        return ~mask if negate else mask


class MaskSingleLepPtVis(_MaskLepPt):

    compose = {"dilep": VarDiLepVis}

    def __init__(self, *, lep_index: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.lep_index = lep_index

    def select(self, mask: ak.Array) -> ak.Array | np.ndarray:
        return mask[:, self.lep_index]


class MaskSingleLepPtReg(MaskSingleLepPtVis):

    compose = {"dilep": VarDiLepReg}


class MaskAllLepPtVis(_MaskLepPt):

    compose = {"dilep": VarDiLepVis}

    def select(self, mask: ak.Array) -> ak.Array | np.ndarray:
        return ak.all(mask, axis=-1)


class MaskDiLepPtVis(VarExp):

    compose = {"dilep": VarDiLepVis}

    def __init__(
        self,
        *,
        m_min: int | float = 0.0,
        m_max: int | float = -1.0,
        negate: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.m_min = m_min
        self.m_max = m_max
        self.negate = False

    def __call__(
        self,
        events: ak.Array,
        m_min: int | float | None = None,
        m_max: int | float | None = None,
        negate: bool | None = None,
    ) -> ak.Array:
        m_min = m_min if m_min is not None else self.m_min
        m_max = m_max if m_max is not None else self.m_max
        negate = negate if negate is not None else self.negate

        m = self.dilep(events, attr="mass")
        mask = full_like(m, True, dtype=bool)

        if m_min > 0.0:
            mask = mask & (m >= m_min)
        if m_max > 0.0:
            mask = mask & (m < m_max)

        return ~mask if negate else mask


class MaskDiLepPtReg(MaskDiLepPtVis):

    compose = {"dilep": VarDiLepReg}


class MaskSingleLepDecayMode(VarExp):

    uses = {"{Electron,Muon,Tau}.pt", "Tau.decayMode"}

    def __init__(self, *, lep_index: int, dm: int, negate: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)

        self.lep_index = lep_index
        self.dm = dm
        self.negate = False

    def __call__(
        self,
        events: ak.Array,
        lep_index: int | None = None,
        dm: int | None = None,
        negate: bool | None = None,
    ) -> ak.Array | np.ndarray:
        lep_index = lep_index if lep_index is not None else self.lep_index
        dm = dm if dm is not None else self.dm
        negate = negate if negate is not None else self.negate
        assert lep_index in {0, 1}

        dms = ak_concatenate_safe(
            [
                full_like(events.Electron.pt, -1, dtype=np.int32),
                full_like(events.Muon.pt, -1, dtype=np.int32),
                events.Tau.decayMode,
            ],
            axis=1,
        )
        mask = ak.drop_none(dms, axis=1)[:, lep_index] == dm

        return ~mask if negate else mask
