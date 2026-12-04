# coding: utf-8

"""
Configuration of the HH → bb𝜏𝜏 analysis.
"""

from __future__ import annotations

import os
import sys
import re
import itertools
import functools

import law
import order as od
from scinum import Number

from columnflow.tasks.external import ExternalFile as Ext
from columnflow.util import DotDict, dev_sandbox, maybe_import
from columnflow.config_util import (
    get_root_processes_from_campaign, add_shift_aliases, get_shifts_from_sources, verify_config_processes,
)
from columnflow.columnar_util import ColumnCollection, skip_column
from columnflow.cms_util import CATInfo, CATSnapshot, CMSDatasetInfo
from columnflow.types import Callable, Sequence

from hbt import env_is_cern, force_desy_resources

np = maybe_import("numpy")
ak = maybe_import("awkward")


thisdir = os.path.dirname(os.path.abspath(__file__))

logger = law.logger.get_logger(__name__)


def add_config(
    analysis: od.Analysis,
    campaign: od.Campaign,
    config_name: str | None = None,
    config_id: int | None = None,
    split_2024_mc: bool = False,
    limit_dataset_files: int | None = None,
    sync_mode: bool = False,
) -> od.Config:
    # gather campaign data
    run = campaign.x.run
    year = campaign.x.year
    year2 = year % 100
    vnano = campaign.x.version

    # some validations
    assert run in {2, 3}
    assert year in {2016, 2017, 2018, 2022, 2023, 2024, 2025, 2026}

    # get all root processes
    procs = get_root_processes_from_campaign(campaign)

    # create a config by passing the campaign, so id and name will be identical
    cfg = od.Config(
        name=config_name,
        id=config_id,
        campaign=campaign,
        channels=[
            od.Channel(name="etau", id=1, label=r"$e\tau_{h}$"),
            od.Channel(name="mutau", id=2, label=r"$\mu\tau_{h}$"),
            od.Channel(name="tautau", id=3, label=r"$\tau_{h}\tau_{h}$"),
            od.Channel(name="ee", id=4, label=r"$ee$"),
            od.Channel(name="mumu", id=5, label=r"$\mu\mu$"),
            od.Channel(name="emu", id=6, label=r"$e\mu$"),
        ],
        aux={
            "sync": sync_mode,
        },
    )

    # the postfix coming with cmsdb refers to the centrally used postfix of the simulation campaign like EE or BPix,
    # but we also often use an adjusted postfix like preEE or postEE to reduce ambiguity; this postfix is already stored
    # in the campaign's tags coming with cmsdb, but still store them as an additional auxiliary field "full_postfix"
    full_postfix = ""
    if year == 2016:
        assert campaign.has_tag({"preVFP", "postVFP"}, mode=any)
        full_postfix = "preVFP" if campaign.has_tag("preVFP") else "postVFP"
    elif year == 2022:
        assert campaign.has_tag({"preEE", "postEE"}, mode=any)
        full_postfix = "preEE" if campaign.has_tag("preEE") else "postEE"
    elif year == 2023:
        assert campaign.has_tag({"preBPix", "postBPix"}, mode=any)
        full_postfix = "preBPix" if campaign.has_tag("preBPix") else "postBPix"
    campaign.x.full_postfix = full_postfix
    cfg.x.full_postfix = full_postfix

    ################################################################################################
    # helpers
    ################################################################################################

    # helper to enable processes / datasets only for a specific era
    def _match_era(
        *,
        run: int | set[int] | None = None,
        year: int | set[int] | None = None,
        postfix: str | set[int] | None = None,
        tag: str | set[str] | None = None,
        nano: int | set[int] | None = None,
        sync: bool = False,
    ) -> bool:
        return (
            (run is None or campaign.x.run in law.util.make_set(run)) and
            (year is None or campaign.x.year in law.util.make_set(year)) and
            (postfix is None or campaign.x.postfix in law.util.make_set(postfix)) and
            (tag is None or campaign.has_tag(tag, mode=any)) and
            (nano is None or campaign.x.version in law.util.make_set(nano)) and
            (sync is sync_mode)
        )

    def if_era(*, values: list[str | None] | None = None, **kwargs) -> list[str]:
        return list(filter(bool, values or [])) if _match_era(**kwargs) else []

    def if_not_era(*, values: list[str | None] | None = None, **kwargs) -> list[str]:
        return list(filter(bool, values or [])) if not _match_era(**kwargs) else []

    def apply_sub_procs(proc: od.Process, func: Callable[[od.Process], None]):
        for _proc, _, _ in proc.walk_processes(include_self=True):
            func(_proc)

    ################################################################################################
    # processes
    ################################################################################################

    # add custom processes
    procs.add(
        name="multiboson",
        id=7996,
        label="Multiboson",
        processes=[procs.n.vv, procs.n.vvv, procs.n.ttv, procs.n.ttvv],
    )

    procs.add(
        name="ewk",
        id=7997,
        label="EWK",
        processes=[procs.n.w_vbf, procs.n.z_vbf],
    )

    # TODO: need better labelling
    procs.add(
        name="others",
        id=7998,
        label="Others",
        processes=[procs.n.multiboson, procs.n.ewk],
    )

    cfg.x.hh_points = DotDict.wrap({
        "ggf_keys": ["kl"],
        "ggf": [
            # kl
            ("0",),
            ("1",),
            ("2p45",),
            ("5",),
        ],
        "vbf_keys": ["kv", "k2v", "kl"],
        "vbf": [
            # kv, k2v, kl
            ("1", "1", "1"),
            ("1", "0", "1"),
            ("1p74", "1p37", "14p4"),
            ("2p12", "3p87", "m5p96"),
            ("m0p012", "0p03", "10p2"),
            ("m0p758", "1p44", "m19p3"),
            ("m0p962", "0p959", "m1p43"),
            ("m1p21", "1p94", "m0p94"),
            ("m1p6", "2p72", "m1p36"),
            ("m1p83", "3p57", "m3p39"),
        ],
    })

    # processes we are interested in
    process_names = [
        "data",
        "tt",
        "dy",
        "st",
        "w_lnu",
        "multiboson",
        "ewk",
        "qcd",
        "h",
        "hh_ggf_hbb_htt",
        "hh_vbf_hbb_htt",
        "hh_ggf_hbb_hvv",
        "hh_vbf_hbb_hvv",
    ]
    for process_name in process_names:
        if process_name in procs:
            proc = procs.get(process_name)
        elif process_name == "qcd":
            # qcd is not part of procs since there is no dataset registered for it
            from cmsdb.processes.qcd import qcd
            proc = qcd
        else:
            # development switch in case processes are not _yet_ there
            continue

        # add tags to processes
        if re.match(r"^hh(|_.+)$", process_name):
            apply_sub_procs(proc, lambda subproc: subproc.add_tag({"signal", "nonresonant_signal"}))
        if re.match(r"^(graviton|radion)_hh(|_.+)$", process_name):
            apply_sub_procs(proc, lambda subproc: subproc.add_tag({"signal", "resonant_signal"}))
        if re.match(r"^tt(|_.+)$", process_name):
            apply_sub_procs(proc, lambda subproc: subproc.add_tag({"ttbar", "tt"}))
        if re.match(r"^dy(|_.+)$", process_name):
            apply_sub_procs(proc, lambda subproc: subproc.add_tag({"dy"}))
        if re.match(r"^w_lnu(|_.+)$", process_name):
            apply_sub_procs(proc, lambda subproc: subproc.add_tag({"w_lnu"}))

        # add the process
        cfg.add_process(proc)

    # configure colors, labels, etc
    from hbt.config.styles import stylize_processes
    stylize_processes(cfg)

    ################################################################################################
    # datasets
    ################################################################################################

    # add datasets we need to study
    dataset_names = [
        # hh ggf
        *law.util.flatten(
            law.util.brace_expand(f"hh_ggf_hbb_h{{tt,vv,vv2l2nu,vvqqlnu}}_kl{kl}_kt1_powheg")
            for kl, in cfg.x.hh_points.ggf
        ),

        # hh vbf
        *law.util.flatten(
            law.util.brace_expand(f"hh_vbf_hbb_h{{tt,vv,vv2l2nu,vvqqlnu}}_kv{kv}_k2v{k2v}_kl{kl}_madgraph")
            for kv, k2v, kl in cfg.x.hh_points.vbf
        ),

        # ttbar
        "tt_sl_powheg",
        "tt_dl_powheg",
        "tt_fh_powheg",

        # single top
        *if_not_era(year=[2024, 2025, 2026], values=[
            "st_tchannel_t_4f_powheg",
            "st_tchannel_tbar_4f_powheg",
        ]),
        # dedicated decay channels in 2024
        *if_era(year=[2024, 2025, 2026], values=[
            "st_tchannel_t_had_4f_powheg",
            "st_tchannel_t_lep_4f_powheg",
            "st_tchannel_tbar_had_4f_powheg",
            "st_tchannel_tbar_lep_4f_powheg",
        ]),
        "st_twchannel_t_sl_powheg",
        "st_twchannel_tbar_sl_powheg",
        "st_twchannel_t_dl_powheg",
        "st_twchannel_tbar_dl_powheg",
        "st_twchannel_t_fh_powheg",
        "st_twchannel_tbar_fh_powheg",
        "st_schannel_t_lep_4f_amcatnlo",
        "st_schannel_tbar_lep_4f_amcatnlo",

        # tt + v
        "ttw_wlnu_amcatnlo",
        "ttz_zqq_amcatnlo",
        "ttz_zll_m4to50_amcatnlo",
        "ttz_zll_m50toinf_amcatnlo",

        # tt + vv
        "ttww_madgraph",
        "ttwz_madgraph",
        "ttzz_madgraph",

        # dy, amcatnlo
        *if_not_era(year=[2024, 2025, 2026], values=[
            # "dy_m4to10_amcatnlo",  # affected by the pythia bug, no replacement
            "dy_m10to50_amcatnlo",
            "dy_m50toinf_amcatnlo",
            "dy_m50toinf_0j_amcatnlo",
            "dy_m50toinf_1j_amcatnlo",
            "dy_m50toinf_2j_amcatnlo",
            "dy_tautau_m50toinf_0j_amcatnlo",
            "dy_tautau_m50toinf_1j_amcatnlo",
            "dy_tautau_m50toinf_2j_amcatnlo",
            "dy_tautau_m50toinf_0j_filtered_amcatnlo",
            "dy_tautau_m50toinf_1j_filtered_amcatnlo",
            "dy_tautau_m50toinf_2j_filtered_amcatnlo",
        ]),
        *if_era(year=[2024, 2025, 2026], values=[
            "dy_ee_m50toinf_amcatnlo",
            "dy_ee_m50toinf_0j_amcatnlo",
            "dy_ee_m50toinf_1j_amcatnlo",
            "dy_ee_m50toinf_2j_amcatnlo",
            "dy_mumu_m50toinf_amcatnlo",
            "dy_mumu_m50toinf_0j_amcatnlo",
            "dy_mumu_m50toinf_1j_amcatnlo",
            "dy_mumu_m50toinf_2j_amcatnlo",
            "dy_tautau_m50toinf_amcatnlo",
            "dy_tautau_m50toinf_0j_amcatnlo",
            "dy_tautau_m50toinf_1j_amcatnlo",
            "dy_tautau_m50toinf_2j_amcatnlo",
            # TODO: 2024: additional tautau kin filtered samples not ready yet
            # https://cms-pdmv-prod.web.cern.ch/grasp/samples?dataset_query=*DYto2Tau*Fil-Tau*&campaign=RunIII2024Summer24*GS # noqa: E501
        ]),

        # dy, powheg
        # *if_era(year=2022, values=["dy_ee_m50toinf_powheg"]),  # 50toinf only available in 2022, requires stitching
        # "dy_ee_m10to50_powheg",
        # "dy_ee_m50to120_powheg",
        # "dy_ee_m120to200_powheg",
        # "dy_ee_m200to400_powheg",
        # "dy_ee_m400to800_powheg",
        # "dy_ee_m800to1500_powheg",
        # "dy_ee_m1500to2500_powheg",
        # "dy_ee_m2500to4000_powheg",
        # "dy_ee_m4000to6000_powheg",
        # "dy_ee_m6000toinf_powheg",
        # "dy_mumu_m10to50_powheg",
        # "dy_mumu_m50to120_powheg",
        # "dy_mumu_m120to200_powheg",
        # "dy_mumu_m200to400_powheg",
        # "dy_mumu_m400to800_powheg",
        # "dy_mumu_m800to1500_powheg",
        # "dy_mumu_m1500to2500_powheg",
        # "dy_mumu_m2500to4000_powheg",
        # "dy_mumu_m4000to6000_powheg",
        # "dy_mumu_m6000toinf_powheg",
        # "dy_tautau_m10to50_powheg",
        # "dy_tautau_m50to120_powheg",
        # "dy_tautau_m120to200_powheg",
        # "dy_tautau_m200to400_powheg",
        # "dy_tautau_m400to800_powheg",
        # "dy_tautau_m800to1500_powheg",
        # "dy_tautau_m1500to2500_powheg",
        # "dy_tautau_m2500to4000_powheg",
        # "dy_tautau_m4000to6000_powheg",
        # "dy_tautau_m6000toinf_powheg",

        # w + jets
        # inclusive samples might not be produced for 2024
        *if_not_era(year=[2024, 2025, 2026], values=[
            "w_lnu_amcatnlo",
            "w_lnu_0j_amcatnlo",
            "w_lnu_1j_amcatnlo",
            "w_lnu_2j_amcatnlo",
        ]),
        "w_lnu_1j_pt40to100_amcatnlo",
        "w_lnu_1j_pt100to200_amcatnlo",
        "w_lnu_1j_pt200to400_amcatnlo",
        "w_lnu_1j_pt400to600_amcatnlo",
        "w_lnu_1j_pt600toinf_amcatnlo",
        "w_lnu_2j_pt40to100_amcatnlo",
        "w_lnu_2j_pt100to200_amcatnlo",
        "w_lnu_2j_pt200to400_amcatnlo",
        "w_lnu_2j_pt400to600_amcatnlo",
        "w_lnu_2j_pt600toinf_amcatnlo",

        # z + jets (not DY but qq)
        # currently dropped since the yield after default selection is <0.1% of (e.g.) VV, which is already small
        # *if_not_era(year=[2024, 2025, 2026], values=[
        #     "z_qq_1j_pt100to200_amcatnlo",
        #     "z_qq_1j_pt200to400_amcatnlo",
        #     "z_qq_1j_pt400to600_amcatnlo",
        #     "z_qq_1j_pt600toinf_amcatnlo",
        #     "z_qq_2j_pt100to200_amcatnlo",
        #     "z_qq_2j_pt200to400_amcatnlo",
        #     "z_qq_2j_pt400to600_amcatnlo",
        #     "z_qq_2j_pt600toinf_amcatnlo",
        # ]),
        # *if_era(year=[2024, 2025, 2026], values=[
        #     "z_qq_pt100toinf_amcatnlo",
        # ]),

        # vbf w/z production
        "w_vbf_wlnu_madgraph",
        "z_vbf_zll_m50toinf_madgraph",

        # vv
        "zz_pythia",
        "wz_pythia",
        "ww_pythia",

        # vvv
        "www_4f_amcatnlo",
        "wwz_4f_amcatnlo",
        "wzz_amcatnlo",
        "zzz_amcatnlo",

        # single H
        "h_ggf_htt_powheg",
        "h_ggf_hbb_powheg",
        "h_vbf_htt_powheg",
        "h_vbf_hbb_powheg",
        "wmh_wlnu_hbb_powheg",
        "wph_wlnu_hbb_powheg",
        "wph_htt_powheg",
        "wmh_htt_powheg",
        "wph_wqq_hbb_powheg",
        "wmh_wqq_hbb_powheg",
        "zh_zll_hbb_powheg",
        "zh_zqq_hbb_powheg",
        "zh_htt_powheg",
        "zh_gg_zll_hbb_powheg",
        "zh_gg_zqq_hbb_powheg",
        "zh_gg_znunu_hbb_powheg",
        "tth_hbb_powheg",
        "tth_hnonbb_powheg",

        # data, 22pre
        *if_era(year=2022, tag="preEE", values=[
            f"data_{stream}_{period}" for stream in ["e", "mu", "tau"] for period in "cd"
        ]),
        # data, 22post
        *if_era(year=2022, tag="postEE", values=[
            f"data_{stream}_{period}" for stream in ["e", "mu", "tau"] for period in "efg"
        ]),
        # data, 23pre
        *if_era(year=2023, tag="preBPix", values=[
            f"data_{stream}_c{v}" for stream in ["e", "mu", "tau"] for v in "1234"
        ]),
        *if_era(year=2023, tag="preBPix", values=[
            f"data_{stream}_c{v}" for stream in ["parking_vbf"] for v in "34"
        ]),
        # data, 23post
        *if_era(year=2023, tag="postBPix", values=[
            f"data_{stream}_d{v}" for stream in ["e", "mu", "tau", "parking_vbf"] for v in "12"
        ]),
        # data, 24
        *if_era(year=2024, values=[
            f"data_{stream}_{period}" for stream in ["e", "mu", "tau", "parking_vbf", "parking_hh"] for period in "cdefghi"  # noqa: E501
        ]),
        # data, 25
        *if_era(year=2025, values=[
            f"data_{stream}_{period}" for stream in ["e", "mu", "tau", "parking_vbf", "parking_hh"] for period in "bcdefg"  # noqa: E501
        ]),
        # data, 26
        *if_era(year=2026, values=[
            f"data_{stream}_{period}" for stream in ["e", "mu", "tau", "parking_vbf", "parking_hh"] for period in "bcd"  # noqa: E501
        ]),
    ]
    for dataset_name in dataset_names:
        # skip when in sync mode and not exiting
        if sync_mode and not campaign.has_dataset(dataset_name):
            continue

        # add the dataset
        dataset = cfg.add_dataset(campaign.get_dataset(dataset_name))
        # add tags to datasets
        # real data
        if dataset.name.startswith("data_e_"):
            dataset.add_tag({"etau", "emu_from_e", "ee"})
        if dataset.name.startswith("data_mu_"):
            dataset.add_tag({"mutau", "emu_from_mu", "mumu"})
        if dataset.name.startswith("data_tau_"):
            dataset.add_tag({"tautau"})
        if dataset.name.startswith("data_parking_vbf_"):
            dataset.add_tag({"parking_vbf"})
        if dataset.name.startswith("data_parking_hh_"):
            dataset.add_tag({"parking_hh"})
        # tt
        if dataset.name.startswith("tt_"):
            dataset.add_tag({"has_top", "ttbar", "tt"})
        # st
        if dataset.name.startswith("st_"):
            dataset.add_tag({"has_top", "single_top", "st"})
        # dy
        if dataset.name.startswith("dy_"):
            dataset.add_tag("dy")
            if dataset.name.endswith("_madgraph"):
                dataset.add_tag("dy_madgraph")
            elif dataset.name.endswith("_amcatnlo"):
                dataset.add_tag("dy_amcatnlo")
            elif dataset.name.endswith("_powheg"):
                dataset.add_tag("dy_powheg")
            # check if tautau events should be dropped due to the pythia bug in 2022/23 (done in the default selector)
            # note: samples were updated, dropping tautau events no longer necessary
            # if year in {2022, 2023} and re.match(r"^dy_m50toinf_.+$", dataset.name):
            #     dataset.add_tag("dy_drop_tautau")
            # the following block assigns tags necessary for year-dependent stitiching
            is_dy_inclusive = False
            if year in {2022, 2023}:
                is_dy_inclusive = dataset.name == "dy_m50toinf_amcatnlo"
                # tags for advanced, lepton based stitching in amcatnlo with m50toinf
                if re.match(r"^dy(_.+)?_m50toinf(_.+)?_amcatnlo$", dataset.name):
                    has_taufiltered_datasets = "dy_tautau_m50toinf_0j_filtered_amcatnlo" in dataset_names
                    if not has_taufiltered_datasets:
                        dataset.add_tag("dy_lep_amcatnlo_2223")  # lepton channel stitching in the default selector
                    else:
                        dataset.add_tag("dy_lep_taufilter_amcatnlo_2223")  # same, but including tau filtering
            elif year >= 2024:
                is_dy_inclusive = re.match(r"^dy_(tautau|ee|mumu)_m50toinf_amcatnlo$", dataset.name)
                # tags for njet based stitching in amcatnlo
                if re.match(r"^dy_tautau_m50toinf_(\dj_)?amcatnlo$", dataset.name):
                    dataset.add_tag("dy_tautau_amcatnlo_24")  # njet based stitching in the default selector
                if re.match(r"^dy_ee_m50toinf_(\dj_)?amcatnlo$", dataset.name):
                    dataset.add_tag("dy_ee_amcatnlo_24")  # njet based stitching in the default selector
                if re.match(r"^dy_mumu_m50toinf_(\dj_)?amcatnlo$", dataset.name):
                    dataset.add_tag("dy_mumu_amcatnlo_24")  # njet based stitching in the default selector
            # mark all datasets that could be dropped if not stitching
            if not is_dy_inclusive:
                dataset.add_tag("dy_stitched")
            # bypass dy stitching for datasets that contain only a single leaf process
            if re.match(r"^dy_tautau_m50toinf_(0|1|2)j_filtered_amcatnlo$", dataset.name):
                dataset.add_tag("bypass_subprocess_stitching")
        # w_lnu
        if dataset.name.startswith("w_lnu_"):
            dataset.add_tag("w_lnu")
            # the following block assigns tags necessary for year-dependent stitiching
            if year in {2022, 2023}:
                dataset.add_tag("w_lnu_amcatnlo_2223")
                if re.match(r"^w_lnu_\dj_(pt.+_)?amcatnlo$", dataset.name):
                    dataset.add_tag("w_lnu_stitched")
            elif year >= 2024:
                # no stitching needed, cmsdb has cross sections defined for nj - pt binning processes
                # with BR information extracted from 2022pre
                pass
        # datasets that are allowed to contain some events with missing lhe infos
        # (known to happen for amcatnlo)
        if dataset.name.endswith("_amcatnlo") or re.match(r"^z_vbf_.*madgraph$", dataset.name):
            dataset.add_tag("partial_lhe_weights")
        # datasets that are known to have no lhe info at all
        if law.util.multi_match(dataset.name, [r"^(ww|wz|zz)_.*pythia$"]):
            dataset.add_tag("no_lhe_weights")
            dataset.remove_tag("partial_lhe_weights")
        # datasets with single boson processes
        if dataset.name.startswith(("dy_", "w_", "z_")):
            dataset.add_tag("has_single_boson")
        # single higgs
        if dataset.name.startswith(("h_", "wph_", "wmh_", "zh_")):
            dataset.add_tag("has_higgs")
        # ttH
        if dataset.name.startswith(("tth_",)):
            dataset.add_tag({"has_top", "has_higgs"})
        # HH, non-res
        if dataset.name.startswith("hh_"):
            dataset.add_tag({"signal", "nonresonant_signal", "has_higgs"})
            if (m := re.match(r"^hh_(ggf|vbf)_(hbb_htt|hbb_hvv).+$", dataset.name)):
                dataset.add_tag(m.group(1))  # ggf/vbf
                dataset.add_tag("bbtt" if m.group(2) == "hbb_htt" else "bbvv")  # bbtt/bbvv
        # HH, res
        if dataset.name.startswith(("graviton_hh_", "radion_hh_")):
            dataset.add_tag({"signal", "resonant_signal", "has_higgs"})
            if dataset.name.startswith(("graviton_hh_ggf_", "radion_hh_ggf")):
                dataset.add_tag("ggf")
            elif dataset.name.startswith(("graviton_hh_vbf_", "radion_hh_vbf")):
                dataset.add_tag("vbf")

        # bad ecalBadCalibFilter MET filter in 2022 data
        # https://twiki.cern.ch/twiki/bin/view/CMS/MissingETOptionalFiltersRun2?rev=172#ECal_BadCalibration_Filter_Flag
        # https://cms-talk.web.cern.ch/t/noise-met-filters-in-run-3/63346/5
        if year == 2022 and dataset.is_data and dataset.x.era in {"F", "G"}:
            dataset.add_tag("needs_custom_ecalBadCalibFilter")

        # electron veto due to noisy EB channel in a single fill, see
        # https://twiki.cern.ch/twiki/bin/viewauth/CMS/PdmVRun3Analysis?rev=185#From_ECAL_and_EGM
        if year == 2022 and dataset.is_data and dataset.x.era == "G":
            dataset.add_tag("needs_eb_noise_electron_veto")

        # apply an optional limit on the number of files
        if limit_dataset_files:
            if isinstance(limit_dataset_files, dict):
                # keys are dataset tags, "default" applies to all other datasets
                n_max = next(
                    (n for tag, n in limit_dataset_files.items() if tag != "default" and dataset.has_tag(tag)),
                    limit_dataset_files["default"],
                )
            else:
                n_max = limit_dataset_files
            for info in dataset.info.values():
                info.n_files = min(info.n_files, n_max)

        # apply synchronization settings
        if sync_mode:
            # only first file per
            for info in dataset.info.values():
                info.n_files = 1

        # group datasets together for btag WP efficiency calculation in 2024
        if year >= 2024:
            cfg.x.btag_wp_eff_groups = [
                ["hh_*", "tt_*", "st_*", "ttw_*", "ttz_*", "ttww_*", "ttwz_*", "ttzz_*"],
                ["dy_*"],
                ["w_*", "z_*", "zz_*", "wz_*", "ww_*", "www_*", "wwz_*", "wzz_*", "zzz_*"],
                ["h_*", "wmh_*", "wph_*", "zh_*", "tth_*"],
            ]

            group_matched = False
            for i, dataset_pattern in enumerate(cfg.x.btag_wp_eff_groups):
                if law.util.multi_match(dataset.name, dataset_pattern):
                    if group_matched:
                        raise ValueError(
                            f"dataset '{dataset.name}' already has a btag WP group assigned! Cannot assign it to more "
                            "than one group",
                        )
                    group_matched = True
                    dataset.add_tag(f"btag_wp_eff_group_{i}")
            if not group_matched and dataset.is_mc:
                raise ValueError(f"no btag_wp_eff_group_* assigned to dataset '{dataset.name}'")
            if group_matched and dataset.is_data:
                raise ValueError(f"must not assign btag_wp_eff_group_* to dataset '{dataset.name}'")

    # verify that the root process of each dataset is part of any of the registered processes
    if not sync_mode:
        verify_config_processes(cfg, warn=True)

    ################################################################################################
    # task defaults and groups
    ################################################################################################

    # default objects
    cfg.x.default_calibrator = "default"
    cfg.x.default_selector = "default"
    cfg.x.default_reducer = "default"
    cfg.x.default_producer = "default"
    cfg.x.default_ml_model = None
    cfg.x.default_inference_model = "default_no_shifts"
    cfg.x.default_categories = ("all",)
    cfg.x.default_variables = ("jet1_pt",)
    cfg.x.default_hist_producer = "default"

    # groups
    cfg.x.producer_groups = {
        "dnns": ["run3_dnn_moe", "reg_dnn_moe", "vbf_dnn_moe"],
        "kinfits": ["h_kinfit", "h_kinfit_bb", "h_kinfit_ll", "h_kinfit_llvis", "h_kinfit_vis"],
    }

    # process groups for conveniently looping over certain processes
    # (used in wrapper_factory and during plotting)
    cfg.x.process_groups = {
        "signals": (signals_sm := [
            "hh_ggf_hbb_htt_kl1_kt1",
            "hh_vbf_hbb_htt_kv1_k2v1_kl1",
        ]),
        "signals_ggf": [
            f"hh_ggf_hbb_htt_kl{kl}_kt1"
            for kl, in cfg.x.hh_points.ggf
        ],
        "signals_bbvv": [
            "hh_ggf_hbb_hvv_kl1_kt1",
            "hh_vbf_hbb_hvv_kv1_k2v1_kl1",
        ],
        "signals_bbvv_ggf": [
            f"hh_ggf_hbb_hvv_kl{kl}_kt1"
            for kl, in cfg.x.hh_points.ggf
        ],
        "backgrounds": (backgrounds := [
            "tt",
            "dy",
            "w_lnu",
            "st",
            "multiboson",
            "ewk",
            "h",
            "qcd",
        ]),
        "backgrounds_dylep": (backgrounds_dylep := [
            "tt",
            "dy_ee",
            "dy_mumu",
            "dy_tautau",
            "w_lnu",
            "st",
            "multiboson",
            "ewk",
            "h",
            "qcd",
        ]),
        "sm_ggf": (sm_ggf_group := ["hh_ggf_hbb_htt_kl1_kt1", *backgrounds]),
        "sm_ggf_data": ["data", sm_ggf_group],
        "sm": (sm_group := [*signals_sm, *backgrounds]),
        "sm_data": ["data", *sm_group],
        "sm_dylep": (sm_dylep_group := [*signals_sm, *backgrounds_dylep]),
        "sm_dylep_data": ["data", *sm_dylep_group],
        "bkg_data": ["data"] + backgrounds,
    }
    cfg.x.default_process_group = "sm_data"

    # define inclusive datasets for the stitched process identification with corresponding leaf processes
    if run == 3 and not sync_mode:
        # drell-yan, amcatnlo, using fully inclusive dataset
        if year in {2022, 2023} and "dy_m50toinf_amcatnlo" in cfg.datasets:
            def expand_lep(names: str | Sequence[str], taufilter: bool = False) -> list[od.Process]:
                names = law.util.make_list(names)
                leps = ["ee", "mumu", *([] if taufilter else ["tautau"])]
                # add plain processes
                procs = [cfg.get_process(f"dy_{ll}_{n}") for ll in leps for n in names]
                # add filtered/non-filtered processes for tautau
                if taufilter:
                    flags = ["filtered", "nonfiltered"]
                    procs += [cfg.get_process(f"dy_tautau_{n}_{f}") for n in names for f in flags]
                return procs
            cfg.x.dy_lep_amcatnlo_2223_stitching = {
                "m50toinf": {
                    "inclusive_dataset": cfg.datasets.n.dy_m50toinf_amcatnlo,
                    "leaf_processes": [
                        # there are tautau datasets with 0-2 jets, so expand those to all lepton channels
                        *expand_lep(["m50toinf_0j", "m50toinf_1j", "m50toinf_2j"]),
                        # add ge3j for edge cases
                        cfg.get_process("dy_m50toinf_ge3j"),
                    ],
                },
            }
            expand_lep_taufilter = functools.partial(expand_lep, taufilter=True)
            cfg.x.dy_lep_taufilter_amcatnlo_2223_stitching = {
                "m50toinf": {
                    "inclusive_dataset": cfg.datasets.n.dy_m50toinf_amcatnlo,
                    "leaf_processes": [
                        # there are tautau datasets with 0-2 jets, so expand those to all lepton channels and filters
                        *expand_lep_taufilter(["m50toinf_0j", "m50toinf_1j", "m50toinf_2j"]),
                        # add ge3j for edge cases
                        cfg.get_process("dy_m50toinf_ge3j"),
                    ],
                },
            }

        # drell-yan, amcatnlo, for lepton-based inclusive datasets in 2024
        if year == 2024:
            for ll in ["ee", "mumu", "tautau"]:
                if f"dy_{ll}_m50toinf_amcatnlo" in cfg.datasets:
                    cfg.set_aux(f"dy_{ll}_amcatnlo_24_stitching", {
                        "m50toinf": {
                            "inclusive_dataset": cfg.get_dataset(f"dy_{ll}_m50toinf_amcatnlo"),
                            "leaf_processes": [
                                # the following processes cover the full njet phasespace
                                cfg.get_process(f"dy_{ll}_m50toinf_0j"),
                                cfg.get_process(f"dy_{ll}_m50toinf_1j"),
                                cfg.get_process(f"dy_{ll}_m50toinf_2j"),
                                cfg.get_process(f"dy_{ll}_m50toinf_ge3j"),
                            ],
                        },
                    })

        # w + jets
        # TODO: 2024: w+jets stitching not needed? do we have all datasets?
        if year in {2022, 2023}:
            if "w_lnu_amcatnlo" in cfg.datasets:
                cfg.x.w_lnu_amcatnlo_2223_stitching = {
                    "incl": {
                        "inclusive_dataset": cfg.datasets.n.w_lnu_amcatnlo,
                        "leaf_processes": [
                            # the following processes cover the full njet and pt phasespace
                            cfg.get_process("w_lnu_0j"),
                            *(
                                cfg.get_process(f"w_lnu_{nj}j_pt{pt}")
                                for nj in [1, 2]
                                for pt in ["0to40", "40to100", "100to200", "200to400", "400to600", "600toinf"]
                            ),
                            cfg.get_process("w_lnu_ge3j"),
                        ],
                    },
                }

        # bbvv
        vv_decays = ["qqlnu", "2l2nu", "4q", "2q2nu", "4nu", "4l", "2l2q"]
        cfg.x.bbvv_stitching = {
            f"ggf_kl{kl}": {
                "inclusive_dataset": cfg.get_dataset(f"hh_ggf_hbb_hvv_kl{kl}_kt1_powheg"),
                "leaf_processes": [
                    cfg.get_process(f"hh_ggf_hbb_hvv{vv}_kl{kl}_kt1")
                    for vv in vv_decays
                ],
            }
            for kl, in cfg.x.hh_points.ggf
        } | {
            f"vbf_kv{kv}_k2v{k2v}_kl{kl}": {
                "inclusive_dataset": cfg.get_dataset(f"hh_vbf_hbb_hvv_kv{kv}_k2v{k2v}_kl{kl}_madgraph"),
                "leaf_processes": [
                    cfg.get_process(f"hh_vbf_hbb_hvv{vv}_kv{kv}_k2v{k2v}_kl{kl}")
                    for vv in vv_decays
                ],
            }
            for kv, k2v, kl in cfg.x.hh_points.vbf
        }

    # dataset groups for conveniently looping over certain datasets
    # (used in wrapper_factory and during plotting)
    cfg.x.dataset_groups = {
        "data": (data_group := [dataset.name for dataset in cfg.datasets if dataset.is_data]),
        "backgrounds": (backgrounds := [
            # ! this "mindlessly" includes all non-signal MC datasets from above
            dataset.name for dataset in cfg.datasets
            if dataset.is_mc and not dataset.has_tag("signal")
        ]),
        "backgrounds_unstitched": (backgrounds_unstitched := [
            dataset.name for dataset in cfg.datasets
            if (
                dataset.is_mc and
                not dataset.has_tag("signal") and
                not dataset.has_tag({"dy_stitched", "w_lnu_stitched"}, mode=any)
            )
        ]),
        "sm_ggf": (sm_ggf_group := ["hh_ggf_hbb_htt_kl1_kt1_powheg", *backgrounds]),
        "sm": (sm_group := [
            "hh_ggf_hbb_htt_kl1_kt1_powheg",
            "hh_vbf_hbb_htt_kv1_k2v1_kl1_*madgraph",
            *backgrounds,
        ]),
        "sm_unstitched": (sm_group_unstitched := [
            "hh_ggf_hbb_htt_kl1_kt1_powheg",
            "hh_vbf_hbb_htt_kv1_k2v1_kl1_*madgraph",
            *backgrounds_unstitched,
        ]),
        "sm_ggf_data": sm_ggf_group + data_group,
        "sm_data": sm_group + data_group,
        "sm_data_unstitched": sm_group_unstitched + data_group,
        "bkg_data": backgrounds + data_group,
        "bkg_data_unstitched": backgrounds_unstitched + data_group,
        "bkg_data_dy": backgrounds + [
            dataset.name for dataset in cfg.datasets
            if dataset.is_data and re.match(r"^data_(e|mu)_.+$", dataset.name)
        ],
        "dy": [dataset.name for dataset in cfg.datasets if dataset.has_tag("dy")],
        "w_lnu": [dataset.name for dataset in cfg.datasets if dataset.has_tag("w_lnu")],
        "ggf_dnn": [
            dataset.name for dataset in cfg.datasets
            if re.match(r"^(hh_ggf_hbb_htt_.+|tt_(sl|dl|fh)_powheg|dy(_tautau)?_m50toinf_.*amcatnlo)$", dataset.name)
        ],
    }

    # category groups for conveniently looping over certain categories
    # (used during plotting)
    cfg.x.category_groups = {
        "dy_sf": [r"{ee,mumu}__dyc__ge2j__ge0b__os"],
        # standard cclub categories
        "cc": [r"{e,mu,tau}tau__{res1b,res2b,vbf,boosted}_cc__os__iso"],
        # cclub categories with vbf category removed and events included in res categories
        "cc_novbf": [r"{e,mu,tau}tau__{res1b_inclvbf,res2b_inclvbf,boosted}_cc__os__iso"],
    }

    # variable groups for conveniently looping over certain variables
    # (used during plotting)
    cfg.x.variable_groups = {
        "hh": (hh := [f"hh_{var}" for var in ["energy", "mass", "pt", "eta", "phi", "dr"]]),
        "dilep": (dilep := [f"dilep_{var}" for var in ["energy", "mass", "pt", "eta", "phi", "dr"]]),
        "dijet": (dijet := [f"dijet_{var}" for var in ["energy", "mass", "pt", "eta", "phi", "dr"]]),
        "default": [
            *dijet, *dilep, *hh,
            "mu1_pt", "mu1_eta", "mu1_phi", "mu2_pt", "mu2_eta", "mu2_phi",
            "e1_pt", "e1_eta", "e1_phi", "e2_pt", "e2_eta", "e2_phi",
            "tau1_pt", "tau1_eta", "tau1_phi", "tau2_pt", "tau2_eta", "tau2_phi",
        ],
        "dy_sf": ["dilep_vis_pt", "njets", "nbjets_upart_overflow" if year == 2024 else "nbjets_pnet_overflow"],
    }

    # shift groups for conveniently looping over certain shifts
    # (used during plotting)
    cfg.x.shift_groups = {}

    # selector step groups for conveniently looping over certain steps
    # (used in cutflow tasks)
    cfg.x.selector_step_groups = {
        "all": [],
        "none": ["bad", "mc_filter", "json"],
        "default": ["bad", "mc_filter", "json", "trigger", "met_filter", "jet_veto_map", "lepton", "jet2"],
        "no_jet": ["bad", "mc_filter", "json", "trigger", "met_filter", "jet_veto_map", "lepton"],
    }
    cfg.x.default_selector_steps = "all"

    # plotting overwrites
    from hbt.config.styles import setup_plot_styles
    setup_plot_styles(cfg)

    ################################################################################################
    # luminosity and normalization
    ################################################################################################

    # lumi values in 1/pb (= 1000/fb)
    # https://twiki.cern.ch/twiki/bin/view/CMS/LumiRecommendationsRun3?rev=36
    # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis
    # difference pre-post VFP: https://cds.cern.ch/record/2854610/files/DP2023_006.pdf
    # Lumis for Run3 within the Twiki are outdated as stated here:
    # https://cms-talk.web.cern.ch/t/luminosity-in-run2023c/116859/2
    # Run3 Lumis can be calculated with brilcalc tool https://twiki.cern.ch/twiki/bin/view/CMS/BrilcalcQuickStart?rev=15
    # CClub computed this already: https://gitlab.cern.ch/cclubbtautau/AnalysisCore/-/issues/49
    if year == 2016 and campaign.has_tag("preVFP"):
        cfg.x.luminosity = Number(19_500, {
            "lumi_13TeV_2016": 0.01j,
            "lumi_13TeV_correlated": 0.006j,
        })
    elif year == 2016 and campaign.has_tag("postVFP"):
        cfg.x.luminosity = Number(16_800, {
            "lumi_13TeV_2016": 0.01j,
            "lumi_13TeV_correlated": 0.006j,
        })
    elif year == 2017:
        cfg.x.luminosity = Number(41_480, {
            "lumi_13TeV_2017": 0.02j,
            "lumi_13TeV_1718": 0.006j,
            "lumi_13TeV_correlated": 0.009j,
        })
    elif year == 2018:
        cfg.x.luminosity = Number(59_830, {
            "lumi_13TeV_2017": 0.015j,
            "lumi_13TeV_1718": 0.002j,
            "lumi_13TeV_correlated": 0.02j,
        })
    elif year == 2022 and campaign.has_tag("preEE"):
        cfg.x.luminosity = Number(7_980.4541, {
            "lumi_13p6TeV_2022": 0.014j,
            "lumi_13p6TeV_22_23_24": 0.0138j,
        })
    elif year == 2022 and campaign.has_tag("postEE"):
        cfg.x.luminosity = Number(26_671.6097, {
            "lumi_13p6TeV_2022": 0.014j,
            "lumi_13p6TeV_22_23_24": 0.0138j,
        })
    elif year == 2023 and campaign.has_tag("preBPix"):
        cfg.x.luminosity = Number(18_062.6591, {
            "lumi_13p6TeV_2023": 0.013j,
            "lumi_13p6TeV_22_23_24": 0.0017j,
            "lumi_13p6TeV_23_24": 0.0127j,
        })
    elif year == 2023 and campaign.has_tag("postBPix"):
        cfg.x.luminosity = Number(9_693.1301, {
            "lumi_13p6TeV_2023": 0.013j,
            "lumi_13p6TeV_22_23_24": 0.0017j,
            "lumi_13p6TeV_23_24": 0.0127j,
        })
    elif year == 2024:
        cfg.x.luminosity = Number(109_948.177486, {
            "lumi_13p6TeV_2024": 0.016j,
            "lumi_13p6TeV_22_23_24": 0.0020j,
            "lumi_13p6TeV_23_24": 0.0068j,
            "lumi_13p6TeV_24": 0.0144j,
        })
    # TODO:put uncertainty placeholder for 25/26
    elif year == 2025:
        # https://twiki.cern.ch/twiki/bin/viewauth/CMS/PdmVRun3Analysis#2025_Era_definition
        cfg.x.luminosity = Number(110_640.0, {
            "lumi_13p6TeV_2025": 0.05j,
        })
    elif year == 2026:
        cfg.x.luminosity = Number(28_060.0, {
            "lumi_13p6TeV_2026": 0.05j,
        })
    else:
        assert False

    # minimum bias cross section in mb (milli) for creating PU weights, values from
    # https://twiki.cern.ch/twiki/bin/view/CMS/PileupJSONFileforData?rev=52#Recommended_cross_section
    cfg.x.minbias_xs = Number(69.2, 0.046j)

    ################################################################################################
    # b tagging
    ################################################################################################

    # b-tag working points
    btag_key = f"{year}{campaign.x.postfix}"
    if run == 2:
        # https://twiki.cern.ch/twiki/bin/view/CMS/BtagRecommendation106XUL16preVFP?rev=6
        # https://twiki.cern.ch/twiki/bin/view/CMS/BtagRecommendation106XUL16postVFP?rev=8
        # https://twiki.cern.ch/twiki/bin/view/CMS/BtagRecommendation106XUL17?rev=15
        # https://twiki.cern.ch/twiki/bin/view/CMS/BtagRecommendation106XUL18?rev=18
        cfg.x.btag_working_points = DotDict.wrap({
            "deepjet": {
                "loose": {"2016APV": 0.0508, "2016": 0.0480, "2017": 0.0532, "2018": 0.0490}[btag_key],
                "medium": {"2016APV": 0.2598, "2016": 0.2489, "2017": 0.3040, "2018": 0.2783}[btag_key],
                "tight": {"2016APV": 0.6502, "2016": 0.6377, "2017": 0.7476, "2018": 0.7100}[btag_key],
            },
            "deepcsv": {
                "loose": {"2016APV": 0.2027, "2016": 0.1918, "2017": 0.1355, "2018": 0.1208}[btag_key],
                "medium": {"2016APV": 0.6001, "2016": 0.5847, "2017": 0.4506, "2018": 0.4168}[btag_key],
                "tight": {"2016APV": 0.8819, "2016": 0.8767, "2017": 0.7738, "2018": 0.7665}[btag_key],
            },
            # https://cms.cern.ch/iCMS/jsp/db_notes/noteInfo.jsp?cmsnoteid=CMS%20AN-2021/005 chapter 4.5 in v12
            "particleNetMD": {
                "hp": {"2016APV": 0.9883, "2016": 0.9883, "2017": 0.9870, "2018": 0.9880}[btag_key],
                "mp": {"2016APV": 0.9737, "2016": 0.9735, "2017": 0.9714, "2018": 0.9734}[btag_key],
                "lp": {"2016APV": 0.9088, "2016": 0.9137, "2017": 0.9105, "2018": 0.9172}[btag_key],
            },
        })

        # btag columns and working point values for easy use throughout the code
        cfg.x.btag_deepjet = DotDict(
            btv_name="DeepFlav",
            jet_column="btagDeepFlavB",
            wp=cfg.x.btag_working_points.deepjet.medium,
            weight_column="normalized_njet_btag_weight_deepjet",
        )
        cfg.x.btag_default = cfg.x.btag_default
    elif run == 3:
        # https://btv-wiki.docs.cern.ch/ScaleFactors/Run3_2022EE_Summer22NanoAODv12/
        # https://btv-wiki.docs.cern.ch/ScaleFactors/Run3_2022EE_Summer22EENanoAODv12/
        # https://btv-wiki.docs.cern.ch/ScaleFactors/Run3_2023_Summer23NanoAODv12/
        # https://btv-wiki.docs.cern.ch/ScaleFactors/Run3_2023BPix_Summer23BPixNanoAODv12/
        # NanoV15 use the same WP for full run3 for UParT
        btag_key = "2024" if year in {2024, 2025, 2026} else str(btag_key)
        cfg.x.btag_working_points = DotDict.wrap({
            "deepjet": {
                "loose": {"2022": 0.0583, "2022EE": 0.0614, "2023": 0.0479, "2023BPix": 0.048, "2024": None}[btag_key],
                "medium": {"2022": 0.3086, "2022EE": 0.3196, "2023": 0.2431, "2023BPix": 0.2435, "2024": None}[btag_key],
                "tight": {"2022": 0.7183, "2022EE": 0.73, "2023": 0.6553, "2023BPix": 0.6563, "2024": None}[btag_key],
                "xtight": {"2022": 0.8111, "2022EE": 0.8184, "2023": 0.7667, "2023BPix": 0.7671, "2024": None}[btag_key],
                "xxtight": {"2022": 0.9512, "2022EE": 0.9542, "2023": 0.9459, "2023BPix": 0.9483, "2024": None}[btag_key],  # noqa: E501
            },
            "particleNet": {
                "loose": {"2022": 0.047, "2022EE": 0.0499, "2023": 0.0358, "2023BPix": 0.0359, "2024": None}[btag_key],
                "medium": {"2022": 0.245, "2022EE": 0.2605, "2023": 0.1917, "2023BPix": 0.1919, "2024": None}[btag_key],  # noqa: E501
                "tight": {"2022": 0.6734, "2022EE": 0.6915, "2023": 0.6172, "2023BPix": 0.6133, "2024": None}[btag_key],  # noqa: E501
                "xtight": {"2022": 0.7862, "2022EE": 0.8033, "2023": 0.7515, "2023BPix": 0.7544, "2024": None}[btag_key],  # noqa: E501
                "xxtight": {"2022": 0.961, "2022EE": 0.9664, "2023": 0.9659, "2023BPix": 0.9688, "2024": None}[btag_key],  # noqa: E501
            },
            # 2024 wps can be taken from "UParTAK4_wp_values" correction set in BTV correctionlib file
            # NanoV15 use the same WP for full run3
            "upart": {
                "loose": {"2022": None, "2022EE": None, "2023": None, "2023BPix": None, "2024": 0.0246}[btag_key],
                "medium": {"2022": None, "2022EE": None, "2023": None, "2023BPix": None, "2024": 0.1272}[btag_key],
                "tight": {"2022": None, "2022EE": None, "2023": None, "2023BPix": None, "2024": 0.4648}[btag_key],
                "xtight": {"2022": None, "2022EE": None, "2023": None, "2023BPix": None, "2024": 0.6298}[btag_key],
                "xxtight": {"2022": None, "2022EE": None, "2023": None, "2023BPix": None, "2024": 0.9739}[btag_key],
            },
            # https://cms.cern.ch/iCMS/jsp/db_notes/noteInfo.jsp?cmsnoteid=CMS%20AN-2021/005 chapter 4.5 in v12
            # performance studies for run 3 available and show improvements:
            # https://cds.cern.ch/record/2904691/files/DP2024_055.pdf
            # TODO: fallback to run2, due to missing wp values
            "particleNetMD": {
                "hp": {"2022": 0.9883, "2022EE": 0.9883, "2023": 0.9870, "2023BPix": 0.9880, "2024": 0.9880}[btag_key],
                "mp": {"2022": 0.9737, "2022EE": 0.9735, "2023": 0.9714, "2023BPix": 0.9734, "2024": 0.9734}[btag_key],
                "lp": {"2022": 0.9088, "2022EE": 0.9137, "2023": 0.9105, "2023BPix": 0.9172, "2024": 0.9172}[btag_key],
            },
        })

        # btag columns and working point values for easy use throughout the code
        cfg.x.btag_deepjet = DotDict(
            btv_name="DeepFlav",
            jet_column="btagDeepFlavB",
            wp=cfg.x.btag_working_points.deepjet.medium,
            weight_column="normalized_njet_btag_weight_deepjet",
        )
        cfg.x.btag_pnet = DotDict(
            btv_name="PNet",
            jet_column="btagPNetB",
            wp=cfg.x.btag_working_points.particleNet.medium,
            weight_column="normalized_njet_btag_weight_pnet",
        )
        cfg.x.btag_upart = DotDict(
            btv_name="UParT",
            jet_column="btagUParTAK4B",
            wp=cfg.x.btag_working_points.upart.medium,
            weight_column="btag_weight",  # no need for normalization in wp based method
        )
        cfg.x.btag_default = cfg.x.btag_upart if year >= 2024 else cfg.x.btag_pnet
    else:
        assert False

    # JEC uncertainty sources propagated to btag scale factors
    # (names derived from contents in BTV correctionlib file)
    cfg.x.btag_sf_jec_sources = [
        "",  # same as "Total"
        "Absolute",
        "AbsoluteMPFBias",
        "AbsoluteScale",
        "AbsoluteStat",
        f"Absolute_{year}",
        "BBEC1",
        f"BBEC1_{year}",
        "EC2",
        f"EC2_{year}",
        "FlavorQCD",
        "Fragmentation",
        "HF",
        f"HF_{year}",
        "PileUpDataMC",
        "PileUpPtBB",
        "PileUpPtEC1",
        "PileUpPtEC2",
        "PileUpPtHF",
        "PileUpPtRef",
        "RelativeBal",
        "RelativeFSR",
        "RelativeJEREC1",
        "RelativeJEREC2",
        "RelativeJERHF",
        "RelativePtBB",
        "RelativePtEC1",
        "RelativePtEC2",
        "RelativePtHF",
        "RelativeSample",
        f"RelativeSample_{year}",
        "RelativeStatEC",
        "RelativeStatFSR",
        "RelativeStatHF",
        "SinglePionECAL",
        "SinglePionHCAL",
        "TimePtEta",
    ]

    from columnflow.production.cms.btag import BTagSFConfig
    cfg.x.btag_sf_deepjet = BTagSFConfig(
        correction_set="deepJet_shape",
        jec_sources=cfg.x.btag_sf_jec_sources,
        discriminator=cfg.x.btag_deepjet.jet_column,
    )
    if run == 3:
        if year < 2024:
            cfg.x.btag_sf_pnet = BTagSFConfig(
                correction_set="particleNet_shape",
                jec_sources=cfg.x.btag_sf_jec_sources,
                discriminator=cfg.x.btag_default.jet_column,
            )
        else:
            from columnflow.selection.cms.btag import BTagWPCountConfig
            cfg.x.btag_wp_count_config = BTagWPCountConfig(
                jet_name="Jet",
                btag_column=cfg.x.btag_default.jet_column,
                btag_wps=cfg.x.btag_working_points.upart.copy(),
                pt_edges=(0, 20, 30, 50, 70, 100, 140, 200, 300, 600, 10_000),
                abs_eta_edges=(0.0, 1.0, 1.5, 2.0, 5.0),
            )

            from columnflow.production.cms.btag import BTagWPSFConfig

            def dataset_groups(dataset_inst: od.Dataset) -> list[od.Dataset]:
                # check which group the dataset belongs to
                for group_index in range(len(cfg.x.btag_wp_eff_groups)):
                    group_tag = f"btag_wp_eff_group_{group_index}"
                    if dataset_inst.has_tag(group_tag):
                        return [
                            _dataset_inst
                            for _dataset_inst in cfg.datasets
                            if _dataset_inst.has_tag(group_tag)
                        ]
                raise NotImplementedError(f"btag WP efficiency group not implemented for dataset {dataset_inst.name}")

            # fixed WP method with separate heavy (comb) and light corrections from the official BTV file
            # (see https://btv-wiki.docs.cern.ch/PerformanceCalibration/fixedWPSFRecommendations)
            cfg.x.btag_wp_sf_config = BTagWPSFConfig(
                jet_name="Jet",
                btag_column=cfg.x.btag_default.jet_column,
                correction_set="UParTAK4_comb",
                correction_set_light="UParTAK4_light",
                wp_values_correction_set="UParTAK4_wp_values",
                weight_name=cfg.x.btag_default.weight_column,
                # heavy and light variations are varied independently, the other flavor stays at central
                # (column postfix -> (heavy systematic, light systematic))
                systs_hl={
                    f"{unc}_{direction}": (
                        f"{direction}_{kind}" if flav == "hf" else "central",
                        f"{direction}_{kind}" if flav == "lf" else "central",
                    )
                    for unc, flav, kind in [
                        ("hf_corr", "hf", "correlated"),
                        ("hf_uncorr", "hf", "uncorrelated"),
                        ("lf_corr", "lf", "correlated"),
                        ("lf_uncorr", "lf", "uncorrelated"),
                    ]
                    for direction in ["up", "down"]
                },
                btag_wps={
                    name: value for name, value in cfg.x.btag_working_points.upart.items()
                    if name != "xxtight"
                },
                dataset_groups=dataset_groups,
                # merge pt and eta bins w.r.t. btag_wp_count_config
                # (dropped pt 600 and eta 2.0)
                pt_edges=(0, 20, 30, 50, 70, 100, 140, 200, 300, 10_000),
                abs_eta_edges=(0.0, 1.0, 1.5, 5.0),
                # also merge xxtight with xtight
                wp_merging={
                    "xtight": ["xtight", "xxtight"],
                },
            )

    ################################################################################################
    # met settings
    ################################################################################################

    if run == 2:
        cfg.x.met_name = "MET"
        cfg.x.raw_met_name = "RawMET"

        # met phi correction config
        from columnflow.calibration.cms.met import METPhiConfigRun2
        cfg.x.met_phi_correction = METPhiConfigRun2(
            met_name=cfg.x.met_name,
            correction_set_template="{variable}_metphicorr_pfmet_{data_source}",
            keep_uncorrected=True,
        )
    elif run == 3:
        cfg.x.met_name = "PuppiMET"
        cfg.x.raw_met_name = "RawPuppiMET"

        # met phi correction config
        from columnflow.calibration.cms.met import METPhiConfig
        cfg.x.met_phi_correction = METPhiConfig(
            met_name=cfg.x.met_name,
            met_type=cfg.x.met_name,
            correction_set="met_xy_corrections",
            keep_uncorrected=True,
            pt_phi_variations={
                "stat_xdn": "metphi_statx_down",
                "stat_xup": "metphi_statx_up",
                "stat_ydn": "metphi_staty_down",
                "stat_yup": "metphi_staty_up",
            },
            variations={
                "pu_dn": "minbias_xs_down",
                "pu_up": "minbias_xs_up",
            },
        )
    else:
        assert False

    ################################################################################################
    # jet settings
    # TODO: keep a single table somewhere that configures all settings: btag correlation, year
    #       dependence, usage in calibrator, etc
    ################################################################################################

    from columnflow.calibration.cms.jets import JECConfig, BJECConfig, JERConfig

    # bjec toggle
    cfg.x.use_bjec = run == 3
    # common jec/jer settings configuration
    if run == 2:
        # https://cms-jerc.web.cern.ch/Recommendations/#run-2
        # https://twiki.cern.ch/twiki/bin/view/CMS/JECDataMC?rev=204
        # https://twiki.cern.ch/twiki/bin/view/CMS/JetResolution?rev=109
        jec_campaign = f"Summer19UL{year2}{campaign.x.postfix}"
        jec_version = {2016: "V7", 2017: "V5", 2018: "V5"}[year]
        jer_campaign = f"Summer{'20' if year == 2016 else '19'}UL{year2}{campaign.x.postfix}"
        jer_version = "JR" + {2016: "V3", 2017: "V2", 2018: "V2"}[year]
        jet_type = "AK4PFchs"
    elif run == 3:
        # https://cms-jerc.web.cern.ch/Recommendations/#2022
        jerc_postfix = {
            (2022, ""): "_22Sep2023",
            (2022, "EE"): "_22Sep2023",
            (2023, ""): "Prompt23",
            (2023, "BPix"): "Prompt23",
            (2024, ""): "Prompt24",
            (2025, ""): "Prompt25",
        }[(year, campaign.x.postfix)]
        jec_campaign = f"Summer{year2}{campaign.x.postfix}{jerc_postfix}"
        jec_version = {
            (2022, ""): "V4",
            (2022, "EE"): "V4",
            (2023, ""): "V4",
            (2023, "BPix"): "V4",
            (2024, ""): "V5",
            (2025, ""): "V3",
        }[(year, campaign.x.postfix)]
        if year < 2025:
            jer_campaign = f"Summer{year2}{campaign.x.postfix}{jerc_postfix}"
        else:
            jer_campaign = f"Summer24{campaign.x.postfix}{jerc_postfix}"
        # special "Run" fragment in 2023 jer campaign
        if year == 2023:
            jer_campaign += f"_Run{'Cv1234' if campaign.has_tag('preBPix') else 'D'}"
        elif year > 2023:
            jec_campaign = f"Summer24{campaign.x.postfix}{jerc_postfix}"
        jer_version = "JR" + {
            2022: "V2",
            2023: "V3",
            2024: "V2",
            2025: "V2",
        }[year]
        jet_type = "AK4PFPuppi"
    else:
        assert False

    # full list of jec sources in a fixed order that is used to assign consistent ids across configs
    # (please add new sources at the bottom to preserve the order of existing ones)
    # the boolean flag decides whether to use them in the JEC config and if shifts should be created for them
    # https://cms-jerc.web.cern.ch/Recommendations/#uncertainites-and-correlations
    jec_source_era = f"{year}{campaign.x.postfix}"
    all_jec_sources = {
        "AbsoluteFlavMap": False,
        "AbsoluteMPFBias": False,
        "AbsoluteSample": False,
        "AbsoluteScale": False,
        "AbsoluteStat": False,
        "FlavorPhotonJet": False,
        "FlavorPureBottom": False,
        "FlavorPureCharm": False,
        "FlavorPureGluon": False,
        "FlavorPureQuark": False,
        "FlavorQCD": False,
        "FlavorZJet": False,
        "Fragmentation": False,
        "PileUpDataMC": False,
        "PileUpEnvelope": False,
        "PileUpMuZero": False,
        "PileUpPtBB": False,
        "PileUpPtEC1": False,
        "PileUpPtEC2": False,
        "PileUpPtHF": False,
        "PileUpPtRef": False,
        "RelativeBal": False,
        "RelativeFSR": False,
        "RelativeJEREC1": False,
        "RelativeJEREC2": False,
        "RelativeJERHF": False,
        "RelativePtBB": False,
        "RelativePtEC1": False,
        "RelativePtEC2": False,
        "RelativePtHF": False,
        "RelativeSample": False,
        "RelativeStatEC": False,
        "RelativeStatFSR": False,
        "RelativeStatHF": False,
        "SinglePionECAL": False,
        "SinglePionHCAL": False,
        "SubTotalAbsolute": False,
        "SubTotalMC": False,
        "SubTotalPileUp": False,
        "SubTotalPt": False,
        "SubTotalRelative": False,
        "SubTotalScale": False,
        "TimePtEta": False,
        "Total": True,
        "TotalNoFlavor": False,
        "TotalNoFlavorNoTime": False,
        "TotalNoTime": False,
        "CorrelationGroupFlavor": False,
        "CorrelationGroupIntercalibration": False,
        "CorrelationGroupMPFInSitu": False,
        "CorrelationGroupUncorrelated": False,
        "CorrelationGroupbJES": False,
        "Regrouped_Absolute": True,
        f"Regrouped_Absolute_{jec_source_era}": True,
        "Regrouped_BBEC1": True,
        f"Regrouped_BBEC1_{jec_source_era}": True,
        "Regrouped_EC2": True,
        f"Regrouped_EC2_{jec_source_era}": True,
        "Regrouped_FlavorQCD": True,
        "Regrouped_HF": True,
        f"Regrouped_HF_{jec_source_era}": True,
        "Regrouped_RelativeBal": True,
        f"Regrouped_RelativeSample_{jec_source_era}": True,
        "Regrouped_Total": True,
    }

    # BJEC
    bjec_config = None
    if cfg.x.use_bjec:
        # https://cms-jerc.web.cern.ch/ExpJEC/#jec-for-pnet-and-upart-regressed-jets
        # https://cms-jerc.web.cern.ch/JES/#remarks-on-getting-rawpt-and-mass-for-regular-pnet-and-upart-jets
        bjec_config = BJECConfig(
            jet_types={
                # tagged / untagged jets
                "PNet": ("AK4PFPuppiPNetRegressionPlusNeutrino", "AK4PFPuppiPNetRegression"),
                "UParT": ("AK4PFPuppiUParTRegressionPlusNeutrino", "AK4PFPuppiUParTRegression"),
            }[cfg.x.btag_default.btv_name],
            regr_factors={
                # tagged / untagged jets
                "PNet": (["PNetRegPtRawCorr", "PNetRegPtRawCorrNeutrino"], "PNetRegPtRawCorr"),
                "UParT": ("UParTAK4RegPtRawCorrNeutrino", "UParTAK4RegPtRawCorr"),
            }[cfg.x.btag_default.btv_name],
            bjet_selection=(lambda events: events.Jet[cfg.x.btag_default.jet_column] > cfg.x.btag_default.wp),
            bjet_selection_columns={cfg.x.btag_default.jet_column},
        )

    # JEC
    cfg.x.jec = DotDict.wrap({
        "Jet": JECConfig(
            jet_name="Jet",
            jet_type=jet_type,
            campaign=jec_campaign,
            version=jec_version,
            levels=["L1FastJet", "L2Relative", "L2L3Residual", "L3Absolute"],
            levels_for_type1_met=["L1FastJet"],
            data_per_era=False,  # no more era-dependence in latest jec campaigns
            uncertainty_sources=[src for src, flag in all_jec_sources.items() if flag],
            bjec_config=bjec_config,
        ),
    })

    # JER
    cfg.x.jer = DotDict.wrap({
        "Jet": JERConfig(
            jet_name="Jet",
            jet_type=jet_type,
            campaign=jer_campaign,
            version=jer_version,
            use_jer_tool=True,
        ),
    })

    # updated jet id
    from columnflow.production.cms.jet import JetIdConfig
    cfg.x.jet_id = JetIdConfig(corrections={"AK4PUPPI_Tight": 2, "AK4PUPPI_TightLeptonVeto": 3})
    cfg.x.fatjet_id = JetIdConfig(corrections={"AK8PUPPI_Tight": 2, "AK8PUPPI_TightLeptonVeto": 3})

    # trigger sf corrector
    # ditau + jet trigger
    cfg.x.jet_trigger_corrector = "jetleg60"

    # vbf triggers
    from hbt.production.jet import VBFjetSFConfig
    cfg.x.vbfjet_ditau_trigger_config = VBFjetSFConfig(
        correction="VBFtrigSF",
        corr_type="sf",
        lep_used=False,
    )
    cfg.x.vbfjet_e_trigger_config = VBFjetSFConfig(
        correction="VBFtrigSF",
        corr_type="sf",
        lep_used=True,
    )

    # quadjet trigger
    cfg.x.jet_quadjet_trigger_corrector = "QuadJet_btag"

    ################################################################################################
    # tau settings
    ################################################################################################

    # tau tagger name
    # (needed by TECConfig below as well as tau selection)
    if run == 2:
        # TODO: still correct? what about 2p5?
        cfg.x.tau_tagger = "DeepTau2017v2p1"
    elif run == 3:
        # https://twiki.cern.ch/twiki/bin/view/CMS/TauIDRecommendationForRun3?rev=11
        cfg.x.tau_tagger = "DeepTau2018v2p5"
    else:
        assert False

    # deep tau ID working point bitmask/position to name mapping
    if campaign.x.version < 10:
        cfg.x.deeptau_ids = DotDict.wrap({
            "vs_e": {"vvvloose": 1, "vvloose": 2, "vloose": 4, "loose": 8, "medium": 16, "tight": 32, "vtight": 64, "vvtight": 128},  # noqa: E501
            "vs_jet": {"vvvloose": 1, "vvloose": 2, "vloose": 4, "loose": 8, "medium": 16, "tight": 32, "vtight": 64, "vvtight": 128},  # noqa: E501
            "vs_mu": {"vloose": 1, "loose": 2, "medium": 4, "tight": 8},
        })
    else:
        cfg.x.deeptau_ids = DotDict.wrap({
            "vs_e": {"vvvloose": 1, "vvloose": 2, "vloose": 3, "loose": 4, "medium": 5, "tight": 6, "vtight": 7, "vvtight": 8},  # noqa: E501
            "vs_jet": {"vvvloose": 1, "vvloose": 2, "vloose": 3, "loose": 4, "medium": 5, "tight": 6, "vtight": 7, "vvtight": 8},  # noqa: E501
            "vs_mu": {"vloose": 1, "loose": 2, "medium": 3, "tight": 4},
        })

    # employed deeptau working points, potentially channel dependent
    cfg.x.deeptau_wps = DotDict.wrap({
        "vs_e": "vvloose",
        "vs_mu": {
            "etau": "tight",
            "mutau": "tight",
            "tautau": "vloose",
        },
        "vs_jet": "medium",
    })

    # tec config
    from columnflow.calibration.cms.tau import TECConfig
    corrector_kwargs = {"wp": "Medium", "wp_VSe": "VVLoose"} if run == 3 else {}  # values correspond to wps above
    cfg.x.tec = TECConfig(tagger=cfg.x.tau_tagger, corrector_kwargs=corrector_kwargs)

    # tau trigger working points
    cfg.x.tau_trigger_working_points = DotDict.wrap({
        "vs_jet": "Medium",
        "vs_mu_single": "Tight",
        "vs_mu_cross": "VLoose",
        "vs_e_single": "VVLoose",
        "vs_e_cross": "VVLoose",
        "trigger_corr": "Medium" if year == 2024 else "VVLoose",
    })

    # tau trigger correctors
    cfg.x.tau_trigger_corrector = "tau_trigger"

    # quadjet tau trigger corrector
    cfg.x.tau_quadjet_trigger_corrector = "L1HTTauLeg_QuadJetTriggerSF"

    ################################################################################################
    # electron settings
    ################################################################################################

    # https://twiki.cern.ch/twiki/bin/viewauth/CMS/EgammSFandSSRun3

    # names of electron correction sets and working points
    from columnflow.production.cms.electron import ElectronSFConfig
    from columnflow.calibration.cms.egamma import EGammaCorrectionConfig
    if run == 2:
        # SFs
        e_postfix = ""
        if year == 2016:
            e_postfix = {"APV": "preVFP", "": "postVFP"}[campaign.x.postfix]
        cfg.x.electron_sf_names = ElectronSFConfig(
            correction="UL-Electron-ID-SF",
            campaign=f"{year}{e_postfix}",
            working_point="wp80iso",
        )
        # TODO: disabled for now, need to adapt once new run 2 processing is done
        # # eec and eer
        # cfg.x.eec = EGammaCorrectionConfig(
        #     correction_set="Scale",
        #     value_type="total_correction",
        #     uncertainty_type="total_uncertainty",
        # )
        # cfg.x.eer = EGammaCorrectionConfig(
        #     correction_set="Smearing",
        #     compound=False,
        #     value_type="rho",
        #     uncertainty_type="err_rho",
        # )
    elif run == 3:
        # SFs
        if year == 2022:
            e_postfix = {"": "Re-recoBCD", "EE": "Re-recoE+PromptFG"}[campaign.x.postfix]
        elif year == 2023:
            e_postfix = {"": "PromptC", "BPix": "PromptD"}[campaign.x.postfix]
        elif year >= 2024:
            e_postfix = "Prompt"
        else:
            assert False
        cfg.x.electron_id_sf = ElectronSFConfig(
            correction="Electron-ID-SF",
            campaign=f"{year}{e_postfix}",
            working_point="wp80iso",
        )
        cfg.x.electron_reco_sf = ElectronSFConfig(
            correction="Electron-ID-SF",
            campaign=f"{year}{e_postfix}",
            working_point={
                "RecoBelow20": (lambda variables: variables["pt"] < 20.0),
                "Reco20to75": (lambda variables: (variables["pt"] >= 20.0) & (variables["pt"] < 75.0)),
                "RecoAbove75": (lambda variables: variables["pt"] >= 75.0),
            },
        )
        cfg.x.electron_trigger_sf_names = ElectronSFConfig(
            correction="Electron-HLT-SF",
            campaign=f"{year}{e_postfix}",
            hlt_path="HLT_SF_Ele30_TightID",
        )
        cfg.x.single_trigger_electron_data_effs_cfg = ElectronSFConfig(
            correction="Electron-HLT-DataEff",
            campaign=f"{year}{e_postfix}",
            hlt_path="HLT_SF_Ele30_TightID",
        )
        cfg.x.single_trigger_electron_mc_effs_cfg = ElectronSFConfig(
            correction="Electron-HLT-McEff",
            campaign=f"{year}{e_postfix}",
            hlt_path="HLT_SF_Ele30_TightID",
        )
        cfg.x.cross_trigger_electron_data_effs_cfg = ElectronSFConfig(
            correction="Electron-HLT-DataEff",
            campaign=f"{year}{e_postfix}",
            hlt_path="HLT_SF_Ele24_TightID",
        )
        cfg.x.cross_trigger_electron_mc_effs_cfg = ElectronSFConfig(
            correction="Electron-HLT-McEff",
            campaign=f"{year}{e_postfix}",
            hlt_path="HLT_SF_Ele24_TightID",
        )
        # electron scale and smearing (eec and eer)
        cfg.x.ess = EGammaCorrectionConfig(
            scale_correction_set="Scale",
            scale_compound=True,
            smear_syst_correction_set="SmearAndSyst",
            systs=["scale_down", "scale_up", "smear_down", "smear_up"],
            use_egm_tool=True,
        )
    else:
        assert False

    ################################################################################################
    # muon settings
    ################################################################################################

    # names of muon correction sets and working points
    # (used in the muon producer)
    from columnflow.production.cms.muon import MuonSFConfig
    if run == 2:
        cfg.x.muon_sf = MuonSFConfig(correction="NUM_TightRelIso_DEN_TightIDandIPCut")
    elif run == 3:
        # id and iso
        cfg.x.muon_id_sf = MuonSFConfig(correction="NUM_TightID_DEN_TrackerMuons", min_pt=15.0)
        cfg.x.muon_id_sf_lowpt = MuonSFConfig(correction="NUM_TightID_DEN_TrackerMuons")  # producer uses min_pt above
        cfg.x.muon_iso_sf = MuonSFConfig(correction="NUM_TightPFIso_DEN_TightID", min_pt=15.0)

        # trigger
        cfg.x.muon_trigger_sf_names = MuonSFConfig(
            correction="NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
        )

        cfg.x.single_trigger_muon_data_effs_cfg = MuonSFConfig(
            correction="NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
        )
        cfg.x.single_trigger_muon_mc_effs_cfg = MuonSFConfig(
            correction="NUM_IsoMu24_DEN_CutBasedIdTight_and_PFIsoTight",
        )

        cfg.x.cross_trigger_muon_data_effs_cfg = MuonSFConfig(
            correction="NUM_IsoMu20_DEN_CutBasedIdTight_and_PFIsoTight_DATAeff",
        )
        cfg.x.cross_trigger_muon_mc_effs_cfg = MuonSFConfig(
            correction="NUM_IsoMu20_DEN_CutBasedIdTight_and_PFIsoTight_MCeff",
        )

        # mec/mer
        from columnflow.calibration.cms.muon import MuonSRConfig
        cfg.x.muon_sr = MuonSRConfig(
            systs=["scale_up", "scale_down", "res_up", "res_down"],
        )
    else:
        assert False

    ################################################################################################
    # dataset / process specific methods
    ################################################################################################

    # top pt reweighting
    # https://twiki.cern.ch/twiki/bin/view/CMS/TopPtReweighting?rev=31
    # theory-based method preferred
    # from columnflow.production.cms.top_pt_weight import TopPtWeightFromTheoryConfig
    # cfg.x.top_pt_weight = TopPtWeightFromTheoryConfig(params={
    #     "a": 0.103,
    #     "b": -0.0118,
    #     "c": -0.000134,
    #     "d": 0.973,
    # })
    # data-based method preferred
    from columnflow.production.cms.top_pt_weight import TopPtWeightFromDataConfig
    cfg.x.top_pt_weight = TopPtWeightFromDataConfig(
        params={
            "a": 0.0615,
            "a_up": 0.0615 * 1.5,
            "a_down": 0.0615 * 0.5,
            "b": -0.0005,
            "b_up": -0.0005 * 1.5,
            "b_down": -0.0005 * 0.5,
        },
        pt_max=500.0,
    )

    # dy specific methods
    if run == 3:
        from columnflow.production.cms.dy import DrellYanWeightConfig, RecoilConfig
        dy_era = f"{year}"
        if year == 2022:
            dy_era += "preEE" if campaign.has_tag("preEE") else "postEE"
        if year == 2023:
            dy_era += "preBPix" if campaign.has_tag("preBPix") else "postBPix"

        # dy reweighting with custom weights
        # (originally by hleprare group, https://cms-higgs-leprare.docs.cern.ch/htt-common/DY_reweight)
        cfg.x.dy_weight_config = DrellYanWeightConfig(
            era=dy_era,
            correction="dy_weight",
            systs=[
                "stat_btag0_up", "stat_btag0_down",
                "stat_btag1_up", "stat_btag1_down",
                "stat_btag2_up", "stat_btag2_down",
                "stat_up", "stat_down",
                "syst_up", "syst_down",
                "syst_gauss_up", "syst_gauss_down",
                "syst_linear_up", "syst_linear_down",
            ],
            get_njets=(lambda prod, events: sys.modules["awkward"].num(events.Jet, axis=1)),
            get_nbtags=(lambda prod, events: sys.modules["awkward"].sum(events.Jet[cfg.x.btag_default.jet_column] > cfg.x.btag_default.wp, axis=1)),  # noqa: E501
            used_columns={f"Jet.{cfg.x.btag_default.jet_column}"},
        )

        # dy boson recoil correction
        # https://cms-higgs-leprare.docs.cern.ch/htt-common/V_recoil
        cfg.x.dy_recoil_config = RecoilConfig(
            era=dy_era,
            order="NLO",
            correction="Recoil_correction_Rescaling",
            unc_correction="Recoil_correction_Uncertainty",
        )

    ################################################################################################
    # shifts
    ################################################################################################

    # overall settings
    cfg.x.pdf_via_hist = True  # True: propagate all pdf/alphas weights to hists, then merge; False: use event weights
    cfg.x.murmuf_via_hist = True  # True: build envelope at histogram level; False: use event weights

    # register shifts
    cfg.add_shift(name="nominal", id=0)

    cfg.add_shift(name="tune_up", id=1, type="shape", tags={"disjoint_from_nominal"})
    cfg.add_shift(name="tune_down", id=2, type="shape", tags={"disjoint_from_nominal"})

    cfg.add_shift(name="hdamp_up", id=3, type="shape", tags={"disjoint_from_nominal"})
    cfg.add_shift(name="hdamp_down", id=4, type="shape", tags={"disjoint_from_nominal"})

    cfg.add_shift(name="mtop_up", id=5, type="shape", tags={"disjoint_from_nominal"})
    cfg.add_shift(name="mtop_down", id=6, type="shape", tags={"disjoint_from_nominal"})

    cfg.add_shift(name="minbias_xs_up", id=7, type="shape")
    cfg.add_shift(name="minbias_xs_down", id=8, type="shape")
    add_shift_aliases(
        cfg,
        "minbias_xs",
        {
            "pu_weight": r"pu_weight_{name}",
            "normalized_pu_weight": r"normalized_pu_weight_{name}",
            f"{cfg.x.met_name}.pt": f"{cfg.x.met_name}.pt_{{name}}",
            f"{cfg.x.met_name}.phi": f"{cfg.x.met_name}.phi_{{name}}",
        },
    )

    cfg.add_shift(name="top_pt_up", id=9, type="shape")
    cfg.add_shift(name="top_pt_down", id=10, type="shape")
    add_shift_aliases(cfg, "top_pt", {"top_pt_weight": "top_pt_weight_{direction}"})

    for i, (jec_source, flag) in enumerate(all_jec_sources.items()):
        if not flag:
            continue
        cfg.add_shift(
            name=f"jec_{jec_source}_up",
            id=5001 + 2 * i,
            type="shape",
            tags={"jec"},
            aux={"jec_source": jec_source},
        )
        cfg.add_shift(
            name=f"jec_{jec_source}_down",
            id=5002 + 2 * i,
            type="shape",
            tags={"jec"},
            aux={"jec_source": jec_source},
        )
        add_shift_aliases(
            cfg,
            f"jec_{jec_source}",
            {
                "Jet.pt": "Jet.pt_{name}",
                "Jet.mass": "Jet.mass_{name}",
                f"{cfg.x.met_name}.pt": f"{cfg.x.met_name}.pt_{{name}}",
                f"{cfg.x.met_name}.phi": f"{cfg.x.met_name}.phi_{{name}}",
            },
        )
        # TODO: check the JEC de/correlation across years and the interplay with btag weights
        if ("" if jec_source == "Total" else jec_source) in cfg.x.btag_sf_jec_sources:
            add_shift_aliases(
                cfg,
                f"jec_{jec_source}",
                {
                    "normalized_btag_weight_pnet": "normalized_btag_weight_pnet_{name}",
                    "normalized_njet_btag_weight_pnet": "normalized_njet_btag_weight_pnet_{name}",
                },
            )

    cfg.add_shift(name="jer_up", id=6001, type="shape", tags={"jer"})
    cfg.add_shift(name="jer_down", id=6002, type="shape", tags={"jer"})
    add_shift_aliases(
        cfg,
        "jer",
        {
            "Jet.pt": "Jet.pt_{name}",
            "Jet.mass": "Jet.mass_{name}",
            f"{cfg.x.met_name}.pt": f"{cfg.x.met_name}.pt_{{name}}",
            f"{cfg.x.met_name}.phi": f"{cfg.x.met_name}.phi_{{name}}",
        },
    )

    for i, (match, dm) in enumerate(itertools.product(["tau", "e", "mu"], [0, 1, 10, 11])):
        cfg.add_shift(name=f"tec_{match}_dm{dm}_up", id=21 + 2 * i, type="shape", tags={"tec"})
        cfg.add_shift(name=f"tec_{match}_dm{dm}_down", id=22 + 2 * i, type="shape", tags={"tec"})
        add_shift_aliases(
            cfg,
            f"tec_{match}_dm{dm}",
            {
                "Tau.pt": "Tau.pt_{name}",
                "Tau.mass": "Tau.mass_{name}",
                # no MET propagation needed for tec shifts
                # f"{cfg.x.met_name}.pt": f"{cfg.x.met_name}.pt_{{name}}",
                # f"{cfg.x.met_name}.phi": f"{cfg.x.met_name}.phi_{{name}}",
            },
        )
    # start at id=50
    # TODO: 2024: the tau_stat* uncertainties are currently not present in TAU correction weight files, and if they
    # won't be added by design, we should add different tau systematics here for 2024
    cfg.x.tau_unc_names = [
        "tau_stat1_dm0", "tau_stat1_dm1", "tau_stat1_dm10", "tau_stat1_dm11",
        "tau_stat2_dm0", "tau_stat2_dm1", "tau_stat2_dm10", "tau_stat2_dm11",
        "e_barrel", "e_endcap",
        "mu_0p0To0p4", "mu_0p4To0p8", "mu_0p8To1p2", "mu_1p2To1p7", "mu_1p7To2p3",
    ]
    for i, unc in enumerate(cfg.x.tau_unc_names):
        chs = {
            "tau": ["etau", "mutau", "tautau"],
            "e": ["etau"],
            "mu": ["mutau"],
        }[unc.split("_", 1)[0]]
        cfg.add_shift(name=f"tau_{unc}_up", id=51 + 2 * i, type="shape", aux={"applies_to_channels": chs})
        cfg.add_shift(name=f"tau_{unc}_down", id=52 + 2 * i, type="shape", aux={"applies_to_channels": chs})
        add_shift_aliases(cfg, f"tau_{unc}", {"tau_weight": f"tau_weight_{unc}_{{direction}}"})

    # electron weights
    cfg.add_shift(name="e_id_up", id=91, type="shape")
    cfg.add_shift(name="e_id_down", id=92, type="shape")
    add_shift_aliases(cfg, "e_id", {"electron_id_weight": "electron_id_weight_{direction}"})

    cfg.add_shift(name="e_reco_up", id=93, type="shape")
    cfg.add_shift(name="e_reco_down", id=94, type="shape")
    add_shift_aliases(cfg, "e_reco", {"electron_reco_weight": "electron_reco_weight_{direction}"})

    # electron scale and smearing
    cfg.add_shift(name="eec_up", id=95, type="shape", tags={"eec"})
    cfg.add_shift(name="eec_down", id=96, type="shape", tags={"eec"})
    add_shift_aliases(cfg, "eec", {"Electron.pt": "Electron.pt_scale_{direction}"})

    cfg.add_shift(name="eer_up", id=97, type="shape", tags={"eer"})
    cfg.add_shift(name="eer_down", id=98, type="shape", tags={"eer"})
    add_shift_aliases(cfg, "eer", {"Electron.pt": "Electron.pt_smear_{direction}"})

    # muon weights
    cfg.add_shift(name="mu_id_up", id=101, type="shape")
    cfg.add_shift(name="mu_id_down", id=102, type="shape")
    add_shift_aliases(cfg, "mu_id", {"muon_id_weight": "muon_id_weight_{direction}"})

    cfg.add_shift(name="mu_iso_up", id=103, type="shape")
    cfg.add_shift(name="mu_iso_down", id=104, type="shape")
    add_shift_aliases(cfg, "mu_iso", {"muon_iso_weight": "muon_iso_weight_{direction}"})

    # muon scale and resolution
    cfg.add_shift(name="mec_up", id=105, type="shape", tags={"mec"})
    cfg.add_shift(name="mec_down", id=106, type="shape", tags={"mec"})
    add_shift_aliases(cfg, "mec", {"Muon.pt": "Muon.pt_scale_{direction}"})
    cfg.add_shift(name="mer_up", id=107, type="shape", tags={"mer"})
    cfg.add_shift(name="mer_down", id=108, type="shape", tags={"mer"})
    add_shift_aliases(cfg, "mer", {"Muon.pt": "Muon.pt_res_{direction}"})

    # btagging shifts
    if year == 2024:
        # fixed WP method, heavy/light flavor variations, split into parts correlated and uncorrelated across years
        cfg.x.btag_unc_names = ["hf_corr", "hf_uncorr", "lf_corr", "lf_uncorr"]
    else:
        # shape method
        cfg.x.btag_unc_names = [
            "hf", "lf",
            "hfstats1", "hfstats2",
            "lfstats1", "lfstats2",
            "cferr1", "cferr2",
        ]
    for i, unc in enumerate(cfg.x.btag_unc_names):
        cfg.add_shift(name=f"btag_{unc}_up", id=111 + 2 * i, type="shape")
        cfg.add_shift(name=f"btag_{unc}_down", id=112 + 2 * i, type="shape")
        if year == 2024:
            weight_column = cfg.x.btag_wp_sf_config.weight_name
            aliases = {weight_column: f"{weight_column}_{unc}_{{direction}}"}
        else:
            unc_no_suffix = unc.replace(f"_{year}{cfg.x.full_postfix}", "")
            aliases = {
                "normalized_btag_weight_pnet": f"normalized_btag_weight_pnet_{unc_no_suffix}_{{direction}}",
                "normalized_njet_btag_weight_pnet": f"normalized_njet_btag_weight_pnet_{unc_no_suffix}_{{direction}}",
            }
        add_shift_aliases(cfg, f"btag_{unc}", aliases)

    cfg.add_shift(name="pdf_up", id=131, type="shape", tags={"lhe_weight"})
    cfg.add_shift(name="pdf_down", id=132, type="shape", tags={"lhe_weight"})
    add_shift_aliases(
        cfg,
        "pdf",
        {
            "pdf_weight": "pdf_weight_{direction}",
            "normalized_pdf_weight": "normalized_pdf_weight_{direction}",
        },
    )

    cfg.add_shift(name="murmuf_up", id=141, type="shape", tags={"lhe_weight"})
    cfg.add_shift(name="murmuf_down", id=142, type="shape", tags={"lhe_weight"})
    add_shift_aliases(
        cfg,
        "murmuf",
        {
            "murmuf_weight": "murmuf_weight_{direction}",
            "normalized_murmuf_weight": "normalized_murmuf_weight_{direction}",
        },
    )

    cfg.add_shift(name="isr_up", id=151, type="shape")
    cfg.add_shift(name="isr_down", id=152, type="shape")
    add_shift_aliases(
        cfg,
        "isr",
        {
            "isr_weight": "isr_weight_{direction}",
            "normalized_isr_weight": "normalized_isr_weight_{direction}",
        },
    )
    cfg.add_shift(name="fsr_up", id=155, type="shape")
    cfg.add_shift(name="fsr_down", id=156, type="shape")
    add_shift_aliases(
        cfg,
        "fsr",
        {
            "fsr_weight": "fsr_weight_{direction}",
            "normalized_fsr_weight": "normalized_fsr_weight_{direction}",
        },
    )

    # trigger scale factors
    cfg.x.trigger_legs = ["e", "mu", "tau_dm0", "tau_dm1", "tau_dm10", "tau_dm11", "jet"]
    for i, leg in enumerate(cfg.x.trigger_legs):
        # define the channels that each leg applies to
        chs = {
            "e": ["etau"],
            "mu": ["mutau"],
            "jet": ["tautau"],
        }.get(leg, ["etau", "mutau", "tautau"])
        cfg.add_shift(name=f"trigger_{leg}_up", id=181 + 2 * i, type="shape", aux={"applies_to_channels": chs})
        cfg.add_shift(name=f"trigger_{leg}_down", id=182 + 2 * i, type="shape", aux={"applies_to_channels": chs})
        add_shift_aliases(cfg, f"trigger_{leg}", {"trigger_weight": f"trigger_weight_{leg}_{{direction}}"})

    # dy scale factors
    for i, dy_name in enumerate(["syst", "syst_gauss", "syst_linear", "stat", "stat_btag0", "stat_btag1", "stat_btag2"]):
        cfg.add_shift(name=f"dy_{dy_name}_up", id=211 + 2 * i, type="shape")
        cfg.add_shift(name=f"dy_{dy_name}_down", id=212 + 2 * i, type="shape")
        add_shift_aliases(cfg, f"dy_{dy_name}", {"dy_weight": f"dy_weight_{dy_name}_{{direction}}"})

    ################################################################################################
    # external files
    ################################################################################################

    cfg.x.external_files = DotDict()

    # helpers
    def add_external(name, value):
        if isinstance(value, dict):
            value = DotDict.wrap(value)
        cfg.x.external_files[name] = wrap_ext(value)
        return cfg.x.external_files[name]

    def wrap_ext(obj):
        if isinstance(obj, Ext):
            return obj
        if isinstance(obj, tuple):
            if len(obj) != 2:
                raise ValueError(f"cannot wrap tuple '{obj}' into ExternalFile, expected length 2")
            return Ext(location=obj[0], version=obj[1])
        return law.util.map_struct(wrap_ext, obj, map_tuple=False)

    # prepare run/era/nano meta data info to determine files in the CAT metadata structure
    # see https://cms-analysis-corrections.docs.cern.ch
    if run == 2:
        cat_info = CATInfo(
            run=2,
            era=f"{year}{cfg.x.full_postfix}",
            vnano=9,
            # TODO: pin to specific dates once dealing with run 2 again
            snapshot=CATSnapshot(btv="latest", egm="latest", jme="latest", lum="latest", muo="latest", tau="latest"),
        )
    elif run == 3:
        cat_info = {
            (2022, "", 14): CATInfo(
                run=3,
                vnano=12,
                era="22CDSep23-Summer22",
                pog_directories={"dc": "Collisions22"},
                snapshot=CATSnapshot(btv="2025-08-20", dc="2026-05-28", egm="2025-12-15", jme="2026-06-05", lum="2024-01-31", muo="2026-06-18", tau="2025-12-25"),  # noqa: E501
            ),
            (2022, "EE", 14): CATInfo(
                run=3,
                vnano=12,
                era="22EFGSep23-Summer22EE",
                pog_directories={"dc": "Collisions22"},
                snapshot=CATSnapshot(btv="2025-08-20", dc="2026-05-28", egm="2025-12-15", jme="2026-06-05", lum="2024-01-31", muo="2026-06-18", tau="2025-12-25"),  # noqa: E501
            ),
            (2023, "", 14): CATInfo(
                run=3,
                vnano=12,
                era="23CSep23-Summer23",
                pog_directories={"dc": "Collisions23"},
                snapshot=CATSnapshot(btv="2025-08-20", dc="2026-05-28", egm="2025-12-15", jme="2026-07-15", lum="2024-01-31", muo="2026-06-18", tau="2025-12-25"),  # noqa: E501
            ),
            (2023, "BPix", 14): CATInfo(
                run=3,
                vnano=12,
                era="23DSep23-Summer23BPix",
                pog_directories={"dc": "Collisions23"},
                snapshot=CATSnapshot(btv="2026-11-05", dc="2026-05-28", egm="2025-12-15", jme="2026-07-15", lum="2024-01-31", muo="2026-06-18", tau="2025-12-25"),  # noqa: E501
            ),
            (2024, "", 15): CATInfo(
                run=3,
                vnano=15,
                era="24CDEReprocessingFGHIPrompt-Summer24",
                pog_directories={"dc": "Collisions24"},
                snapshot=CATSnapshot(btv="2026-10-20", dc="2026-08-04", egm="2025-12-15", jme="2026-07-16", lum="2026-04-15", muo="2026-06-18", tau="2026-01-14"),  # noqa: E501
            ),
            (2025, "", 15): CATInfo(
                run=3,
                vnano=15,
                era="25Prompt-Summer24",
                pog_directories={"dc": "Collisions25"},
                snapshot=CATSnapshot(btv="2026-10-14", dc="latest", egm="2026-12-01", jme="2026-07-16", lum="2026-06-05", muo="2026-10-27", tau="2026-08-05"),  # noqa: E501
            ),
            (2026, "", 15): CATInfo(
                run=3,
                vnano=15,
                era="2526Prompt-Summer24",
                pog_directories={"dc": "Collisions26"},
                snapshot=CATSnapshot(btv="2026-06-26", dc="latest", egm="2025-12-15", jme="2026-07-16", lum="2026-04-15", muo="2026-06-18", tau="2026-01-14"),  # noqa: E501
            ),
        }[(year, campaign.x.postfix, vnano)]
    else:
        assert False
    cfg.x.cat_info = cat_info

    # central location for common group files
    central_hbt_dir = "/afs/cern.ch/work/m/mrieger/public/hbt/external_files"

    # common files
    # (versions in the end are for hashing in cases where file contents changed but paths did not)
    add_external("lumi", {
        "golden": {
            2016: ("/afs/cern.ch/cms/CAF/CMSCOMM/COMM_DQM/certification/Collisions16/13TeV/Legacy_2016/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt", "v1"),  # noqa: E501
            2017: ("/afs/cern.ch/cms/CAF/CMSCOMM/COMM_DQM/certification/Collisions17/13TeV/Legacy_2017/Cert_294927-306462_13TeV_UL2017_Collisions17_GoldenJSON.txt", "v1"),  # noqa: E501
            2018: ("/afs/cern.ch/cms/CAF/CMSCOMM/COMM_DQM/certification/Collisions18/13TeV/Legacy_2018/Cert_314472-325175_13TeV_Legacy2018_Collisions18_JSON.txt", "v1"),  # noqa: E501
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=223#Year_2022
            2022: (cat_info.get_file("dc", "Cert_Collisions2022_355100_362760_Golden.json"), "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=223#Year_2023
            2023: (cat_info.get_file("dc", "Cert_Collisions2023_366442_370790_Golden.json"), "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=223#Year_2024
            2024: (cat_info.get_file("dc", "Cert_Collisions2024_378981_386951_Golden.json"), "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=222#Year_2025
            2025: (cat_info.get_file("dc", "Cert_Collisions2025_391658_398903_Golden.json"), "v1"),
            2026: (cat_info.get_file("dc", "Cert_Collisions2026_401624_403937_golden.json"), "v1"),
        }[year],
        "normtag": {
            2016: ("/afs/cern.ch/user/l/lumipro/public/Normtags/normtag_PHYSICS.json", "v1"),
            2017: ("/afs/cern.ch/user/l/lumipro/public/Normtags/normtag_PHYSICS.json", "v1"),
            2018: ("/afs/cern.ch/user/l/lumipro/public/Normtags/normtag_PHYSICS.json", "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=223#Year_2022
            2022: ("/cvmfs/cms-bril.cern.ch/cms-lumi-pog/Normtags/normtag_PHYSICS.json", "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=223#Year_2023
            2023: ("/cvmfs/cms-bril.cern.ch/cms-lumi-pog/Normtags/normtag_PHYSICS.json", "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=223#Year_2024
            2024: ("/cvmfs/cms-bril.cern.ch/cms-lumi-pog/Normtags/normtag_PHYSICS.json", "v1"),
            # https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis?rev=226#Year_2025
            2025: ("/cvmfs/cms-bril.cern.ch/cms-lumi-pog/Normtags/normtag_PHYSICS.json", "v1"),
            2026: ("/cvmfs/cms-bril.cern.ch/cms-lumi-pog/Normtags/normtag_PHYSICS.json", "v1"),
        }[year],
    })
    # pileup weight corrections
    if run == 3 and year == 2024:
        add_external("pu_sf", (cat_info.get_file("lum", "puWeights_BCDEFGHI.json.gz"), "v1"))
    elif run == 3 and year == 2025:
        add_external("pu_sf", (cat_info.get_file("lum", "puWeights_2025pp_Golden_Summer24_25ns_69200ub.json.gz"), "v1"))
    elif run == 3:
        add_external("pu_sf", (cat_info.get_file("lum", "puWeights.json.gz"), "v1"))
    # jet energy corrections
    if cfg.x.use_bjec:
        add_external("jet_jerc", (f"{central_hbt_dir}/central_jme_files/bjec/Run{run}{jec_campaign}/{cat_info.snapshot.jme}/regJet_jerc.json.gz", "v1"))  # noqa: E501
    else:
        add_external("jet_jerc", (cat_info.get_file("jme", "jet_jerc.json.gz"), "v1"))
    # jer smearing tool
    add_external("jer_tool", (f"{central_hbt_dir}/central_jme_files/jer_smear.json.gz", "v1"))
    # jet veto map
    add_external("jet_veto_map", (cat_info.get_file("jme", "jetvetomaps.json.gz"), "v1"))
    # btag scale factor
    if run == 3 and year >= 2024:
        add_external("btag_wp_sf_corr", (cat_info.get_file("btv", "btagging.json.gz"), "v1"))
    else:
        add_external("btag_sf_corr", (cat_info.get_file("btv", "btagging.json.gz"), "v1"))  # noqa: E501
    # Tobias' tautauNN (https://github.com/uhh-cms/tautauNN)
    # add_external("res_pdnn", (f"{central_hbt_dir}/res_models/res_prod3/model_fold0.tgz", "v1"))
    # non-parametric (flat) training up to mX = 800 GeV
    # add_external("res_dnn", (f"{central_hbt_dir}/res_models/res_prod3_nonparam/model_fold0.tgz", "v1"))
    # non-parametric regression from the resonant analysis
    add_external("reg_dnn_moe", (f"{central_hbt_dir}/res_models/reg_prod1_nonparam/model_fold0{'_nobtag' if year == 2024 else ''}_moe.tgz", "v1"))  # noqa: E501
    # dnn models trained with run 2 legacy setup but run 3 data
    for fold in range(5):
        # for 2024, use version with btag for now, but we could also drop it since we have no full shape correction
        basename = f"model_2024_btag_v3_fold{fold}_moe.tgz" if year == 2024 else f"model_v3_22_23_fold{fold}_moe.tgz"
        add_external(f"run3_dnn_fold{fold}_moe", (f"{central_hbt_dir}/run3_models/run3_dnn/{basename}", "v1"))
    # pytorch models
    add_external("torch_test_dnn", (f"{central_hbt_dir}/run3_models/run3_torch_test/run3_external_dnn.pt2", "v1"))
    add_external("torch_simple_kl01", (f"{central_hbt_dir}/run3_models/run3_torch_simple_kl01/comparison_dnn.pt2", "v3"))  # noqa: E501
    # e2e model test
    add_external("e2e_model1", (f"{central_hbt_dir}/run3_models/e2e_test/e2e_model1.pt2", "v1"))

    # run specific files
    if run == 2:
        # tau energy correction and scale factors
        add_external("tau_sf", (cat_info.get_file("tau", "tau.json.gz"), "v1"))
        # tau trigger scale factors
        add_external("tau_trigger_sf", (cat_info.get_file("tau", "tau.json.gz"), "v1"))
        # electron scale factors
        add_external("electron_sf", (cat_info.get_file("egm", "electron.json.gz"), "v1"))
        add_external("electron_ss", (cat_info.get_file("egm", "electronSS.json.gz"), "v1"))
        # muon scale factors
        add_external("muon_sf", (cat_info.get_file("muo", "muon_Z.json.gz"), "v1"))
        # met phi correction
        add_external("met_phi_corr", (cat_info.get_file("jme", "met.json.gz"), "v1"))
        # hh-btag repository with TF saved model directories trained on Run2 UL samples
        add_external("hh_btag_repo", Ext(
            f"{central_hbt_dir}/hh-btag-master-d7a71eb3.tar.gz",
            subpaths=DotDict(
                even="hh-btag-master/models/HHbtag_v2_par_0",
                odd="hh-btag-master/models/HHbtag_v2_par_1"),
            version="v2",
        ))
    elif run == 3:
        # updated jet id
        add_external("jet_id", (cat_info.get_file("jme", "jetid.json.gz"), "v1"))
        # muon scale factors
        add_external("muon_sf", (cat_info.get_file("muo", "muon_Z.json.gz"), "v1"))
        add_external("muon_sf_lowpt", (cat_info.get_file("muo", "muon_JPsi.json.gz"), "v1"))
        # met phi correction
        if year < 2024:  # TODO: 2024 onward not yet available
            add_external("met_phi_corr", (cat_info.get_file("jme", f"met_xyCorrections_{year}_{year}{campaign.x.postfix}.json.gz"), "v1"))  # noqa: E501
        # electron scale factors
        add_external("electron_sf", (cat_info.get_file("egm", "electron.json.gz"), "v1"))
        # electron energy correction and smearing
        add_external("electron_ss", (cat_info.get_file("egm", "electronSS_EtDependent.json.gz"), "v1"))
        # EGM tool for simplified ss application
        add_external("egm_tool", (f"{central_hbt_dir}/custom_egm_files/egm_tools.json.gz", "v1"))
        # hh-btag, https://github.com/elviramartinv/HHbtag/tree/CCLUB
        # TODO: take 2024 as placeholder for 25/26
        hhb_postfix = "_2024" if year >= 2024 else ""
        add_external("hh_btag_repo", Ext(
            f"{central_hbt_dir}/HHbtag-9b98eb8.tar.gz",
            subpaths=DotDict(
                even=f"HHbtag-9b98eb82f633115b0e6b9e45a9d8ac96dd3aa38f/models/HHbtag_v3{hhb_postfix}_par_0",
                odd=f"HHbtag-9b98eb82f633115b0e6b9e45a9d8ac96dd3aa38f/models/HHbtag_v3{hhb_postfix}_par_1",
            ),
            version="v3",
        ))
        # vbf-hhtag, https://github.com/elviramartinv/VBFjtag/tree/CCLUB, https://indico.cern.ch/event/1590750/contributions/6784135/attachments/3169657/5634394/Jet_taggers_0711.pdf # noqa
        # TODO: take 2024 as placeholder for 25/26
        vbfj_postfix = "_2024" if year >= 2024 else ""
        add_external("vbf_jtag_repo", Ext(
            f"{central_hbt_dir}/VBFjtag-82b2a1a.tar.gz",
            subpaths=DotDict(
                even=f"VBFjtag-82b2a1ae7129cdc2679a2a3b14b7f12de5ca827b/models/VBFjTag{vbfj_postfix}_par_0",
                odd=f"VBFjtag-82b2a1ae7129cdc2679a2a3b14b7f12de5ca827b/models/VBFjTag{vbfj_postfix}_par_1",
            ),
            version="v2",
        ))
        # vbf models trained by cclub
        # https://gitlab.cern.ch/cclubbtautau/AnalysisCore/-/tree/cclub_cmssw15010/data/DNN_models/HHRun3DNN?ref_type=heads
        cclub_hash, cclub_long_hash = "d08a1868", "d08a1868a05818f3cb525367f9b72f9aba2667c9"
        vbfnn_postfix = "_24" if year == 2024 else "_22-23"
        add_external("vbf_dnn_repo", Ext(
            f"{central_hbt_dir}/AnalysisCore-{cclub_hash}.tar.gz",
            subpaths=DotDict.wrap({
                f"fold{f}": f"AnalysisCore-{cclub_long_hash}/data/DNN_models/HHRun3DNN/vbf_model_v7{vbfnn_postfix}/model_{f}/model.onnx"  # noqa: E501
                for f in range(5)
            }),
            version="v7",
        ))
        # muon energy (scale and resolution) corrections and helper tools
        add_external("muon_sr", (cat_info.get_file("muo", "muon_scalesmearing.json.gz"), "v1"))
        add_external("muon_sr_tools", Ext(
            f"{central_hbt_dir}/muonscarekit-1c7426b5.tar.gz",
            subpaths="muonscarekit-master/scripts/MuonScaRe.py",
            version="v1",
        ))
        add_external("tau_sf", (cat_info.get_file("tau", "tau.json.gz"), "v1"))
        # dy weight
        dy_weight_version = 5
        add_external("dy_weight_sf", (f"{central_hbt_dir}/custom_dy_files/hbt_corrections_v{dy_weight_version}.json.gz", "v2"))  # noqa: E501
        # bosonic recoil corrections
        # https://cms-higgs-leprare.docs.cern.ch/htt-common/V_recoil
        add_external("dy_recoil_sf", (f"{central_hbt_dir}/central_dy_files/Recoil_corrections_v5.json.gz", "v1"))
        # tau and trigger specific files are not consistent across 2022/2023 and 2024 yet
        trigger_sf_internal_subpath = f"AnalysisCore-{cclub_long_hash}/data/TriggerScaleFactors"
        if year in {2022, 2023}:
            # trigger scale factors
            add_external("trigger_sf_single_e", (cat_info.get_file("egm", "electronHlt.json.gz"), "v2"))
            add_external("trigger_sf_tau", (cat_info.get_file("tau", "tau.json.gz"), "v2"))

            # if year == 2022:
            #     tau_pog_era = f"{year}_{'pre' if campaign.has_tag('preEE') else 'post'}EE"
            # else:  # 2023
            #     tau_pog_era = f"{year}_{'pre' if campaign.has_tag('preBPix') else 'post'}BPix"
            tau_pog_era_cclub = f"{year}{cfg.x.full_postfix}"
            cclub_postfix = cfg.x.full_postfix
            if year == 2022:
                ditaujet_postfix = f"{year}{cclub_postfix}"
                muon_postfix = f"{year}" if campaign.has_tag("preEE") else f"{year}_EE"
                add_external("trigger_sf", Ext(
                    f"{central_hbt_dir}/AnalysisCore-{cclub_hash}.tar.gz",
                    subpaths=DotDict(
                        muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ScaleFactors_Muon_Z_HLT_{muon_postfix}_eta_pt_schemaV2.json.gz",  # noqa: E501
                        cross_muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossMuTauHlt.json.gz",
                        cross_electron=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossEleTauHlt.json.gz",
                        ditau_jet=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ditaujet_jetleg60_{ditaujet_postfix}.json.gz",  # noqa: E501
                        vbf_ditau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBF2tau_SF_{year}.json.gz",  # noqa: E501
                        # TODO: MET and AK8 for boosted tautau, not used in analysis for now
                        # met=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/METTrigger_SFs_run3_{tau_pog_era_cclub}.json.gz",  # noqa: E501
                        # ak8=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/Trigger_SF_{year}_Ak8_Pnet_HLT_pT_mSD.json.gz",  # noqa: E501
                    ),
                    version="v2",
                ))

            elif year == 2023:
                ditaujet_postfix = f"{year}{cclub_postfix}"
                muon_postfix = f"{year}" if campaign.has_tag("preBPix") else f"{year}_BPix"
                add_external("trigger_sf", Ext(
                    f"{central_hbt_dir}/AnalysisCore-{cclub_hash}.tar.gz",
                    subpaths=DotDict(
                        muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ScaleFactors_Muon_Z_HLT_{muon_postfix}_eta_pt_schemaV2.json.gz",  # noqa: E501
                        cross_muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossMuTauHlt.json.gz",
                        cross_electron=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossEleTauHlt.json.gz",
                        ditau_jet=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ditaujet_jetleg60_{ditaujet_postfix}.json.gz",  # noqa: E501
                        vbf_ditau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBF2tau_SF_{year}.json.gz",  # noqa: E501
                        vbf_e=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFEle_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
                        vbf_mu=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFMu_SF_{year}.json.gz",  # noqa: E501
                        vbf_tau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFTau_JetSF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
                        vbf_incl=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFIncl_SF_{year}.json.gz",  # noqa: E501
                        # TODO: MET and AK8 for boosted tautau, not used in analysis for now
                        # met=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/METTrigger_SFs_run3_{tau_pog_era_cclub}.json.gz",  # noqa: E501
                        # ak8=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/Trigger_SF_{year}_Ak8_Pnet_HLT_pT_mSD.json.gz",  # noqa: E501
                    ),
                    version="v2",
                ))

            trigger_sf_legacy_internal_subpath = "AnalysisCore-59ae66c4a39d3e54afad5733895c33b1fb511c47/data/TriggerScaleFactors"  # noqa: E501
            add_external("trigger_sf_legacy", Ext(
                f"{central_hbt_dir}/AnalysisCore-59ae66c4.tar.gz",
                subpaths=DotDict(
                    muon=f"{trigger_sf_legacy_internal_subpath}/{tau_pog_era_cclub}/temporary_MuHlt_abseta_pt.json",
                    cross_muon=f"{trigger_sf_legacy_internal_subpath}/{tau_pog_era_cclub}/CrossMuTauHlt.json",
                    electron=f"{trigger_sf_legacy_internal_subpath}/{tau_pog_era_cclub}/electronHlt.json",
                    cross_electron=f"{trigger_sf_legacy_internal_subpath}/{tau_pog_era_cclub}/CrossEleTauHlt.json",
                    tau=f"{trigger_sf_legacy_internal_subpath}/{tau_pog_era_cclub}/tau_trigger_DeepTau2018v2p5_{tau_pog_era_cclub}.json",  # noqa: E501
                    jet=f"{trigger_sf_legacy_internal_subpath}/{tau_pog_era_cclub}/ditaujet_jetleg_SFs_{cfg.x.full_postfix}.json",  # noqa: E501
                ),
                version="v1",
            ))
        elif year == 2024:
            add_external("tau_sf", (cat_info.get_file("tau", "tau.json.gz"), "v1"))

            tau_pog_era_cclub = f"{year}fullYear"
            cclub_postfix = "fullYear"

            add_external("trigger_sf_single_e", (cat_info.get_file("egm", "electronHlt.json.gz"), "v2"))
            add_external("trigger_sf_tau", (cat_info.get_file("tau", "tau.json.gz"), "v2"))

            add_external("trigger_sf", Ext(
                f"{central_hbt_dir}/AnalysisCore-{cclub_hash}.tar.gz",
                subpaths=DotDict(
                    muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ScaleFactors_Muon_Z_HLT_{year}_eta_pt_schemaV2.json.gz",  # noqa: E501
                    cross_muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossMuTauHlt.json.gz",
                    cross_electron=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossEleTauHlt.json.gz",
                    ditau_jet=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ditaujet_jetleg60_{year}.json.gz",  # noqa: E501
                    vbf_ditau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBF2tau_SF_{year}.json.gz",  # noqa: E501
                    vbf_e=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFEle_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
                    vbf_mu=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFMu_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
                    vbf_tau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFTau_JetSF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
                    vbf_incl=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFIncl_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
                    quadjet_jet=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ParkingHH_PNet1BTag0p20_BTag.json.gz",  # noqa: E501
                    quadjet_tau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ParkingHH_PNet1BTag0p20_L1HTTau.json.gz",  # noqa: E501
                    # TODO: MET and AK8 for boosted tautau, not used in analysis for now
                    # met=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/METTrigger_SFs_run3_{tau_pog_era_cclub}.json.gz",  # noqa: E501
                    # ak8=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/Trigger_SF_{year}_Ak8_Pnet_HLT_pT_mSD.json.gz",  # noqa: E501

                ),
                version="v2",
            ))
    # TODO:2025 onwards not available
    elif year == 2025:
        add_external("tau_sf", (cat_info.get_file("tau", "tau.json.gz"), "v1"))

        tau_pog_era_cclub = f"{year}fullYear"
        cclub_postfix = "fullYear"

        add_external("trigger_sf_single_e", (cat_info.get_file("egm", "electronHlt.json.gz"), "v2"))
        add_external("trigger_sf_tau", (cat_info.get_file("tau", "tau.json.gz"), "v2"))

        # add_external("trigger_sf", Ext(
        #     f"{central_hbt_dir}/AnalysisCore-{cclub_hash}.tar.gz",
        #     subpaths=DotDict(
        #         muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ScaleFactors_Muon_Z_HLT_{year}_eta_pt_schemaV2.json.gz",  # noqa: E501
        #         cross_muon=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossMuTauHlt.json.gz",
        #         cross_electron=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/CrossEleTauHlt.json.gz",
        #         ditau_jet=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ditaujet_jetleg60_{year}.json.gz",  # noqa: E501
        #         vbf_ditau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBF2tau_SF_{year}.json.gz",  # noqa: E501
        #         vbf_e=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFEle_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
        #         vbf_mu=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFMu_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
        #         vbf_tau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFTau_JetSF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
        #         vbf_incl=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/VBFIncl_SF_{year}_{cclub_postfix}.json.gz",  # noqa: E501
        #         quadjet_jet=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ParkingHH_PNet1BTag0p20_BTag.json.gz",  # noqa: E501
        #         quadjet_tau=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/ParkingHH_PNet1BTag0p20_L1HTTau.json.gz",  # noqa: E501
        #         # TODO: MET and AK8 for boosted tautau, not used in analysis for now
        #         # met=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/METTrigger_SFs_run3_{tau_pog_era_cclub}.json.gz",  # noqa: E501
        #         # ak8=f"{trigger_sf_internal_subpath}/{tau_pog_era_cclub}/Trigger_SF_{year}_Ak8_Pnet_HLT_pT_mSD.json.gz",  # noqa: E501

        #     ),
    #     version="v2",
        # ))
    else:
        assert False

    ################################################################################################
    # reductions
    ################################################################################################

    # target file size after MergeReducedEvents in MB
    cfg.x.reduced_file_size = 512.0

    # columns to keep after certain steps
    cfg.x.keep_columns = DotDict.wrap({
        # ! note that this set is used by the cf_default reducer
        "cf.ReduceEvents": {
            # mandatory
            ColumnCollection.MANDATORY_COFFEA,
            # event info
            # none
            # object info
            "Jet.{pt,eta,phi,mass,hadronFlavour,puId,hhbtag,btag*,chHEF,neHEF,chEmEF,neEmEF,muEF,chMultiplicity,neMultiplicity}",  # noqa: E501
            "HHBJet.{pt,eta,phi,mass,hadronFlavour,puId,hhbtag,btag*}",
            "NonHHBJet.{pt,eta,phi,mass,hadronFlavour,puId,hhbtag,btag*}",
            "VBFJet.{pt,eta,phi,mass,hadronFlavour,puId,hhbtag,btag*}",
            "FatJet.*",
            "SubJet{1,2}.*",
            "Electron.*", *skip_column("Electron.{track_cov,gsf}*"),
            "Muon.*", skip_column("Muon.track_cov*"),
            "Tau.*", skip_column("Tau.track_cov*"),
            f"{cfg.x.met_name}.{{pt,phi,ptUnclustered*,phiUnclustered*,significance,covXX,covXY,covYY}}",
            # variations created during met phi calibration and that are not registered shifts to the selector
            f"{cfg.x.met_name}.{{pt,phi}}_{{unsmeared,metphi_*,minbias_xs_*}}",
            "PV.npvs",
            # keep all columns added during selection and reduction, but skip cutflow features
            ColumnCollection.ALL_FROM_SELECTOR,
            ColumnCollection.ALL_FROM_REDUCER,
            skip_column("cutflow.*"),
        },
        "cf.MergeSelectionMasks": {
            "cutflow.*",
        },
        "cf.UniteColumns": {
            # all columns except for shifts
            "all": {
                "*",
                *skip_column("*_{up,down}"),
            },

            # columns for typical dnn training
            "dnn": {
                ColumnCollection.MANDATORY_COFFEA,
                "num_taus_iso", "leptons_os", "process_id", "channel_id", "*_weight*",
                "Electron.{eta,phi,pt,mass,charge}",
                "Muon.{eta,phi,pt,mass,charge}",
                "Tau.{eta,phi,pt,mass,charge,decayMode}",
                "HHBJet.{pt,eta,phi,mass,hhbtag,btag*}",
                "FatJet.{eta,phi,pt,mass}",
                f"{cfg.x.met_name}.{{pt,phi,covXX,covXY,covYY}}",
                "reg_dnn{,_moe}_nu{1,2}_p{x,y,z}",
                "reg_dnn_moe_*",
                "run3_dnn{,_moe}_*",
                "h_kinfit*.*_scale", "h_kinfit*.*.{pt,eta,phi,mass}",
                "vbf_dnn*",
                "nu_truth.*.*",
                *skip_column("*_{up,down}"),
            },

            # columns for dnn-based dy weight tests
            "dy_studies": {
                ColumnCollection.MANDATORY_COFFEA,
                "channel_id", "dy_weight", "vbf_dnn*",
                "keep_in_union", "gen_ll_{pt,pdgid}", "event_weight", "n_jet", "n_btag_pnet", "n_btag_pnet_hhb",
                "{ll,bb,llbb}_{pt,eta,phi,mass}", "{jet,lep}1_{pt,eta,phi}", "met_{pt,phi}",
            },
        },
    })

    ################################################################################################
    # weights
    ################################################################################################

    # configurations for all possible event weight columns as keys in an OrderedDict,
    # mapped to shift instances they depend on
    # (this info is used by weight producers)
    get_shifts = functools.partial(get_shifts_from_sources, cfg)
    cfg.x.event_weights = DotDict({
        "normalization_weight": [],
        "normalized_pu_weight": get_shifts("minbias_xs"),
        "normalized_isr_weight": get_shifts("isr"),
        "normalized_fsr_weight": get_shifts("fsr"),
        cfg.x.btag_default.weight_column: get_shifts(*(f"btag_{unc}" for unc in cfg.x.btag_unc_names)),
        "electron_id_weight": get_shifts("e_id"),
        "electron_reco_weight": get_shifts("e_reco"),
        "muon_id_weight": get_shifts("mu_id"),
        "muon_iso_weight": get_shifts("mu_iso"),
        "tau_weight": get_shifts(*(f"tau_{unc}" for unc in cfg.x.tau_unc_names)),
        "trigger_weight": get_shifts(*(f"trigger_{leg}" for leg in cfg.x.trigger_legs)),
    })

    if not cfg.x.pdf_via_hist:
        cfg.x.event_weights["normalized_pdf_weight"] = get_shifts("pdf")
    if not cfg.x.murmuf_via_hist:
        cfg.x.event_weights["normalized_murmuf_weight"] = get_shifts("murmuf")

    # define per-dataset event weights
    for dataset in cfg.datasets:
        if dataset.has_tag("ttbar"):
            dataset.x.event_weights = {"top_pt_weight": get_shifts("top_pt")}
        if dataset.has_tag("dy"):
            dataset.x.event_weights = {"dy_weight": get_shifts("dy_*")}

    cfg.x.shift_groups = {
        "jec": [
            shift_inst.name for shift_inst in cfg.shifts
            if shift_inst.has_tag("jec")
        ],
        "lepton_sf": [
            shift_inst.name for shift_inst in get_shifts("e_id", "e_reco", "mu_id", "mu_iso")
        ],
        "tec": [
            shift_inst.name for shift_inst in cfg.shifts
            if shift_inst.has_tag("tec")
        ],
        "eec": [
            shift_inst.name for shift_inst in cfg.shifts
            if shift_inst.has_tag("eec")
        ],
        "eer": [
            shift_inst.name for shift_inst in cfg.shifts
            if shift_inst.has_tag("eer")
        ],
        "btag_sf": [
            shift_inst.name for shift_inst in get_shifts(*(f"btag_{unc}" for unc in cfg.x.btag_unc_names))
        ],
        "pdf": [shift_inst.name for shift_inst in get_shifts("pdf")],
        "murmuf": [shift_inst.name for shift_inst in get_shifts("murmuf")],
        "pu": [shift_inst.name for shift_inst in get_shifts("minbias_xs")],
    }

    ################################################################################################
    # external configs: categories, met filters, triggers, variables
    ################################################################################################

    # add categories
    from hbt.config.categories import add_categories
    add_categories(cfg)

    # add variables
    from hbt.config.variables import add_variables
    add_variables(cfg)

    # add met filters
    from hbt.config.met_filters import add_met_filters
    add_met_filters(cfg)

    # add triggers
    if year == 2016:
        from hbt.config.triggers import add_triggers_2016
        add_triggers_2016(cfg)
    elif year == 2017:
        from hbt.config.triggers import add_triggers_2017
        add_triggers_2017(cfg)
    elif year == 2018:
        from hbt.config.triggers import add_triggers_2018
        add_triggers_2018(cfg)
    elif year == 2022:
        from hbt.config.triggers import add_triggers_2022
        add_triggers_2022(cfg)
    elif year == 2023:
        from hbt.config.triggers import add_triggers_2023
        add_triggers_2023(cfg)
    elif year == 2024:
        from hbt.config.triggers import add_triggers_2024
        add_triggers_2024(cfg)
    # TODO: placeholder for 2025 and 2026, since we don't have triggers yet, but we can use the 2024 ones for now
    elif year == 2025:
        from hbt.config.triggers import add_triggers_2025
        add_triggers_2025(cfg)
    elif year == 2026:
        from hbt.config.triggers import add_triggers_2025
        add_triggers_2025(cfg)
    else:
        raise False

    ################################################################################################
    # LFN settings
    ################################################################################################

    # custom method and sandbox for determining dataset lfns
    cfg.x.get_dataset_lfns = None
    cfg.x.get_dataset_lfns_sandbox = None

    # whether to validate the number of obtained LFNs in GetDatasetLFNs
    cfg.x.validate_dataset_lfns = limit_dataset_files is None and not sync_mode

    # custom lfn retrieval method in case the underlying campaign is custom uhh or rucio
    # (lfns will be locally accessible in either case)
    if (nano_creator := cfg.campaign.x("custom", {}).get("creator", None)):
        # check the nano creator and determine the postfix to be added to the fs names (see law_fs.cfg)
        if nano_creator == "uhh":
            # custom nano's, usually stored at desy, so no postfix required
            fs_postfix = ""
            # ammend when located on CERN resources
            if not force_desy_resources and env_is_cern:
                fs_postfix = "_eos"
        elif nano_creator == "rucio":
            # rucio nano's, stored on cern eos, so postfix _eos required
            fs_postfix = "_desy"
            if not force_desy_resources and env_is_cern:
                fs_postfix = "_cern"
        else:
            raise ValueError(f"unsupported custom campaign creator: {nano_creator}")

        def get_dataset_lfns(
            dataset_inst: od.Dataset,
            shift_inst: od.Shift,
            dataset_key: str,
        ) -> list[str]:
            # destructure dataset_key into parts and create the store path
            # note: this path goes up to the campaign version but _not_ the directory numbering scheme
            store_path = CMSDatasetInfo.from_key(dataset_key).store_path.lstrip("/")

            # lookup file systems to use
            fs = f"wlcg_fs_{cfg.campaign.x.custom['name']}{fs_postfix}"
            local_fs = f"local_fs_{cfg.campaign.x.custom['name']}{fs_postfix}"

            # determine the fs of the lfn base directory, local or remote
            dir_cls = law.wlcg.WLCGDirectoryTarget
            if law.config.has_section(local_fs):
                base = law.target.file.remove_scheme(law.config.get_expanded(local_fs, "base"))
                if os.path.exists(base):
                    dir_cls = law.LocalDirectoryTarget
                    fs = local_fs

            # create the lfn base
            lfn_base = dir_cls(store_path, fs=fs)

            def _collect_root_files(base):
                # files directly here?
                files = [
                    "/" + base.child(basename, type="f").path.lstrip("/")
                    for basename in base.listdir(pattern="*.root")
                ]
                if files:
                    return files
                # otherwise descend into numeric subdirectories
                lfns = []
                for d in base.listdir():
                    if d.isnumeric():
                        lfns.extend(_collect_root_files(base.child(d, type="d")))
                return lfns
            # determine sub directories with numbering scheme
            if nano_creator == "uhh":
                # custom nanos are always put into a single directory named "0"
                lfn_num_bases = [lfn_base.child("0", type="d")]
                # loop though files and interpret paths as lfns
                lfns = sum((
                    [
                        "/" + lfn_num_base.child(basename, type="f").path.lstrip("/")
                        for basename in lfn_num_base.listdir(pattern="*.root")
                    ]
                    for lfn_num_base in lfn_num_bases
                ), [])
            else:  # rucio
                # dataset structure changes
                lfns = _collect_root_files(lfn_base)

            if (broken_files := dataset_inst.get_info(shift_inst.name).x("broken_files", [])):
                lfns = set(lfns) - set(broken_files)

            return sorted(lfns)

        # define the lfn retrieval function
        cfg.x.get_dataset_lfns = get_dataset_lfns

        # define a custom sandbox
        cfg.x.get_dataset_lfns_sandbox = dev_sandbox("bash::$HBT_BASE/sandboxes/venv_hbt.sh")

        # define custom remote fs's to look at during lfn itertation when reading files
        cfg.x.get_dataset_lfns_remote_fs = lambda dataset_inst: [
            f"local_fs_{cfg.campaign.x.custom['name']}{fs_postfix}",
            f"wlcg_fs_{cfg.campaign.x.custom['name']}{fs_postfix}",
        ]

    ################################################################################################
    # MC splitting settings
    ################################################################################################

    if split_2024_mc:
        # for details see https://gist.github.com/riga/5aad795980919d23ea6b7df0502a999b
        if year not in {2024, 2025, 2026}:
            raise ValueError(f"MC splitting is not supported in {year}")

        _splitter = None

        def get_nano_filter_config(task, target) -> tuple[Callable[[ak.Array], np.ndarray], set[str]] | None:
            # skip for data
            if task.dataset_inst.is_data:
                return None

            # define splitting function and required column names for mc
            def nano_filter_func(events: ak.Array) -> ak.Array | np.ndarray:
                nonlocal _splitter
                if _splitter is None:
                    from columnflow.util import load_correction_set
                    splitter_path = law.util.rel_path(__file__, "data", "mc_event_splitter.json.gz")
                    _splitter = load_correction_set(splitter_path)["mc_event_splitter"]
                return _splitter.evaluate(events.event) == year

            columns = {"event"}

            return nano_filter_func, columns

        # register on config to be picked up by ChunkedIOMixin's
        cfg.x.get_nano_filter_config = get_nano_filter_config

    return cfg
