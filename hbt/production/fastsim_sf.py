# coding: utf-8

"""
Custom FastSim scale factor production.
"""

from __future__ import annotations

import functools

import law

from columnflow.production import Producer, producer
from columnflow.util import maybe_import, load_correction_set
from columnflow.columnar_util import set_ak_column

ak = maybe_import("awkward")
np = maybe_import("numpy")


# helper
set_ak_column_f32 = functools.partial(set_ak_column, value_type=np.float32)


def gen_matched_sf(
    events: ak.Array,
    corrector,
    lepton: ak.Array,
    is_tau: bool = False,
) -> tuple[ak.Array, ak.Array]:
    """
    Evaluates *corrector* for the gen particle matched to *lepton*, which is expected to be a slice of a lepton
    collection with at most one object per event. Returns a mask of events with a valid match and the scale factor per
    event.
    """
    gen_idx = ak.firsts(lepton.genPartIdx)  # adds None for empty sublists
    has_genpart = gen_idx >= 0
    if is_tau:
        # the tau sf should only be applied if genPartFlav==5
        has_genpart = has_genpart & (ak.firsts(lepton.genPartFlav) == 5)
    has_genpart = ak.fill_none(has_genpart, False)

    if is_tau:
        # for genuine hadronic taus, the genPartIdx should point into the GenVisTau collection, which in turn holds a
        # reference to the GenPart, however, sometimes this is not true and there is a direct link to the GenPart
        # (the GenVisTau collection has max. ~3 entries, whereas a matching GenPart would have index >~10)
        points_to_vistau = has_genpart & ak.fill_none(gen_idx < ak.num(events.GenVisTau, axis=1), False)
        vistau_idx = ak.singletons(ak.mask(gen_idx, points_to_vistau))
        gen_idx = ak.where(points_to_vistau, ak.firsts(events.GenVisTau.genPartIdxMother[vistau_idx]), gen_idx)
        # the link to the mother GenPart can be missing (-1)
        has_genpart = has_genpart & ak.fill_none(gen_idx >= 0, False)

    safe_gen_idx = ak.singletons(ak.mask(gen_idx, has_genpart))  # removes None

    sf = corrector.evaluate(
        events.GenPart.pt[safe_gen_idx],
        events.GenPart.eta[safe_gen_idx],
        events.GenPart.phi[safe_gen_idx],
        events.GenPart.iso[safe_gen_idx],
    )

    return has_genpart, ak.firsts(sf)


@producer(
    uses={
        "channel_id",
        "{Electron,Muon,Tau}.genPartIdx",
        "Tau.genPartFlav",
        "GenPart.{pt,eta,phi,iso}",
        "GenVisTau.genPartIdxMother",
    },
    produces={
        "fastsim_weight", "fastsim_weight_{etau,mutau,tautau}",
    },
    # legs per channel as (collection, object index, corrector key)
    channel_legs={
        "etau": [("Electron", 0, "electron"), ("Tau", 0, "tau")],
        "mutau": [("Muon", 0, "muon"), ("Tau", 0, "tau")],
        "tautau": [("Tau", 0, "tau"), ("Tau", 1, "tau")],
    },
)
def fastsim_weights(
    self: Producer,
    events: ak.Array,
    **kwargs,
) -> ak.Array:
    """
    Producer for FastSim scale factors in the etau, mutau and tautau channels. The per-channel weights are 1 for events
    outside the channel, so the total weight is their product. Requires an external file in the config under
    ``fastsim_sf`` with entries ``electron``, ``muon`` and ``tau``, and the corresponding correction names in
    ``fastsim_sf_names``.
    """
    # compute the scale factor of each leg only once, as legs are shared between channels
    leg_sfs = {}
    for legs in self.channel_legs.values():
        for collection, index, corrector_key in legs:
            if (collection, index) in leg_sfs:
                continue
            leg_sfs[(collection, index)] = gen_matched_sf(
                events,
                self.fastsim_correctors[corrector_key],
                events[collection][:, index:index + 1],
                is_tau=(collection == "Tau"),
            )

    fastsim_weight = np.ones(len(events), dtype=np.float32)
    for channel_name, legs in self.channel_legs.items():
        channel_mask = events.channel_id == self.config_inst.channels.get(channel_name).id
        channel_weight = np.ones(len(events), dtype=np.float32)
        for collection, index, _ in legs:
            has_genpart, sf = leg_sfs[(collection, index)]
            channel_weight = channel_weight * ak.fill_none(ak.where(channel_mask & has_genpart, sf, 1.0), 1.0)

        events = set_ak_column_f32(events, f"fastsim_weight_{channel_name}", channel_weight)
        fastsim_weight = fastsim_weight * channel_weight

    events = set_ak_column_f32(events, "fastsim_weight", fastsim_weight)

    return events


@fastsim_weights.requires
def fastsim_weights_requires(self: Producer, task: law.Task, reqs: dict, **kwargs) -> None:
    if "external_files" in reqs:
        return

    from columnflow.tasks.external import BundleExternalFiles
    reqs["external_files"] = BundleExternalFiles.req(task)


@fastsim_weights.setup
def fastsim_weights_setup(
    self: Producer,
    task: law.Task,
    reqs: dict,
    inputs: dict,
    reader_targets: law.util.InsertableDict,
    **kwargs,
) -> None:
    bundle = reqs["external_files"]

    # load the correctors once
    self.fastsim_correctors = {
        key: load_correction_set(bundle.files.fastsim_sf[key])[correction_name]
        for key, correction_name in self.config_inst.x.fastsim_sf_names.items()
    }
