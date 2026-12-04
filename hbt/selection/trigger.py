# coding: utf-8

"""
Trigger selection methods.
"""

import functools

from columnflow.production import Producer, producer
from columnflow.selection import Selector, SelectionResult, selector
from columnflow.util import maybe_import
from columnflow.columnar_util import set_ak_column, optional_column as opt, ak_concatenate_safe

from hbt.util import IF_DATASET_IS_NOT_FASTSIM, stack_lvectors

np = maybe_import("numpy")
ak = maybe_import("awkward")


# helpers
set_ak_column_f32 = functools.partial(set_ak_column, value_type=np.float32)
set_ak_column_i32 = functools.partial(set_ak_column, value_type=np.int32)


@producer(
    uses={
        "{Electron,Muon,Tau,Jet}.{pt,eta,phi,mass}",
    },
    produces={
        "TrigObj.{pt,eta,phi,e,px,py,pz,id}",
    },
    exposed=False,
)
def emulated_trigobj(
    self: Producer,
    events: ak.Array,
    **kwargs,
) -> ak.Array:
    """
    Emulates trigger objects for fastsim datasets, which have no trigger information, from the offline leptons and
    jets, replacing the full TrigObj collection.
    """
    # note that the tau legs of the triggers in use are restricted in eta ("eta2p3" for the pnet-based triggers in
    # 2024, "eta2p1" for the deeptau-based triggers before), whereas the offline tau selection leaves this to the
    # trigger matching, so the cut is applied to the emulated objects here
    # (the vbf ditau trigger with "eta2p2" is disabled in fastsim, see trigger_selection)
    max_tau_eta = 2.3 if self.config_inst.campaign.x.year >= 2024 else 2.1
    taus = events.Tau[abs(events.Tau.eta) < max_tau_eta]
    trigobj = stack_lvectors([events.Electron, events.Muon, taus, events.Jet])
    trigobj_pdgids = ak.concatenate(
        [
            ak.full_like(events.Electron.pt, 11, dtype=np.int32),
            ak.full_like(events.Muon.pt, 13, dtype=np.int32),
            ak.full_like(taus.pt, 15, dtype=np.int32),
            ak.full_like(events.Jet.pt, 1, dtype=np.int32),
        ],
        axis=1,
    )

    events = set_ak_column_f32(events, "TrigObj", trigobj)
    events = set_ak_column_f32(events, "TrigObj.pt", trigobj.pt)
    events = set_ak_column_f32(events, "TrigObj.eta", trigobj.eta)
    events = set_ak_column_f32(events, "TrigObj.phi", trigobj.phi)
    events = set_ak_column_i32(events, "TrigObj.id", trigobj_pdgids)

    return events


@selector(
    uses={
        "run",
        "TrigObj.{id,pt,eta,phi}",
        IF_DATASET_IS_NOT_FASTSIM("TrigObj.filterBits"),
    },
    produces={
        "fired_trigger_ids",
    },
    # tags of triggers that are disabled in fastsim as their weights are pure scale factors (data / mc efficiency
    # ratios) which require an actual trigger decision (the quadjet trigger is emulated using data efficiencies)
    fastsim_disabled_trigger_tags={
        "cross_vbf", "cross_e_vbf", "cross_mu_vbf", "cross_tau_vbf", "cross_tau_tau_vbf",
    },
    exposed=True,
)
def trigger_selection(
    self: Selector,
    events: ak.Array,
    **kwargs,
) -> tuple[ak.Array, SelectionResult]:
    """
    HLT trigger path selection.
    """
    any_fired = False
    trigger_data = []
    trigger_ids = []

    # index of TrigObj's to repeatedly convert masks to indices
    index = ak.local_index(events.TrigObj)

    for trigger in self.config_inst.x.triggers:
        # skip the trigger if it does not apply to the dataset
        if callable(trigger.applies_to_dataset) and not trigger.applies_to_dataset(self.dataset_inst):
            continue

        # get bare decisions
        if self.dataset_inst.has_tag("fastsim"):
            # just let the legs do the work, except for disabled triggers
            fired = ak.full_like(
                events.event,
                not trigger.has_tag(self.fastsim_disabled_trigger_tags),
                dtype=bool,
            )
        else:
            fired = events.HLT[trigger.hlt_field] == 1
            if trigger.run_range:
                fired = fired & (
                    ((trigger.run_range[0] is None) | (trigger.run_range[0] <= events.run)) &
                    ((trigger.run_range[1] is None) | (trigger.run_range[1] >= events.run))
                )
        any_fired = any_fired | fired

        # get trigger objects for fired events per leg
        leg_masks = {}
        all_legs_match = True
        for key, leg in trigger.legs.items():
            # start with a True mask
            leg_mask = abs(events.TrigObj.id) >= 0
            # pdg id selection
            if leg.pdg_id is not None:
                leg_mask = leg_mask & (abs(events.TrigObj.id) == leg.pdg_id)
            # pt cut
            if leg.min_pt is not None:
                leg_mask = leg_mask & (events.TrigObj.pt >= leg.min_pt)
            # trigger bits match
            if leg.trigger_bits is not None and not self.dataset_inst.has_tag("fastsim"):
                # OR across exact bit matches themselves, AND between all decisions in the list of leg bits
                for bits in leg.trigger_bits:
                    leg_mask = leg_mask & ((events.TrigObj.filterBits & bits) == bits)
            leg_masks[key] = index[leg_mask]

            # at least one object must match this leg
            all_legs_match = all_legs_match & ak.any(leg_mask, axis=1)

        # final trigger decision
        fired_and_all_legs_match = fired & all_legs_match

        # store all intermediate results for subsequent selectors
        trigger_data.append((trigger, fired_and_all_legs_match, leg_masks))

        # store the trigger id
        ids = ak.where(fired_and_all_legs_match, np.float32(trigger.id), np.float32(np.nan))
        trigger_ids.append(ak.singletons(ak.nan_to_none(ids)))

    # store the fired trigger ids
    trigger_ids = ak_concatenate_safe(trigger_ids, axis=1)
    events = set_ak_column(events, "fired_trigger_ids", trigger_ids, value_type=np.int32)

    return events, SelectionResult(
        steps={
            "trigger": any_fired,
        },
        aux={
            "trigger_data": trigger_data,
        },
    )


@trigger_selection.init
def trigger_selection_init(self: Selector, **kwargs) -> None:
    super(trigger_selection, self).init_func(**kwargs)

    # full used columns
    self.uses |= {
        opt(trigger.name)
        for trigger in self.config_inst.x.triggers
        if not callable(trigger.applies_to_dataset) or trigger.applies_to_dataset(self.dataset_inst)
    }
