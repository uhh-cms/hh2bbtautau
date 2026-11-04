# coding: utf-8

"""
Plotting tasks specific to the in-situ qcd estimation.
"""

from __future__ import annotations

import luigi
import law
import order as od

from columnflow.tasks.plotting import PlotShiftedVariables1D, PlotShiftedVariablesFromModel1D
from columnflow.hist_util import sum_hists_shift_aware
from columnflow.types import Any

from hbt.tasks.base import HBTTask
from hbt.hist_hooks.qcd_in_situ import DATA_CR_PROCESS, IN_SITU_FLOOR


class InSituQCDPlotMixin:
    """
    Mixin for plotting tasks whose histograms contain the processes created by the "qcd_in_situ" hist hook (data copy
    and background copies of the qcd control region). It adds two things to the columnflow plotting flow:

      - processes created by hist hooks have no datasets and would otherwise be reduced to their nominal shape before
        plotting (or, for the model-based task, before the nuisance parameters are expanded), which drops the shifted
        templates filled by the hook; the copies and the qcd process are registered with the shifts of the mc
        processes and the transfer factor shift instead,
      - right before merging configs, the copies are merged into a single qcd process as combine does when evaluating
        the group: data copy minus background copies, floored per bin. The copies arrive positive from the hook, and
        the frozen factor of -1 of the datacard is a free rate parameter that is not applied by any plotting task, so
        the subtraction is done explicitly here.
    """

    qcd_in_situ_merge = luigi.BoolParameter(
        default=True,
        significant=False,
        description="merge the control region copies into one qcd process; default: True",
    )
    qcd_in_situ_floor = luigi.FloatParameter(
        default=IN_SITU_FLOOR,
        significant=False,
        description=f"strictly positive floor applied per bin to the merged qcd process; default: {IN_SITU_FLOOR}",
    )
    qcd_in_situ_target = luigi.Parameter(
        default="qcd",
        significant=False,
        description="name of the config process receiving the merged in-situ estimate; default: qcd",
    )

    def get_config_process_map(self):
        config_process_map, process_shift_map = super().get_config_process_map()

        # register the shifts filled by hist hooks for processes without datasets: the control region copies and the
        # qcd process itself (also filled by the a-priori qcd hook) receive all shifts of the mc processes plus the
        # transfer factor shift
        for config_inst in self.config_insts:
            mc_shifts = set()
            for process_info in config_process_map[config_inst].values():
                mc_shifts |= set(process_info["config_shifts"])
            tf_shifts = {
                shift_inst.name
                for shift_inst in config_inst.shifts
                if shift_inst.name in {"qcd_tf_up", "qcd_tf_down"}
            }
            for proc_inst in config_inst.processes:
                if proc_inst.name in process_shift_map:
                    continue
                if proc_inst.has_tag("qcd_cr") or proc_inst.name == self.qcd_in_situ_target:
                    process_shift_map[proc_inst.name] = mc_shifts | tf_shifts

        return config_process_map, process_shift_map

    def update_hists_before_config_merging(
        self,
        hists: dict[od.Config, dict[od.Process, Any]],
        category_name: str,
        variable_name: str,
    ) -> dict[od.Config, dict[od.Process, Any]]:
        import numpy as np

        # the base task applies --merge-processes (model-based task only) at the end of its implementation, which
        # would drop the control region copies as they are not contained in any merge target; so run the base
        # implementation without merging, merge the copies into the qcd process, and apply the process merging after
        merge_processes = tuple(getattr(self, "merge_processes", None) or ())
        if merge_processes:
            self.merge_processes = ()
        try:
            hists = super().update_hists_before_config_merging(
                hists=hists,
                category_name=category_name,
                variable_name=variable_name,
            )
        finally:
            if merge_processes:
                self.merge_processes = merge_processes
        if not self.qcd_in_situ_merge:
            return self._merge_processes(hists, merge_processes)

        for config_inst, proc_hists in hists.items():
            data_proc = config_inst.get_process(DATA_CR_PROCESS, default=None)
            if data_proc is None or data_proc not in proc_hists:
                n_copies = sum(1 for p in proc_hists if p.has_tag("qcd_cr"))
                if n_copies:
                    self.logger.warning(
                        f"no '{DATA_CR_PROCESS}' histogram found in config '{config_inst.name}' for category "
                        f"'{category_name}', the {n_copies} control region copies are kept unmerged",
                    )
                continue

            # collect the copies, negating the background copies
            parts = [proc_hists[data_proc]]
            for proc_inst, h in proc_hists.items():
                if proc_inst == data_proc or not proc_inst.has_tag("qcd_cr"):
                    continue
                h_neg = h.copy()
                h_neg.view(flow=True).value[...] *= -1.0
                parts.append(h_neg)

            # sum (missing shift bins are filled with nominal values) and apply the floor
            qcd_hist = sum_hists_shift_aware(parts)
            values = qcd_hist.view(flow=True).value
            n_floored = int(np.sum(values < self.qcd_in_situ_floor))
            if n_floored:
                self.logger.info(
                    f"in-situ qcd estimate in category '{category_name}': {n_floored} bin(s) (incl. shifts) below "
                    f"{self.qcd_in_situ_floor} floored, total deficit "
                    f"{float(np.sum(np.maximum(self.qcd_in_situ_floor - values, 0.0))):.3f}",
                )
            values[...] = np.maximum(values, self.qcd_in_situ_floor)

            # rebuild the process dict, inserting the qcd process at the position of the data copy and dropping the
            # background copies
            qcd_proc = config_inst.get_process(self.qcd_in_situ_target)
            new_hists = {}
            for proc_inst, h in proc_hists.items():
                if proc_inst == data_proc:
                    new_hists[qcd_proc] = (
                        sum_hists_shift_aware([proc_hists[qcd_proc], qcd_hist])
                        if qcd_proc in proc_hists
                        else qcd_hist
                    )
                elif proc_inst == qcd_proc or proc_inst.has_tag("qcd_cr"):
                    continue
                else:
                    new_hists[proc_inst] = h
            hists[config_inst] = new_hists

        return self._merge_processes(hists, merge_processes)

    def _merge_processes(
        self,
        hists: dict[od.Config, dict[od.Process, Any]],
        merge_processes: tuple[str],
    ) -> dict[od.Config, dict[od.Process, Any]]:
        """
        Same as the process merging of the base task: every process in *merge_processes* collects the histograms of
        all processes it contains; processes not contained in any target are dropped. Control region copies are
        skipped as targets since they were merged into the qcd process already.
        """
        if not merge_processes:
            return hists

        for config_inst, proc_hists in hists.items():
            orig_hists = dict(proc_hists)
            new_hists = {}
            for proc_name in merge_processes:
                proc_inst = config_inst.get_process(proc_name, default=None)
                if proc_inst is None or proc_inst.has_tag("qcd_cr"):
                    continue
                parts = []
                for _proc_inst in list(orig_hists):
                    if _proc_inst == proc_inst or proc_inst.has_process(_proc_inst, deep=True):
                        parts.append(orig_hists.pop(_proc_inst))
                if parts:
                    new_hists[proc_inst] = sum_hists_shift_aware(parts)
            if orig_hists:
                self.logger.info(
                    f"processes not contained in any merge target and dropped in config '{config_inst.name}': "
                    f"{','.join(p.name for p in orig_hists)}",
                )
            hists[config_inst] = new_hists

        return hists


class PlotShiftedVariablesInSitu1D(HBTTask, InSituQCDPlotMixin, PlotShiftedVariables1D):
    """
    Same as cf.PlotShiftedVariables1D (nominal and shifted shapes for the requested --shift-sources), with the
    control region copies of the in-situ qcd estimation merged into one qcd process and their shifted templates kept.
    """


class PlotShiftedVariablesFromModelInSitu1D(HBTTask, InSituQCDPlotMixin, PlotShiftedVariablesFromModel1D):
    """
    Same as cf.PlotShiftedVariablesFromModel1D (nominal shapes with the unpulled nuisance parameters of an inference
    model), with the control region copies of the in-situ qcd estimation merged into one qcd process after the
    nuisance expansion and their shifted templates kept.
    """
