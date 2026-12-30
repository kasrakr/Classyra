"""A dataset, split and architecture, checked before anything is trained."""

from classyra.dl import registry
from classyra.ml.problem import Problem, refuse
from classyra.prep import catalog

import numpy as np


class DeepProblem(Problem):
    def _model(self, key: str):
        return registry.require(key)

    def _check(self) -> None:
        m = self.model
        if m.modality != self.modality:
            raise refuse(f"{m.name} reads {m.modality} data, not {self.modality}.")
        if self.task not in m.tasks:
            raise refuse(f"{m.name} does not support {self.task} tasks.")
        if self.imbalance not in ("none", "class_weight", "oversample", "undersample"):
            raise refuse("Unknown imbalance option.")
        if self.imbalance in ("oversample", "undersample") and self.multilabel:
            raise refuse("Random over- and undersampling are defined for single-label tasks only.")
        if not self.multilabel:
            present = np.unique(self.y[self.rows["train"]])
            if len(present) < 2:
                raise refuse("The training rows contain only one class.")
            if len(present) < len(self.classes):
                self.warnings.append(f"{len(self.classes) - len(present)} class(es) have no training row, "
                                     "so the model cannot learn them.")
        if self.data.kind == "fashionpedia":
            self._check_groups()

    def _check_groups(self) -> None:
        """Instances cut from one photograph must never be on two sides of a split."""
        group = self.data.samples["group_key"].to_numpy()
        seen: set = set()
        for rows in self.rows.values():
            here = set(group[rows])
            if seen & here:
                raise refuse("This split puts instances of one source image in different parts. Make a new split.")
            seen |= here

    def _image_setup(self) -> None:
        from classyra.services import preprocessing

        s = catalog.by_id(self.steps)
        self.augment = s["augment"]["enabled"]
        self.size = s["resize"]["params"]["size"]
        self.load = preprocessing._Images(self.data, s["input"]["params"])

    @property
    def outputs(self) -> int:
        return 1 if self.task == "binary" else len(self.classes)
