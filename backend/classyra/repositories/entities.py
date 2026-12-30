from classyra.db import models
from classyra.repositories.base import Repository


class DatasetRepository(Repository[models.Dataset]):
    model = models.Dataset


class DatasetVersionRepository(Repository[models.DatasetVersion]):
    model = models.DatasetVersion


class ModelDefinitionRepository(Repository[models.ModelDefinition]):
    model = models.ModelDefinition


class ExperimentRepository(Repository[models.Experiment]):
    model = models.Experiment


class ExperimentRunRepository(Repository[models.ExperimentRun]):
    model = models.ExperimentRun


class ArtifactRepository(Repository[models.ArtifactReference]):
    model = models.ArtifactReference
