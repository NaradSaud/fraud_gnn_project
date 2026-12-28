"""Named errors. A good name tells you what went wrong before you read the details."""


class ProjectError(Exception):
    """Parent of all our own errors. `except ProjectError` catches every one of them."""


class ConfigurationError(ProjectError):
    """A setting is wrong, or a file or service can't be found."""


class DataIngestionError(ProjectError):
    """The data could not be written to MongoDB or read from it."""


class DataValidationError(ProjectError):
    """The data breaks a rule, for example too many negative amounts."""


class DataLeakageError(ProjectError):
    """Information from the future reached the past. The results would be wrong."""


class StageOrderError(ProjectError):
    """An earlier stage has to run first."""


class ModelTrainingError(ProjectError):
    """A model could not be trained."""
