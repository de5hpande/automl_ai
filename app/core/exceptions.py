class MegagonError(Exception):
    """Base class for expected application errors."""

    code = "application_error"


class DatasetReadError(MegagonError):
    """A dataset could not be opened or parsed."""

    code = "dataset_read_error"




if __name__ == "__main__":
    error = DatasetReadError("Choose a CSV or XLSX file.")
    print(error.code, str(error), sep=" | ")