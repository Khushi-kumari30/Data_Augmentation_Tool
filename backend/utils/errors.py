"""Errors whose messages are safe to show in the browser."""


class DatasetError(Exception):
    """A problem with the uploaded file or the chosen augmentation settings."""
