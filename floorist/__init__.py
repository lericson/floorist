import logging

# Want this to happen early because of import-time log calls.
if not logging.root.handlers:
    import logcolor  # type: ignore
    logcolor.basic_config()
