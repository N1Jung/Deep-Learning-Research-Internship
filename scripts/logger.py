import logging
import time

HEADER = '\033[95m'
BLUE = '\033[94m'
CYAN = '\033[96m'
GREEN = '\033[92m'
WARNING = '\033[93m'
FAIL = '\033[91m'
ENDC = '\033[0m'
BOLD = '\033[1m'
UNDERLINE = '\033[4m'

    
class CustomFormatter(logging.Formatter):
    """
    Custom formatter used in logging
    """

    time = BLUE + "%(asctime)s" + ENDC
    id = HEADER + "%(name)s" + ENDC
    format = "[" + time + "]" + " -- " + id + " -- "
    log_level_and_message = "%(levelname)s -- %(message)s"

    FORMATS = {
        logging.DEBUG: format + log_level_and_message,
        logging.INFO: format + GREEN + log_level_and_message + ENDC,
        logging.WARNING: format + WARNING + log_level_and_message + ENDC,
        logging.ERROR: format + FAIL + log_level_and_message + ENDC,
        logging.CRITICAL: format + BOLD + FAIL + log_level_and_message + ENDC
    }

    def format(self, record):
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, "%H:%M:%S %d.%m.%Y")
        return formatter.format(record)
    
    
def create_logger(name: str):
    """
    Creates a logger with a name
    
    Args
    ----
    name: str
        The name of the logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = CustomFormatter()
    formatter.converter = time.gmtime
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger
