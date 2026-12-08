import logging
import os
import sys
from datetime import datetime, timedelta, timezone

class Logger(object):
    """`Logger` is a simple encapsulation of python logger.
    """

    def __init__(self, filename):
        """Initializes a new `Logger` instance."""
        self.log_file = filename
        dir_name = os.path.dirname(filename)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)

        self.logger = logging.getLogger(filename)
        self.logger.setLevel(logging.DEBUG)
        
        formatter = logging.Formatter('%(asctime)s.%(msecs)03d: %(message)s',
                                      datefmt='%Y-%m-%d %H:%M:%S')
        
        def beijing_time_converter(sec, what=None):
            tz = timezone(timedelta(hours=8))
            return datetime.fromtimestamp(sec, tz).timetuple()

        formatter.converter = beijing_time_converter

        # write into file
        fh = logging.FileHandler(filename, 'a', encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)

        # show on console
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)

        # add to Handler
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

    def _flush(self):
        for handler in self.logger.handlers:
            handler.flush()

    def debug(self, message):
        self.logger.debug(message)
        self._flush()

    def info(self, message):
        self.logger.info(message)
        self._flush()

    def warning(self, message):
        self.logger.warning(message)
        self._flush()

    def error(self, message):
        self.logger.error(message)
        self._flush()

    def critical(self, message):
        self.logger.critical(message)
        self._flush()

    def exception(self, message):
        self.logger.exception(message)
        self._flush()
