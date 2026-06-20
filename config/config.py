import json
import os
try:
    from configparser import ConfigParser as CfgParser
except ImportError:
    from ConfigParser import ConfigParser as CfgParser

class LoadDataFromIni:
    ini_path = os.path.join(os.getcwd(), 'config', 'config.ini')

    if os.path.exists(ini_path):
        with open (ini_path, 'r') as fileIn:
            config = CfgParser()
            config.read(ini_path)
    else:
        print(f"WARNING: Config file not found: {ini_path}")

conf = LoadDataFromIni().config

# Helper Method
def get_str(section, key, default=""):
    return conf.get(section, key, fallback=default)


def get_int(section, key, default=0):
    return conf.getint(section, key, fallback=default)


def get_float(section, key, default=0.0):
    return conf.getfloat(section, key, fallback=default)


def get_bool(section, key, default=False):
    return conf.getboolean(section, key, fallback=default)


def get_list(section, key, default=None):
    if default is None:
        default = []

    try:
        value = conf.get(
            section,
            key,
            fallback=json.dumps(default)
        )
        return json.loads(value)

    except Exception:
        return default

class Path:
    """
    Path variables for the program
    """

    UTILSDIR = get_str("FILE", "UTILSDIR")
    MODELDIR = get_str("FILE", "MODELDIR")
    WEIGHTS = get_str("FILE", "WEIGHTS")
    CFG = get_str("FILE", "CFG")
    LABELSDIR = get_str("FILE", "LABELSDIR")
    COCONAMES = get_str("FILE", "COCONAMES")
    DASHBOARD_FILENAME = get_str("FILE", "DASHBOARD_FILENAME")
    FOLDERNAME = get_str("FILE", "FOLDERNAME")
    VIDEONAME = get_str("FILE", "VIDEONAME")
    TEMP_DIR = get_str("FILE", "TEMP_DIR")

    CFG_ABS_PATH = os.path.join(os.getcwd(), UTILSDIR, MODELDIR, CFG)
    WEIGHT_ABS_PATH = os.path.join(os.getcwd(), UTILSDIR, MODELDIR, WEIGHTS)
    LABELS_ABS_PATH = os.path.join(os.getcwd(), UTILSDIR, LABELSDIR, COCONAMES)
    DASHBOARD_PATH = os.path.join(os.getcwd(), TEMP_DIR, DASHBOARD_FILENAME)
    LOG_PATH = os.path.join(os.getcwd(), TEMP_DIR, "log.txt")

class Attributes:
    """
    Attribute variables for the program
    """

    CAMERA_FLAG = get_bool("PROGRAM", "CAMERA_FLAG", False)
    CAMERA_ID = get_int("PROGRAM", "CAMERA_ID", 0)
    THREAD = get_bool("PROGRAM", "THREAD", False)
    NMS_THRESHOLD = get_float("PROGRAM", "NMS_THRESHOLD", 0.4)
    MIN_CONFIDENCE = get_float("PROGRAM", "MIN_CONFIDENCE", 0.5)
    DASHBOARD_FLAG = get_bool("PROGRAM", "DASHBOARD_FLAG", False)
    LOGGING = get_bool("PROGRAM", "LOGGING", False )
    WIDTH = get_int("PROGRAM","WIDTH", 640)
    HEIGHT = get_int("PROGRAM", "HEIGHT", 480)
    DISTANCE = get_float("PROGRAM", "DISTANCE", 0.0)

class Colors:
    """
    Color variables for the program
    """

    GREEN = get_list("MISC", "GREEN", [0, 255, 0])
    RED = get_list("MISC", "RED", [0, 0, 255])
    YELLOW = get_list("MISC", "YELLOW", [0, 255, 255])
    ORANGE = get_list("MISC", "ORANGE", [0, 165, 255])
    BLUE = get_list("MISC", "BLUE", [255, 0, 0])
    GREY = get_list("MISC", "GREY", [128, 128, 128])
    BLACK = get_list("MISC", "BLACK", [0, 0, 0])
    WHITE = get_list("MISC", "WHITE", [255, 255, 255])
    RED_DB = get_list("MISC", "RED_DB", [0, 0, 255])
    GREEN_DB = get_list("MISC", "GREEN_DB", [0, 255, 0])

class Config(Path, Attributes, Colors):
    pass

if __name__ == "__main__":
    pass
    # print(Attributes.CAMERA_FLAG)