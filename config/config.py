import json
import os
try:
    from configparser import ConfigParser as CfgParser
except ImportError:
    from ConfigParser import ConfigParser as CfgParser

USE_JSON = True

class LoadDataFromJson:
    json_path = os.path.join(os.getcwd(), 'config', 'config.json')
    with open (json_path, 'r') as fileIn:
        config = json.load(fileIn)
        file = config.get("file")
        attributes = config.get("attributes")
        color = config.get("color")

class LoadDataFromIni:
    ini_path = os.path.join(os.getcwd(), 'config', 'config.ini')
    print(ini_path)
    with open (ini_path, 'r') as fileIn:
        config = CfgParser()
        config.read(ini_path)
        #file = config.get("FILE")
        #attributes = config.get("PROGRAM")
        #color = config.get("MISC")

if USE_JSON:
    conf = LoadDataFromJson()
else:
    conf = LoadDataFromIni().config

class Path:
    '''
    Path variables for the program
    '''
    if isinstance(conf, LoadDataFromJson):
        UTILSDIR            = conf.file['UTILSDIR']
        MODELDIR            = conf.file['MODELDIR']
        WEIGHTS             = conf.file['WEIGHTS']
        CFG                 = conf.file['CFG']
        LABELSDIR           = conf.file['LABELSDIR']
        COCONAMES           = conf.file['COCONAMES']
        DASHBOARD_FILENAME  = conf.file['DASHBOARD_FILENAME']
        FOLDERNAME          = conf.file['FOLDERNAME']
        VIDEONAME           = conf.file['VIDEONAME']
        TEMP_DIR            = conf.file['TEMP_DIR']

        CFG_ABS_PATH        = os.path.join(os.getcwd(), UTILSDIR, MODELDIR, CFG)
        WEIGHT_ABS_PATH     = os.path.join(os.getcwd(), UTILSDIR, MODELDIR, WEIGHTS)
        LABELS_ABS_PATH     = os.path.join(os.getcwd(), UTILSDIR, LABELSDIR, COCONAMES)
        DASHBOARD_PATH      = os.path.join(os.getcwd(), TEMP_DIR, DASHBOARD_FILENAME)
        LOG_PATH            = os.path.join(os.getcwd(), TEMP_DIR, "log.txt")

    if isinstance(conf, LoadDataFromIni):
        UTILSDIR            = conf['FILE']['UTILSDIR']
        MODELDIR            = conf['FILE']['MODELDIR']
        WEIGHTS             = conf['FILE']['WEIGHTS']
        CFG                 = conf['FILE']['CFG']
        LABELSDIR           = conf['FILE']['LABELSDIR']
        COCONAMES           = conf['FILE']['COCONAMES']
        DASHBOARD_FILENAME  = conf['FILE']['DASHBOARD_FILENAME']
        FOLDERNAME          = conf['FILE']['FOLDERNAME']
        VIDEONAME           = conf['FILE']['VIDEONAME']
        TEMP_DIR            = conf['FILE']['TEMP_DIR']

        CFG_ABS_PATH        = os.path.join(os.getcwd(), UTILSDIR, MODELDIR, CFG)
        WEIGHT_ABS_PATH     = os.path.join(os.getcwd(), UTILSDIR, MODELDIR, WEIGHTS)
        LABELS_ABS_PATH     = os.path.join(os.getcwd(), UTILSDIR, LABELSDIR, COCONAMES)
        DASHBOARD_PATH      = os.path.join(os.getcwd(), TEMP_DIR, DASHBOARD_FILENAME)
        LOG_PATH            = os.path.join(os.getcwd(), TEMP_DIR, "log.txt")

class Attributes:
    '''
    Attribute variables for the program
    '''
    if isinstance(conf, LoadDataFromJson):
        CAMERA_FLAG: bool       = conf.attributes['CAMERA_FLAG']
        CAMERA_ID: int          = conf.attributes['CAMERA_ID']
        THREAD: bool            = conf.attributes['THREAD']
        NMS_THRESHOLD: float    = conf.attributes['NMS_THRESHOLD']
        MIN_CONFIDENCE: float   = conf.attributes['MIN_CONFIDENCE']
        DASHBOARD_FLAG: bool    = conf.attributes['DASHBOARD_FLAG']
        LOGGING: bool           = True #conf.attributes['LOGGING']
        WIDTH: int              = conf.attributes['WIDTH']
        HEIGHT: int             = conf.attributes['HEIGHT']
        DISTANCE: float         = conf.attributes['DISTANCE']

    if isinstance(conf, LoadDataFromIni):
        CAMERA_FLAG: bool       = conf['PROGRAM']['CAMERA_FLAG']
        CAMERA_ID: int          = conf['PROGRAM']['CAMERA_ID']
        THREAD: bool            = conf['PROGRAM']['THREAD']
        NMS_THRESHOLD: float    = conf['PROGRAM']['NMS_THRESHOLD']
        MIN_CONFIDENCE: float   = conf['PROGRAM']['MIN_CONFIDENCE']
        DASHBOARD_FLAG: bool    = conf['PROGRAM']['DASHBOARD_FLAG']
        LOGGING: bool           = conf['PROGRAM']['LOGGING']
        WIDTH: int              = conf['PROGRAM']['WIDTH']
        HEIGHT: int             = conf['PROGRAM']['HEIGHT']
        DISTANCE: float         = conf['PROGRAM']['DISTANCE']

class Colors:
    '''
    Color variables for the program
    '''
    if isinstance(conf, LoadDataFromJson):
        GREEN: list     = conf.color["bgr"]['GREEN']
        RED: list       = conf.color["bgr"]['RED']
        YELLOW: list    = conf.color["bgr"]['YELLOW']
        ORANGE: list    = conf.color["bgr"]['ORANGE']
        BLUE: list      = conf.color["bgr"]['BLUE']
        GREY: list      = conf.color["bgr"]['GREY']
        BLACK: list     = conf.color["bgr"]['BLACK']
        WHITE: list     = conf.color["bgr"]['WHITE']
        RED_DB: list    = conf.color["hex"]['RED_DB']
        GREEN_DB: list  = conf.color["hex"]['GREEN_DB']

    if isinstance(conf, LoadDataFromIni):
        GREEN: list     = conf['MISC']['GREEN']
        RED: list       = conf['MISC']['RED']
        YELLOW: list    = conf['MISC']['YELLOW']
        ORANGE: list    = conf['MISC']['ORANGE']
        BLUE: list      = conf['MISC']['BLUE']
        GREY: list      = conf['MISC']['GREY']
        BLACK: list     = conf['MISC']['BLACK']
        WHITE: list     = conf['MISC']['WHITE']
        RED_DB: list    = conf['MISC']['RED_DB']
        GREEN_DB: list  = conf['MISC']['GREEN_DB']

class Config(Path, Attributes, Colors):
    def __init__(self) -> None:
        super().__init__()

if __name__ == "__main__":
    pass
    # print(Attributes.CAMERA_FLAG)