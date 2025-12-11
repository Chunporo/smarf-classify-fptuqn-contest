
from roboflow import Roboflow
rf = Roboflow(api_key="yKCrbggY9CMTaVtwJwJ0")
project = rf.workspace("autocar-yk3jf").project("object_detection-nz3dg")
version = project.version(7)
dataset = version.download("yolov8")