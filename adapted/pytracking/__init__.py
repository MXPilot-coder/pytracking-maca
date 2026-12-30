from pytracking.libs import TensorList, TensorDict
import pytracking.libs.complex as complex
import pytracking.libs.operation as operation
import pytracking.libs.fourier as fourier
import pytracking.libs.dcf as dcf
import pytracking.libs.optimization as optimization


def run_tracker(tracker_name, tracker_param, run_id=None, dataset_name='otb', sequence=None, debug=0, threads=0,
                visdom_info=None):
    from pytracking.run_tracker import run_tracker as _run_tracker
    globals()['run_tracker'] = _run_tracker
    return _run_tracker(tracker_name, tracker_param, run_id, dataset_name, sequence, debug, threads, visdom_info)


def run_webcam(tracker_name, tracker_param, debug=None, visdom_info=None):
    from pytracking.run_webcam import run_webcam as _run_webcam
    globals()['run_webcam'] = _run_webcam
    return _run_webcam(tracker_name, tracker_param, debug, visdom_info)
