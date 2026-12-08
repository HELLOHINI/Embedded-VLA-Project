"""RGB object detection, annotation and live frame processing."""
import ast
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from scene_objects import OBJECT_POSITIONS

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
SMALL_OBJECTS = {"battery", "eraser"}
DEFECT_CLASS = "defect"
DETAIL_CLASSES = {"wood_cube", "eraser", "battery"}


@dataclass(frozen=True)
class DepthObservation:
    center: np.ndarray
    points: np.ndarray


class YoloSensor:
    def __init__(self, model, classes, confidence=None, *, include_defects=False):
        import onnxruntime as ort
        import yaml

        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
        self.names=yaml.safe_load(Path(classes).read_text(encoding='utf-8'))['names']
        if isinstance(self.names,dict):self.names=[self.names[i] for i in range(len(self.names))]
        meta=ast.literal_eval(self.session.get_modelmeta().custom_metadata_map.get('names','{}'))
        if meta and list(meta.values())!=self.names:raise ValueError('ONNX and data.yaml class order differs')
        inp=self.session.get_inputs()[0];self.input_name=inp.name
        if inp.shape!=[1,3,640,640] or inp.type!='tensor(float)':raise ValueError('Expected uploaded FP32 640x640 YOLO export')
        if confidence is not None and not 0 < confidence < 1:
            raise ValueError("Confidence must be between 0 and 1")
        self.confidence = confidence
        self.allowed_classes = set(OBJECT_POSITIONS)
        if include_defects:
            self.allowed_classes.add(DEFECT_CLASS)

    def detect(self,rgb, *, detail=False):
        h,w=rgb.shape[:2];scale=min(640/w,640/h);nw,nh=round(w*scale),round(h*scale)
        left=(640-nw)//2;top=(640-nh)//2
        canvas=np.full((640,640,3),114,np.uint8)
        canvas[top:top+nh,left:left+nw]=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LINEAR)
        tensor=np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)/255.
        start=time.perf_counter();raw=self.session.run(None,{self.input_name:tensor})[0]
        boxes=self.decode(raw,scale,left,top,w,h,detail=detail)
        return {'boxes':boxes,'milliseconds':(time.perf_counter()-start)*1000}

    def decode(self,raw,scale,left,top,w,h, *, detail=False):
        if raw.shape!=(1,4+len(self.names),8400):raise ValueError('Unexpected YOLO output shape: '+str(raw.shape))
        rows=raw[0].T;cls=rows[:,4:].argmax(1);scores=rows[np.arange(len(rows)),4+cls]
        good=np.isfinite(rows).all(1);rows=rows[good];cls=cls[good];scores=scores[good]
        xy=rows[:,:2]-rows[:,2:4]/2;xy=(xy-[left,top])/scale;wh=rows[:,2:4]/scale
        result=[]
        for c in np.unique(cls):
            name = self.names[int(c)]
            if name not in self.allowed_classes:
                continue
            threshold = self.confidence
            if threshold is None:
                threshold = .16 if name in SMALL_OBJECTS or (detail and name in DETAIL_CLASSES) else .25
            ix = np.flatnonzero((cls == c) & (scores >= threshold))
            if not len(ix):
                continue
            keep=cv2.dnn.NMSBoxes(np.c_[xy[ix],wh[ix]].tolist(),scores[ix].tolist(),0.,.45)
            for k in np.asarray(keep).reshape(-1):
                j=ix[k];lo=np.maximum(xy[j],[0,0]);hi=np.minimum(xy[j]+wh[j],[w,h])
                if np.any(hi-lo<3):continue
                result.append({'name':name,'confidence':float(scores[j]),'bbox':np.r_[lo,hi].tolist()})
        return sorted(result,key=lambda b:-b['confidence'])

    def detect_small_object(self, rgb, name):
        # Overlap the crops so objects near the middle can be seen uncut.
        height, width = rgb.shape[:2]
        crop_height, crop_width = 2 * height // 3, 2 * width // 3
        for y in (0, height - crop_height):
            for x in (0, width - crop_width):
                crop = rgb[y:y + crop_height, x:x + crop_width]
                for box in self.detect(crop)["boxes"]:
                    if box["name"] != name:
                        continue
                    left, top, right, bottom = box["bbox"]
                    # Cut-off boxes cannot provide a reliable center for this view.
                    if min(left, top, crop_width - right, crop_height - bottom) <= 1:
                        continue
                    yield {**box, "bbox": (left + x, top + y, right + x, bottom + y)}

def detail_regions(depth, camera_position, camera_rotation, fovy, paper_position, paper_size):
    """Find image regions with small, above-mat depth components."""
    height, width = depth.shape
    focal = .5 * height / np.tan(np.deg2rad(fovy / 2))
    rows, columns = np.ogrid[:height, :width]
    u = (columns + .5 - width / 2) / focal
    v = (height / 2 - rows - .5) / focal
    rotation = camera_rotation.reshape(3, 3)
    world = [(r[0] * u + r[1] * v - r[2]) * depth + p
             for r, p in zip(rotation, camera_position)]
    above = world[2] - paper_position[2] - paper_size[2]
    mask = np.isfinite(depth) & (depth > 0) & (above > .003) & (above < .095)
    for coord, center, half_size in zip(world[:2], paper_position[:2], paper_size[:2]):
        mask &= np.abs(coord - center) <= half_size + .004
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    regions = []
    for x, y, w, h, pixels in stats[1:count]:
        if pixels < 65 or min(w, h) < 6 or max(w, h) > 150:
            continue
        regions.append((int(pixels), (int(x), int(y), int(x+w), int(y+h))))
    return [box for _, box in sorted(regions, reverse=True)[:8]]


def overlap_fraction(first_box, second_box):
    first = np.asarray(first_box).reshape(2, 2)
    second = np.asarray(second_box).reshape(2, 2)
    overlap = np.maximum(0, np.minimum(first[1], second[1]) - np.maximum(first[0], second[0]))
    return np.prod(overlap) / max(1, np.prod(first[1] - first[0]))


def detect_details(detector, rgb, regions, names, covered, *, scale, minimum_size):
    height, width = rgb.shape[:2]
    for region in regions:
        x0, y0, x1, y1 = region
        if any(overlap_fraction(region, box) >= .72 for box in covered):
            continue
        size = max(minimum_size, round(max(x1 - x0, y1 - y0) * scale))
        left = max(0, min((x0 + x1 - size) // 2, width - size))
        top = max(0, min((y0 + y1 - size) // 2, height - size))
        for box in detector.detect(rgb[top:top + size, left:left + size], detail=True)["boxes"]:
            if box["name"] not in names:
                continue
            l, t, r, b = box["bbox"]
            full_box = (l + left, t + top, r + left, b + top)
            if min(l, t, size - r, size - b) <= 1:
                continue
            if (overlap_fraction(full_box, region) >= .48
                    and overlap_fraction(region, full_box) >= .40):
                yield {**box, "bbox": full_box}


def battery_dimensions_match(observation, mat_height):
    """Check the simulated AA's dimensions using the camera point cloud."""
    xy = observation.points[:, :2]
    centered = xy - xy.mean(axis=0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    low, high = np.percentile(centered @ axes, (1, 99), axis=0)
    width, length = np.sort(high - low)
    height = observation.center[2] - mat_height
    # The simulated AA is about 14.5 mm across and 50.5 mm long. A narrow
    # eraser can look similar in RGB, especially after cropping.
    lying = .008 <= height <= .0165 and .036 <= length <= .0545
    standing = .041 <= height <= .0535 and .009 <= length <= .021
    return .007 <= width <= .022 and (lying or standing)


def annotate(rgb,result):
    out=rgb.copy()
    for box in result['boxes']:
        x,y,x2,y2=np.round(box['bbox']).astype(int)
        cv2.rectangle(out,(x,y),(x2,y2),(0,230,30),2)
        cv2.putText(out,'%s %.2f'%(box['name'],box['confidence']),(x,max(14,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,230,30),1)
    return out


class LiveYolo:
    def __init__(self,model,classes,confidence=None,interval=.1, *, include_defects=False):
        self.model,self.classes,self.confidence=model,classes,confidence
        self.include_defects = include_defects
        self.interval=interval;self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='live_yolo')
        self.detector=None;self.future=None;self.frame=None;self.preview=None;self.result=None
        self.captured=0.;self.frame_time=0.;self.updated=0.;self.next_capture=0.;self.generation=0;self.job_generation=0
        self.error=None;self.closed=False;self.rate=0.

    def infer(self,rgb):
        if self.detector is None:
            self.detector = YoloSensor(self.model, self.classes, self.confidence,
                                       include_defects=self.include_defects)
        result=self.detector.detect(rgb)
        return annotate(rgb,result),result

    def infer_on_mat(self, rgb, depth, camera_position, camera_rotation, fovy,
                     paper_position, paper_size, homography=None, *, target=None):
        _, result = self.infer(rgb)
        candidates = {}
        displayed = []
        projection = (depth, camera_position, camera_rotation, fovy, paper_position, paper_size)
        mat_height = paper_position[2] + paper_size[2]

        def project(boxes):
            for box in sorted(boxes, key=lambda item: -item["confidence"]):
                point = locate_on_mat(box["bbox"], *projection, homography=homography)
                if point is not None:
                    if box["name"] == "battery" and not battery_dimensions_match(point, mat_height):
                        continue
                    group = candidates.setdefault(box["name"], [])
                    if any(same_detection(box["bbox"], point.center, previous, observation.center)
                           for previous, observation in group):
                        continue
                    group.append((box["bbox"], point))
                displayed.append(box)

        boxes = result["boxes"]
        regions = None
        if self.include_defects and target in (None, DEFECT_CLASS):
            regions = detail_regions(*projection)
            defect_boxes = [box["bbox"] for box in boxes if box["name"] == DEFECT_CLASS]
            recovered = detect_details(self.detector, rgb, regions, {DEFECT_CLASS},
                                       defect_boxes, scale=1.6, minimum_size=88)
            for box in sorted(recovered, key=lambda item: -item["confidence"]):
                # Use one label for the same object when full-frame and crop inference disagree.
                overlapping = [
                    previous for previous in boxes
                    if overlap_fraction(box["bbox"], previous["bbox"]) >= .60
                    and overlap_fraction(previous["bbox"], box["bbox"]) >= .60
                ]
                if any(previous["confidence"] >= box["confidence"] for previous in overlapping):
                    continue
                boxes = [previous for previous in boxes if previous not in overlapping] + [box]

        project(boxes)
        detail_names = DETAIL_CLASSES if target is None else DETAIL_CLASSES & {target}
        missing = detail_names - candidates.keys()
        if missing:
            if regions is None:
                regions = detail_regions(*projection)
            # A wider crop keeps useful context; a tighter crop can recover a faint sleeve.
            for scale, minimum_size in ((3.0, 120), (1.6, 88)):
                covered = [bbox for group in candidates.values() for bbox, _ in group]
                project(detect_details(self.detector, rgb, regions, missing, covered,
                                       scale=scale, minimum_size=minimum_size))
                missing = detail_names - candidates.keys()
                if not missing:
                    break
        # Keep the previous tile fallback for an explicit small-object request.
        if target in SMALL_OBJECTS and not candidates.get(target):
            project(self.detector.detect_small_object(rgb, target))
        result["boxes"] = displayed
        result["mat_targets"] = {name: [point for _, point in group]
                                 for name, group in candidates.items()}
        return annotate(rgb, result), result

    def update(self,capture):
        if self.closed:return
        now=time.monotonic()
        if self.future is not None:
            if not self.future.done():return
            future=self.future;self.future=None
            try:
                preview,result=future.result()
                if self.job_generation==self.generation:
                    self.rate=1/max(.001,now-self.updated) if self.updated else 0.
                    self.preview,self.result=preview,result;self.frame_time=self.captured;self.updated=now;self.error=None
            except Exception as e:
                message = "YOLO: " + str(e)
                if message != self.error:
                    print(message, flush=True)
                self.error = message
                self.preview = self.result = None
                self.next_capture = now + 1.
        if now<self.next_capture:return
        try:
            # GL is read only here on the UI thread. Worker receives an owned RGB array.
            frame = capture()
            self.captured = now
            self.job_generation = self.generation
            self.future = self.pool.submit(self.infer_on_mat, *frame)
            self.next_capture = now + self.interval
        except Exception as e:
            self.error='Camera: '+str(e);self.next_capture=now+1.

    def invalidate(self):
        self.generation+=1;self.preview=None;self.result=None;self.updated=0.;self.next_capture=0.

    def display(self):
        # Boxes and image always originate from the SAME frame. Do not paint old boxes on new RGB.
        if self.preview is None or time.monotonic()-self.frame_time>1.:return None
        return self.preview

    def close(self):
        self.closed=True
        if self.future is not None:self.future.cancel()
        self.pool.shutdown(wait=True,cancel_futures=True)


def locate_on_mat(box, depth, camera_position, camera_rotation, fovy, paper_position, paper_size,
                  *, homography=None):
    """Estimate a mat object's world XY and visible surface height from an RGB-D box."""
    height, width = depth.shape
    x0, y0, x1, y1 = np.rint(box).astype(int)
    x0, x1 = np.clip((x0, x1), 0, width)
    y0, y1 = np.clip((y0, y1), 0, height)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    rows, columns = np.mgrid[y0:y1, x0:x1]
    focal = .5 * height / np.tan(np.deg2rad(fovy / 2))
    distances = depth[y0:y1, x0:x1]
    rays = np.stack(((columns + .5 - width / 2) / focal,
                     (height / 2 - rows - .5) / focal, -np.ones_like(rows)), axis=-1)
    points = (rays @ camera_rotation.reshape((3, 3)).T) * distances[..., None] + camera_position
    paper_top = paper_position[2] + paper_size[2]
    above = points[..., 2] - paper_top
    # Include the visible surface beyond the paper edge before estimating its center.
    foreground = (distances > 0) & np.isfinite(distances) & (above > .003) & (above < .130)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    crop_center = np.array(((x1 - x0 - 1) / 2, (y1 - y0 - 1) / 2))
    scale = np.maximum(crop_center, 1.)
    center_distance = np.linalg.norm((centers[1:] - crop_center) / scale, axis=1)
    areas = stats[1:, cv2.CC_STAT_AREA]
    scores = areas / (1 + 3 * center_distance)
    component = 1 + int(scores.argmax())
    if areas[component - 1] < 12 or center_distance[component - 1] > .70:
        return None
    samples = points[labels == component]
    if homography is not None:
        pixels = np.stack((columns[labels == component] + .5, rows[labels == component] + .5), axis=-1)
        surface_xy = cv2.perspectiveTransform(pixels[None], homography)[0]
        # H intersects each ray with the paper. Bring it back up to the
        # observed surface height before using it for 3D object fitting.
        scale = (camera_position[2] - samples[:, 2]) / (camera_position[2] - paper_top)
        samples[:, :2] = camera_position[:2] + (surface_xy - camera_position[:2]) * scale[:, None]
    low, high = np.percentile(samples, (3, 97), axis=0)
    center = (low[:2] + high[:2]) * .5
    if np.any(np.abs(center - paper_position[:2]) > paper_size[:2]):
        return None
    stride = max(1, len(samples) // 1600)
    return DepthObservation(np.r_[center, high[2]], samples[::stride].copy())


def same_detection(first_box, first_point, second_box, second_point):
    """Merge overlapping boxes only if their RGB-D positions also agree."""
    first = np.asarray(first_box).reshape(2, 2)
    second = np.asarray(second_box).reshape(2, 2)
    overlap = np.minimum(first[1], second[1]) - np.maximum(first[0], second[0])
    if (overlap <= 0).any():
        return False
    smaller_area = min(np.prod(first[1] - first[0]), np.prod(second[1] - second[0]))
    return (np.prod(overlap) >= .55 * smaller_area
            and np.linalg.norm(first_point[:2] - second_point[:2]) <= .012
            and abs(first_point[2] - second_point[2]) <= .012)


class AmbiguousTarget(ValueError):
    """Several distinct on-mat positions match the requested YOLO class."""


class TargetWithoutDepth(ValueError):
    """A YOLO box was detected but did not yield a usable pick location."""
