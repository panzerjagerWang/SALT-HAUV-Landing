"""Deck pose from the fiducial pad in one fisheye frame (NumPy and OpenCV with the aruco module).

Copied from hauvland/vision.py of the simulation code: the camera model `Fisheye`, the tag layout and
`TagPoseEstimator` are the same code, with the camera values and the tag layout read from
controller_config.json and with both OpenCV aruco interfaces (before and after OpenCV 4.7) supported.
`synthetic_frame` draws the pad for the self-test of preflight.py, and `pad_image` draws the pad for printing.

Camera frame: x right, y down, z along the optical axis. Body frame: forward, left, up.
"""
import math

import cv2
import numpy as np


def aruco_interface():
    """'new' for cv2.aruco.ArucoDetector (OpenCV 4.7 and later), 'old' for detectMarkers, None without aruco."""
    if not hasattr(cv2, "aruco"):
        return None
    if hasattr(cv2.aruco, "ArucoDetector"):
        return "new"
    if hasattr(cv2.aruco, "detectMarkers"):
        return "old"
    return None


def _dictionary(name):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


class _Detector:
    def __init__(self, dictionary, subpixel):
        self.dictionary = dictionary
        if aruco_interface() == "new":
            parameters = cv2.aruco.DetectorParameters()
            if subpixel:
                parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            self.detector, self.parameters = cv2.aruco.ArucoDetector(dictionary, parameters), None
        else:
            self.detector, self.parameters = None, cv2.aruco.DetectorParameters_create()
            if subpixel:
                self.parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    def detect(self, image):
        if self.detector is not None:
            return self.detector.detectMarkers(image)
        return cv2.aruco.detectMarkers(image, self.dictionary, parameters=self.parameters)


def marker_image(dictionary, tag_id, side):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, tag_id, side)
    return cv2.aruco.drawMarker(dictionary, tag_id, side)


class Fisheye:
    """Equidistant fisheye with an odd radial polynomial: r = f (theta + k1 theta^3)."""

    def __init__(self, f, cx, cy, k1=0.):
        self.f, self.cx, self.cy, self.k1 = float(f), float(cx), float(cy), float(k1)

    def project(self, points):
        """Camera-frame points (N, 3) to pixels (N, 2)."""
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        r = self.f*(theta + self.k1*theta**3)
        scale = np.where(rho > 1e-9, r/np.maximum(rho, 1e-9), self.f)
        return np.stack([self.cx + scale*x, self.cy + scale*y], 1)

    def rays(self, pixels):
        """Pixels (N, 2) to unit rays in the camera frame."""
        dx, dy = pixels[:, 0] - self.cx, pixels[:, 1] - self.cy
        r = np.hypot(dx, dy)/self.f
        theta = r.copy()
        for _ in range(4):                         # invert theta + k1 theta^3 = r
            theta -= (theta + self.k1*theta**3 - r)/(1. + 3.*self.k1*theta**2)
        phi = np.arctan2(dy, dx)
        s = np.sin(theta)
        return np.stack([s*np.cos(phi), s*np.sin(phi), np.cos(theta)], 1)


def camera_rotation(tilt):
    """Columns are the camera axes (x right, y down, z along the optical axis) in the body frame."""
    c, s = math.cos(tilt), math.sin(tilt)
    z = np.array([c, 0., -s])
    x = np.array([0., -1., 0.])
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def tag_corners(layout):
    """Deck-frame corners of every tag in the detector's order (top-left, top-right, bottom-right, bottom-left).

    The tag image is drawn with its top towards +x of the deck and its left towards +y.
    """
    corners = {}
    for tag in layout:
        cx, cy, h = tag["x"], tag["y"], .5*tag["size"]
        corners[int(tag["id"])] = np.array([[cx + h, cy + h, 0.], [cx + h, cy - h, 0.], [cx - h, cy - h, 0.], [cx - h, cy + h, 0.]])
    return corners


class TagPoseEstimator:
    """Detect the tags and solve the deck pose from all detected corners.

    The pose is found from unit rays, so it works over the whole fisheye field. A linear
    plane-to-ray solution starts a Gauss-Newton refinement of the angular residuals.
    """

    def __init__(self, camera, tags):
        self.camera = camera
        self.PATCH = int(tags["estimator"]["patch"])
        self.max_rms = float(tags["estimator"]["max_rms"])
        dictionary = _dictionary(tags["dictionary"])
        self.detector = _Detector(dictionary, subpixel=False)
        self.patch_detector = _Detector(dictionary, subpixel=True)
        self.corners = tag_corners(tags["layout"])
        self.last = None
        size = self.PATCH
        u, v = np.meshgrid(np.arange(size) + .5 - .5*size, np.arange(size) + .5 - .5*size)
        self._grid = np.stack([u.ravel(), v.ravel()], 1)

    def _decode(self, frame, quad):
        """Decode one candidate in a pinhole view centred on it. Returns the tag id and its corner rays."""
        size, camera = self.PATCH, self.camera
        rays = camera.rays(quad.astype(np.float64))
        axis = rays.mean(0)
        axis /= np.linalg.norm(axis)
        half = float(np.arccos(np.clip(rays @ axis, -1., 1.)).max())*1.6
        if not .01 < half < 1.2:
            return None
        x = np.cross([0., 1., 0.], axis)
        x /= np.linalg.norm(x)
        view = np.stack([x, np.cross(axis, x), axis], 1)            # view axes in the camera frame
        f = .5*size/math.tan(half)
        directions = np.concatenate([self._grid/f, np.ones((size*size, 1))], 1) @ view.T
        pixels = camera.project(directions).astype(np.float32)
        patch = cv2.remap(frame, pixels[:, 0].reshape(size, size), pixels[:, 1].reshape(size, size), cv2.INTER_LINEAR)
        corners, ids, _ = self.patch_detector.detect(patch)
        ids = None if ids is None else np.asarray(ids).ravel()
        if ids is None or len(ids) != 1 or int(ids[0]) not in self.corners:
            return None
        c = corners[0].reshape(4, 2).astype(np.float64) + .5 - .5*size
        corner_rays = np.concatenate([c/f, np.ones((4, 1))], 1) @ view.T
        corner_rays /= np.linalg.norm(corner_rays, axis=1, keepdims=True)
        return int(ids[0]), corner_rays

    def detect(self, frame):
        """Unit rays of the corners of every decoded tag, with their deck coordinates."""
        corners, ids, rejected = self.detector.detect(frame)
        rays, points, found = [], [], []
        for quad in list(corners) + list(rejected):
            decoded = self._decode(frame, quad.reshape(4, 2))
            if decoded is None or decoded[0] in found:
                continue
            found.append(decoded[0])
            rays.append(decoded[1])
            points.append(self.corners[decoded[0]])
        if not found:
            return None, None, []
        return np.concatenate(rays), np.concatenate(points), found

    @staticmethod
    def _linear(rays, points):
        """Plane-to-ray homography: ray ~ [r1 r2 t] (X, Y, 1)."""
        rows = []
        for b, X in zip(rays, points):
            m = np.array([X[0], X[1], 1.])
            skew = np.array([[0., -b[2], b[1]], [b[2], 0., -b[0]], [-b[1], b[0], 0.]])
            rows.append(np.kron(skew, m)[:2])
        _, _, vt = np.linalg.svd(np.concatenate(rows))
        H = vt[-1].reshape(3, 3)
        H /= .5*(np.linalg.norm(H[:, 0]) + np.linalg.norm(H[:, 1]))
        m = np.array([points[0, 0], points[0, 1], 1.])
        if (H @ m) @ rays[0] < 0.:
            H = -H
        u, _, vt = np.linalg.svd(np.stack([H[:, 0], H[:, 1], np.cross(H[:, 0], H[:, 1])], 1))
        R = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
        return R, H[:, 2].copy()

    @staticmethod
    def _residual(R, t, rays, points):
        predicted = points @ R.T + t
        predicted /= np.linalg.norm(predicted, axis=1, keepdims=True)
        return (predicted - rays).ravel()

    def _refine(self, R, t, rays, points, iterations=8):
        for _ in range(iterations):
            r0 = self._residual(R, t, rays, points)
            J = np.zeros((r0.size, 6))
            for k in range(6):
                d = np.zeros(6)
                d[k] = 1e-6
                Rk = cv2.Rodrigues(d[:3])[0] @ R
                J[:, k] = (self._residual(Rk, t + d[3:], rays, points) - r0)/1e-6
            step = np.linalg.lstsq(J, -r0, rcond=None)[0]
            R = cv2.Rodrigues(step[:3])[0] @ R
            t = t + step[3:]
            if np.linalg.norm(step) < 1e-7:
                break
        return R, t, float(np.sqrt(np.mean(self._residual(R, t, rays, points)**2)))

    def estimate(self, frame):
        """Deck pose in the camera frame: rotation deck-to-camera, deck origin, and diagnostics."""
        rays, points, found = self.detect(frame)
        if not found:
            self.last = None
            return None
        candidates = []
        try:
            candidates.append(self._refine(*self._linear(rays, points), rays, points))
        except np.linalg.LinAlgError:
            pass
        if self.last is not None:
            candidates.append(self._refine(self.last[0], self.last[1], rays, points))
        candidates = [c for c in candidates if c[1][2] != 0. and np.all(np.isfinite(c[1]))]
        if not candidates:
            self.last = None
            return None
        R, t, rms = min(candidates, key=lambda c: c[2])
        if rms > self.max_rms or (R.T @ -t)[2] <= 0.:
            self.last = None
            return None
        self.last = (R, t)
        return dict(R=R, t=t, rms=rms, tags=found, corners=len(points))


class DeckCamera:
    """The camera of the vehicle with its mounting: a grey eye image in, the pad in the body frame out."""

    def __init__(self, config):
        c = config["camera"]
        self.config = c
        self.model = Fisheye(c["f"], c["cx"], c["cy"], c["k1"])
        self.R_body_camera = camera_rotation(math.radians(c["tilt_deg"]))
        self.position = np.asarray(c["position_body_flu"], float)
        self.estimator = TagPoseEstimator(self.model, config["tags"])

    def eye_image(self, frame):
        """Side-by-side frame of the stereo camera to the upright grey image of the eye in use."""
        c = self.config
        eye = frame[:, c["eye_columns"][0]:c["eye_columns"][1]]
        if eye.ndim == 3:
            eye = cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY)
        if c["rotate_180"]:
            eye = cv2.rotate(eye, cv2.ROTATE_180)
        return np.ascontiguousarray(eye)

    def measure(self, eye):
        """Pad centre and deck normal in the body frame, with diagnostics, or None."""
        result = self.estimator.estimate(eye)
        if result is None:
            return None
        return dict(position=self.R_body_camera @ result["t"] + self.position,
                    normal=self.R_body_camera @ result["R"][:, 2], rms=result["rms"], tags=result["tags"])


# ----- drawing the pad: self-test frames and the print file ---------------------------------------------

def pad_image(tags, metre_per_pixel=.0005, margin=0.):
    """Top view of the landing pad (white square with the tags). The top of the image is +x of the deck
    frame and the left of the image is +y. At 0.5 mm per pixel every tag cell is a whole number of pixels."""
    sx, sy = tags["pad_size"][0] + 2.*margin, tags["pad_size"][1] + 2.*margin
    rows, cols = int(round(sx/metre_per_pixel)), int(round(sy/metre_per_pixel))
    image = np.full((rows, cols), 255, np.uint8)
    dictionary = _dictionary(tags["dictionary"])
    for tag in tags["layout"]:
        side = int(round(tag["size"]/metre_per_pixel))
        r0 = int(round((.5*sx - (tag["x"] + .5*tag["size"]))/metre_per_pixel))
        c0 = int(round((.5*sy - (tag["y"] + .5*tag["size"]))/metre_per_pixel))
        image[r0:r0+side, c0:c0+side] = marker_image(dictionary, int(tag["id"]), side)
    return image


def synthetic_frame(camera, tags, R_deck_camera, camera_in_deck, width, height, half_angle):
    """Grey fisheye frame of the pad on a grey deck for a camera pose in the deck frame (rotation
    camera-to-deck, position). Used only by the self-test: light blur and JPEG coding, no noise."""
    resolution = .002
    texture = np.full((int(round(2.4/resolution)), int(round(1.4/resolution))), 95, np.uint8)
    pad = cv2.resize(pad_image(tags, .0005), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    pad = np.where(pad > 127, 215, pad).astype(np.uint8)
    r0, c0 = (texture.shape[0] - pad.shape[0])//2, (texture.shape[1] - pad.shape[1])//2
    texture[r0:r0+pad.shape[0], c0:c0+pad.shape[1]] = pad
    footprint = max(float(camera_in_deck[2]), .05)/camera.f
    level = int(np.clip(round(math.log2(max(footprint/resolution, 1.))), 0, 4))
    for _ in range(level):
        texture = cv2.resize(texture, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    scale = resolution*2**level
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pixels = np.stack([u.ravel(), v.ravel()], 1)
    rays = camera.rays(pixels) @ R_deck_camera.T
    down = rays[:, 2] < -1e-3
    distance = np.where(down, -camera_in_deck[2]/np.minimum(rays[:, 2], -1e-3), 1e6)
    x = (camera_in_deck[0] + distance*rays[:, 0]).reshape(height, width)
    y = (camera_in_deck[1] + distance*rays[:, 1]).reshape(height, width)
    deck = cv2.remap(texture, ((.7 - y)/scale - .5).astype(np.float32), ((1.2 - x)/scale - .5).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    on_deck = (np.abs(x) < 1.2) & (np.abs(y) < .7) & down.reshape(height, width)
    image = np.where(on_deck, deck, np.where((rays[:, 2] > 0.).reshape(height, width), 180., 70.)).astype(np.float32)
    image = cv2.GaussianBlur(image, (0, 0), .9)
    radius = np.hypot(pixels[:, 0] - camera.cx, pixels[:, 1] - camera.cy).reshape(height, width)
    image[radius/camera.f >= half_angle] = 6.
    ok, encoded = cv2.imencode(".jpg", np.clip(image, 0., 255.).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def self_test(config, repeats=5):
    """Draw the pad as the camera of the vehicle would see it from three hover points and estimate its
    pose. Returns one row per view: tags found, position error (m), normal error (deg), time per frame (ms)."""
    import time
    deck_camera = DeckCamera(config)
    c = config["camera"]
    rows = []
    # Vehicle level above the deck, nose along +x of the deck: height of the body origin, horizontal offset of the pad ahead.
    for height, ahead in ((2.0, 1.5), (1.0, .5), (.64, .1)):
        R_uav, p_uav = np.eye(3), np.array([-ahead, 0., height])
        R = R_uav @ deck_camera.R_body_camera
        p = p_uav + R_uav @ deck_camera.position
        frame = synthetic_frame(deck_camera.model, config["tags"], R, p, c["width"], c["height"], math.radians(c["half_angle_deg"]))
        times, result = [], None
        for _ in range(repeats):
            deck_camera.estimator.last = None
            start = time.perf_counter()
            result = deck_camera.measure(frame)
            times.append(1e3*(time.perf_counter() - start))
        row = dict(height=height, ahead=ahead, time_ms_median=float(np.median(times)), found=result is not None)
        if result is not None:
            truth = R_uav.T @ (np.zeros(3) - p_uav)
            row.update(tags=len(result["tags"]), position_error_m=float(np.linalg.norm(result["position"] - truth)),
                       normal_error_deg=float(np.degrees(np.arccos(np.clip(result["normal"] @ (R_uav.T @ np.array([0., 0., 1.])), -1., 1.)))))
        rows.append(row)
    return rows
