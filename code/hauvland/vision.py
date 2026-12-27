"""Fisheye view of the deck markers and the deck pose estimated from it.

The camera follows the vehicle's SV1-25 fisheye behind its dome, as far as it is known.
Measured on the vehicle (2026-11-10, in air): 928x800 pixels per eye, about 33 frames per
second, image circle centre (442, 416) and radius 439 px for the left eye, which gives
f = 229 px/rad if the circle edge is the 110 degree half-angle. Still nominal: the lens model
(equidistant), the dome distortion and the mounting (45 degree bracket at the nose, from CAD).
The estimator knows the camera only through the rough image-circle fit, so the simulated
camera differs from the estimator's model by the residual of that fit.
"""
import math
from dataclasses import dataclass, field

from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT = 928, 800
F_MEASURED, CENTER_MEASURED = 229., (442.5, 415.7)       # image-circle fit, left eye
HALF_ANGLE = math.radians(110.)
FIT_RESIDUAL_PX = 21.5                                    # rms residual of that fit
# 1-sigma model error of the estimator's camera: centre (px), focal length (relative), radial term.
CALIBRATION = dict(calibrated=(1.5, .005, .003), uncalibrated=(.7*FIT_RESIDUAL_PX, .03, .02))
CABLE_MASK = np.load(Path(__file__).with_name("cable_mask.npy"))   # cable loop seen in the vehicle's footage
CAMERA_POSITION = np.array([.233, .083, -.056])           # body FLU, from CAD
CAMERA_TILT = math.radians(45.)                           # optical axis below the body x axis
TAG_DICTIONARY = cv2.aruco.DICT_APRILTAG_36h11
# Deck markers in the deck frame (x along the hull, z up): id, centre x, centre y, edge length.
TAGS = ((0, 0., 0., .40),
        (1, .36, .36, .14), (2, .36, -.36, .14), (3, -.36, -.36, .14), (4, -.36, .36, .14),
        (5, .36, 0., .14), (6, 0., -.36, .14), (7, -.36, 0., .14), (8, 0., .36, .14))


def camera_rotation():
    """Columns are the camera axes (x right, y down, z along the optical axis) in the body frame."""
    c, s = math.cos(CAMERA_TILT), math.sin(CAMERA_TILT)
    z = np.array([c, 0., -s])
    x = np.array([0., -1., 0.])
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


R_BODY_CAMERA = camera_rotation()


@dataclass
class Fisheye:
    """Equidistant fisheye with an odd radial polynomial: r = f (theta + k1 theta^3)."""
    f: float = F_MEASURED
    cx: float = CENTER_MEASURED[0]
    cy: float = CENTER_MEASURED[1]
    k1: float = 0.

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

    def perturbed(self, rng, condition="calibrated"):
        """The real camera as far as the estimator's model can be wrong.

        calibrated: residual of a checkerboard fisheye calibration (about half a pixel).
        uncalibrated: what the image-circle fit alone leaves open (centre within its residual).
        """
        centre, focal, radial = CALIBRATION[condition]
        draw = lambda: float(np.clip(rng.standard_normal(), -2., 2.))
        return Fisheye(f=self.f*(1. + focal*draw()), cx=self.cx + centre*draw(), cy=self.cy + centre*draw(),
                       k1=self.k1 + radial*draw())


def tag_corners():
    """Deck-frame corners of every tag in the detector's order (top-left, top-right, bottom-right, bottom-left).

    The tag image is drawn with its top towards +x of the deck and its left towards +y.
    """
    corners = {}
    for tag_id, cx, cy, size in TAGS:
        h = .5*size
        corners[tag_id] = np.array([[cx + h, cy + h, 0.], [cx + h, cy - h, 0.], [cx - h, cy - h, 0.], [cx - h, cy + h, 0.]])
    return corners


class DeckTexture:
    """Top view of the deck: grey hull, a lighter pad and the tags. A small image pyramid limits aliasing."""

    def __init__(self, deck=(2.4, 1.4), pad=(1.0, 1.0), resolution=.002):
        self.deck, self.resolution = deck, resolution
        rows, cols = int(round(deck[0]/resolution)), int(round(deck[1]/resolution))
        image = np.full((rows, cols), 95, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(TAG_DICTIONARY)

        def box(cx, cy, size_x, size_y):
            r0 = int(round((.5*deck[0] - (cx + .5*size_x))/resolution))
            c0 = int(round((.5*deck[1] - (cy + .5*size_y))/resolution))
            return r0, c0, int(round(size_x/resolution)), int(round(size_y/resolution))

        r0, c0, h, w = box(0., 0., pad[0], pad[1])
        image[r0:r0+h, c0:c0+w] = 215
        for tag_id, cx, cy, size in TAGS:
            r0, c0, h, w = box(cx, cy, size, size)
            image[r0:r0+h, c0:c0+w] = cv2.aruco.generateImageMarker(dictionary, tag_id, h)
        self.levels = [image]
        for _ in range(4):
            self.levels.append(cv2.resize(self.levels[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))

    def sample(self, x, y, footprint):
        """Grey level at deck coordinates (arrays). `footprint` is the size of one pixel on the deck (m)."""
        level = int(np.clip(round(math.log2(max(footprint/self.resolution, 1.))), 0, len(self.levels) - 1))
        scale = self.resolution*2**level
        image = self.levels[level]
        map_r = ((.5*self.deck[0] - x)/scale - .5).astype(np.float32)
        map_c = ((.5*self.deck[1] - y)/scale - .5).astype(np.float32)
        return cv2.remap(image, map_c, map_r, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@dataclass
class ImageModel:
    """Appearance of the frames. Set against the vehicle's in-air footage; the water look is nominal."""
    blur_sigma: float = .9
    noise_sigma: float = 2.5
    jpeg_quality: int = 90
    water_level: tuple = (55, 85)
    sky_level: tuple = (150, 215)
    gain: tuple = (.75, 1.15)
    haze: float = .12
    cable: bool = True


class DeckRenderer:
    def __init__(self, camera, image_model=None, seed=0, cable_mask=CABLE_MASK):
        self.camera = camera
        self.model = ImageModel() if image_model is None else image_model
        self.rng = np.random.default_rng(seed)
        self.texture = DeckTexture()
        u, v = np.meshgrid(np.arange(WIDTH, dtype=np.float64), np.arange(HEIGHT, dtype=np.float64))
        pixels = np.stack([u.ravel(), v.ravel()], 1)
        self.rays = camera.rays(pixels).astype(np.float32)
        radius = np.hypot(pixels[:, 0] - camera.cx, pixels[:, 1] - camera.cy)
        theta = radius/camera.f
        self.inside = (theta < HALF_ANGLE).reshape(HEIGHT, WIDTH)
        self.vignette = (np.cos(np.minimum(theta, 1.45)/1.6)**2).reshape(HEIGHT, WIDTH).astype(np.float32)
        self.cable_mask = cable_mask
        self.water = float(self.rng.uniform(*self.model.water_level))
        self.sky = float(self.rng.uniform(*self.model.sky_level))
        self.gain = float(self.rng.uniform(*self.model.gain))

    def render(self, R_deck_camera, camera_in_deck):
        """Grey frame for a camera pose in the deck frame (rotation camera-to-deck, position)."""
        m = self.model
        rays = self.rays @ R_deck_camera.T.astype(np.float32)
        down = rays[:, 2] < -1e-3
        distance = np.where(down, -camera_in_deck[2]/np.minimum(rays[:, 2], -1e-3), 1e6).astype(np.float32)
        x = (camera_in_deck[0] + distance*rays[:, 0]).reshape(HEIGHT, WIDTH)
        y = (camera_in_deck[1] + distance*rays[:, 1]).reshape(HEIGHT, WIDTH)
        footprint = max(float(camera_in_deck[2]), .05)/self.camera.f
        deck = self.texture.sample(x, y, footprint).astype(np.float32)
        on_deck = (np.abs(x) < .5*self.texture.deck[0]) & (np.abs(y) < .5*self.texture.deck[1]) & down.reshape(HEIGHT, WIDTH)
        horizon = (rays[:, 2] > .0).reshape(HEIGHT, WIDTH)
        image = np.where(on_deck, deck, np.where(horizon, self.sky, self.water)).astype(np.float32)
        image = image*self.gain*self.vignette
        if m.haze > 0.:
            image = image*(1. - m.haze) + m.haze*140.
        image = cv2.GaussianBlur(image, (0, 0), m.blur_sigma)
        image += self.rng.standard_normal(image.shape).astype(np.float32)*m.noise_sigma
        image[~self.inside] = 6.
        if m.cable and self.cable_mask is not None:
            image[self.cable_mask] = 12.
        frame = np.clip(image, 0., 255.).astype(np.uint8)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, m.jpeg_quality])
        return cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)


def camera_pose_in_deck(p_uav, R_uav, p_deck, R_deck):
    """Rotation camera-to-deck and camera position in the deck frame."""
    R = R_deck.T @ R_uav @ R_BODY_CAMERA
    p = R_deck.T @ (p_uav + R_uav @ CAMERA_POSITION - p_deck)
    return R, p


class TagPoseEstimator:
    """Detect the tags and solve the deck pose from all detected corners.

    The pose is found from unit rays, so it works over the whole fisheye field. A linear
    plane-to-ray solution starts a Gauss-Newton refinement of the angular residuals.
    """

    PATCH = 160

    def __init__(self, camera=None):
        self.camera = Fisheye() if camera is None else camera
        dictionary = cv2.aruco.getPredefinedDictionary(TAG_DICTIONARY)
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        refine = cv2.aruco.DetectorParameters()
        refine.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.patch_detector = cv2.aruco.ArucoDetector(dictionary, refine)
        self.corners = tag_corners()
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
        corners, ids, _ = self.patch_detector.detectMarkers(patch)
        ids = None if ids is None else np.asarray(ids).ravel()
        if ids is None or len(ids) != 1 or int(ids[0]) not in self.corners:
            return None
        c = corners[0].reshape(4, 2).astype(np.float64) + .5 - .5*size
        corner_rays = np.concatenate([c/f, np.ones((4, 1))], 1) @ view.T
        corner_rays /= np.linalg.norm(corner_rays, axis=1, keepdims=True)
        return int(ids[0]), corner_rays

    def detect(self, frame):
        """Unit rays of the corners of every decoded tag, with their deck coordinates."""
        corners, ids, rejected = self.detector.detectMarkers(frame)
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
        if rms > .03 or (R.T @ -t)[2] <= 0.:
            self.last = None
            return None
        self.last = (R, t)
        return dict(R=R, t=t, rms=rms, tags=found, corners=len(points))
