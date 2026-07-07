import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js";
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2";
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

env.allowLocalModels = false;

const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const MAX_FILE_BYTES = 15 * 1024 * 1024;
const SEGMENTS = 140;
const DISPLACEMENT_SCALE = 0.85;
const PARALLAX_RANGE = 0.9;
const BACKGROUND_DEPTH_THRESHOLD = 0.12;
const CAMERA_BASE_Z = 5;
const CAMERA_MIN_Z = 3;
const CAMERA_MAX_Z = 8;
const PINCH_SENSITIVITY = 0.01;
const DEFAULT_TILT_RANGE_DEGREES = 25;
const DEFAULT_SMOOTHING_FACTOR = 0.12;
const FACE_LANDMARK_COUNT = 468;
const FACE_DEPTH_SCALE = 1.4;
const FACE_YAW_LIMIT_RADIANS = (40 * Math.PI) / 180;
const FACE_PITCH_LIMIT_RADIANS = (20 * Math.PI) / 180;
const FACE_MODEL_ASSET_PATH = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const FACE_VISION_WASM_PATH = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const FACE_MESH_INDICES = new Uint16Array([173,155,133,246,33,7,382,398,362,263,466,249,308,415,324,78,95,191,356,389,264,127,34,162,368,264,389,139,162,34,267,0,302,37,72,0,11,302,0,11,0,72,349,451,350,120,121,231,452,350,451,232,231,121,267,302,269,37,39,72,303,269,302,73,72,39,357,343,350,128,121,114,277,350,343,47,114,121,350,452,357,121,128,232,453,357,452,233,232,128,299,333,297,69,67,104,332,297,333,103,104,67,175,152,396,175,171,152,377,396,152,148,152,171,381,384,382,154,155,157,398,382,384,173,157,155,280,347,330,50,101,118,348,330,347,119,118,101,269,303,270,39,40,73,304,270,303,74,73,40,9,336,151,9,151,107,337,151,336,108,107,151,344,278,360,115,131,48,279,360,278,49,48,131,262,431,418,32,194,211,424,418,431,204,211,194,304,408,270,74,40,184,409,270,408,185,184,40,272,310,407,42,183,80,415,407,310,191,80,183,322,270,410,92,186,40,409,410,270,185,40,186,347,449,348,118,119,229,450,348,449,230,229,119,434,432,430,214,210,212,422,430,432,202,212,210,313,314,18,83,18,84,17,18,314,17,84,18,307,375,306,77,76,146,291,306,375,61,146,76,259,387,260,29,30,160,388,260,387,161,160,30,286,414,384,56,157,190,398,384,414,173,190,157,418,424,406,194,182,204,335,406,424,106,204,182,367,416,364,138,135,192,434,364,416,214,192,135,391,423,327,165,98,203,358,327,423,129,203,98,298,301,284,68,54,71,251,284,301,21,71,54,4,275,5,4,5,45,281,5,275,51,45,5,254,373,253,24,23,144,374,253,373,145,144,23,320,321,307,90,77,91,375,307,321,146,91,77,280,425,411,50,187,205,427,411,425,207,205,187,421,313,200,201,200,83,18,200,313,18,83,200,335,321,406,106,182,91,405,406,321,181,91,182,405,321,404,181,180,91,320,404,321,90,91,180,17,314,16,17,16,84,315,16,314,85,84,16,425,266,426,205,206,36,423,426,266,203,36,206,369,396,400,140,176,171,377,400,396,148,171,176,391,269,322,165,92,39,270,322,269,40,39,92,417,465,413,193,189,245,464,413,465,244,245,189,257,258,386,27,159,28,385,386,258,158,28,159,260,388,467,30,247,161,466,467,388,246,161,247,248,456,419,3,196,236,399,419,456,174,236,196,333,298,332,104,103,68,284,332,298,54,68,103,285,8,417,55,193,8,168,417,8,168,8,193,340,261,346,111,117,31,448,346,261,228,31,117,285,417,441,55,221,193,413,441,417,189,193,221,327,460,326,98,97,240,328,326,460,99,240,97,277,355,329,47,100,126,371,329,355,142,126,100,309,392,438,79,218,166,439,438,392,219,166,218,381,382,256,154,26,155,341,256,382,112,155,26,360,279,420,131,198,49,429,420,279,209,49,198,365,364,379,136,150,135,394,379,364,169,135,150,355,277,437,126,217,47,343,437,277,114,47,217,443,444,282,223,52,224,283,282,444,53,224,52,281,275,363,51,134,45,440,363,275,220,45,134,431,262,395,211,170,32,369,395,262,140,32,170,337,299,338,108,109,69,297,338,299,67,69,109,335,273,321,106,91,43,375,321,273,146,43,91,348,450,349,119,120,230,451,349,450,231,230,120,467,359,342,247,113,130,446,342,359,226,130,113,282,283,334,52,105,53,293,334,283,63,53,105,250,458,462,20,242,238,461,462,458,241,238,242,276,353,300,46,70,124,383,300,353,156,124,70,325,292,324,96,95,62,308,324,292,78,62,95,283,276,293,53,63,46,300,293,276,70,46,63,447,264,345,227,116,34,372,345,264,143,34,116,352,345,346,123,117,116,340,346,345,111,116,117,1,19,274,1,44,19,354,274,19,125,19,44,248,281,456,3,236,51,363,456,281,134,51,236,425,426,427,205,207,206,436,427,426,216,206,207,380,381,252,153,22,154,256,252,381,26,154,22,391,393,269,165,39,167,267,269,393,37,167,39,199,428,200,199,200,208,421,200,428,201,208,200,330,329,266,101,36,100,371,266,329,142,100,36,422,432,273,202,43,212,287,273,432,57,212,43,290,250,328,60,99,20,462,328,250,242,20,99,258,286,385,28,158,56,384,385,286,157,56,158,342,446,353,113,124,226,265,353,446,35,226,124,257,386,259,27,29,159,387,259,386,160,159,29,430,422,431,210,211,202,424,431,422,204,202,211,445,342,276,225,46,113,353,276,342,124,113,46,424,422,335,204,106,202,273,335,422,43,202,106,306,292,307,76,77,62,325,307,292,96,62,77,366,447,352,137,123,227,345,352,447,116,227,123,302,268,303,72,73,38,271,303,268,41,38,73,371,358,266,142,36,129,423,266,358,203,129,36,327,294,460,98,240,64,455,460,294,235,64,240,294,331,278,64,48,102,279,278,331,49,102,48,303,271,304,73,74,41,272,304,271,42,41,74,427,436,434,207,214,216,432,434,436,212,216,214,304,272,408,74,184,42,407,408,272,183,42,184,394,430,395,169,170,210,431,395,430,211,210,170,395,369,378,170,149,140,400,378,369,176,140,149,296,334,299,66,69,105,333,299,334,104,105,69,417,168,351,193,122,168,6,351,168,6,168,122,280,411,352,50,123,187,376,352,411,147,187,123,319,320,325,89,96,90,307,325,320,77,90,96,285,295,336,55,107,65,296,336,295,66,65,107,404,320,403,180,179,90,319,403,320,89,90,179,330,348,329,101,100,119,349,329,348,120,119,100,334,293,333,105,104,63,298,333,293,68,63,104,323,454,366,93,137,234,447,366,454,227,234,137,16,315,15,16,15,85,316,15,315,86,85,15,429,279,358,209,129,49,331,358,279,102,49,129,15,316,14,15,14,86,317,14,316,87,86,14,8,285,9,8,9,55,336,9,285,107,55,9,329,349,277,100,47,120,350,277,349,121,120,47,252,253,380,22,153,23,374,380,253,145,23,153,402,403,318,178,88,179,319,318,403,89,179,88,351,6,419,122,196,6,197,419,6,197,6,196,324,318,325,95,96,88,319,325,318,89,88,96,397,367,365,172,136,138,364,365,367,135,138,136,288,435,397,58,172,215,367,397,435,138,215,172,438,439,344,218,115,219,278,344,439,48,219,115,271,311,272,41,42,81,310,272,311,80,81,42,5,281,195,5,195,51,248,195,281,3,51,195,273,287,375,43,146,57,291,375,287,61,57,146,396,428,175,171,175,208,199,175,428,199,208,175,268,312,271,38,41,82,311,271,312,81,82,41,444,445,283,224,53,225,276,283,445,46,225,53,254,339,373,24,144,110,390,373,339,163,110,144,295,282,296,65,66,52,334,296,282,105,52,66,346,448,347,117,118,228,449,347,448,229,228,118,454,356,447,234,227,127,264,447,356,34,127,227,336,296,337,107,108,66,299,337,296,69,66,108,151,337,10,151,10,108,338,10,337,109,108,10,278,439,294,48,64,219,455,294,439,235,219,64,407,415,292,183,62,191,308,292,415,78,191,62,358,371,429,129,209,142,355,429,371,126,142,209,345,372,340,116,111,143,265,340,372,35,143,111,388,390,466,161,246,163,249,466,390,7,163,246,352,346,280,123,50,117,347,280,346,118,117,50,295,442,282,65,52,222,443,282,442,223,222,52,19,94,354,19,125,94,370,354,94,141,94,125,295,285,442,65,222,55,441,442,285,221,55,222,419,197,248,196,3,197,195,248,197,195,197,3,359,263,255,130,25,33,249,255,263,7,33,25,275,274,440,45,220,44,457,440,274,237,44,220,300,383,301,70,71,156,368,301,383,139,156,71,417,351,465,193,245,122,412,465,351,188,122,245,466,263,467,246,247,33,359,467,263,130,33,247,389,251,368,162,139,21,301,368,251,71,21,139,374,386,380,145,153,159,385,380,386,158,159,153,379,394,378,150,149,169,395,378,394,170,169,149,351,419,412,122,188,196,399,412,419,174,196,188,426,322,436,206,216,92,410,436,322,186,92,216,387,373,388,160,161,144,390,388,373,163,144,161,393,326,164,167,164,97,2,164,326,2,97,164,354,370,461,125,241,141,462,461,370,242,141,241,0,267,164,0,164,37,393,164,267,167,37,164,11,12,302,11,72,12,268,302,12,38,12,72,386,374,387,159,160,145,373,387,374,144,145,160,12,13,268,12,38,13,312,268,13,82,13,38,293,300,298,63,68,70,301,298,300,71,70,68,340,265,261,111,31,35,446,261,265,226,35,31,380,385,381,153,154,158,384,381,385,157,158,154,280,330,425,50,205,101,266,425,330,36,101,205,423,391,426,203,206,165,322,426,391,92,165,206,429,355,420,209,198,126,437,420,355,217,126,198,391,327,393,165,167,98,326,393,327,97,98,167,457,438,440,237,220,218,344,440,438,115,218,220,382,362,341,155,112,133,463,341,362,243,133,112,457,461,459,237,239,241,458,459,461,238,241,239,434,430,364,214,135,210,394,364,430,169,210,135,414,463,398,190,173,243,362,398,463,133,243,173,262,428,369,32,140,208,396,369,428,171,208,140,457,274,461,237,241,44,354,461,274,125,44,241,316,403,317,86,87,179,402,317,403,178,179,87,315,404,316,85,86,180,403,316,404,179,180,86,314,405,315,84,85,181,404,315,405,180,181,85,313,406,314,83,84,182,405,314,406,181,182,84,418,406,421,194,201,182,313,421,406,83,182,201,366,401,323,137,93,177,361,323,401,132,177,93,408,407,306,184,76,183,292,306,407,62,183,76,408,306,409,184,185,76,291,409,306,61,76,185,410,409,287,186,57,185,291,287,409,61,185,57,436,410,432,216,212,186,287,432,410,57,186,212,434,416,427,214,207,192,411,427,416,187,192,207,264,368,372,34,143,139,383,372,368,156,139,143,457,459,438,237,218,239,309,438,459,79,239,218,352,376,366,123,137,147,401,366,376,177,147,137,4,1,275,4,45,1,274,275,1,44,1,45,428,262,421,208,201,32,418,421,262,194,32,201,327,358,294,98,64,129,331,294,358,102,129,64,367,435,416,138,192,215,433,416,435,213,215,192,455,439,289,235,59,219,392,289,439,166,219,59,328,462,326,99,97,242,370,326,462,141,242,97,326,370,2,97,2,141,94,2,370,94,141,2,460,455,305,240,75,235,289,305,455,59,235,75,448,339,449,228,229,110,254,449,339,24,110,229,261,446,255,31,25,226,359,255,446,130,226,25,449,254,450,229,230,24,253,450,254,23,24,230,450,253,451,230,231,23,252,451,253,22,23,231,451,252,452,231,232,22,256,452,252,26,22,232,256,341,452,26,232,112,453,452,341,233,112,232,413,464,414,189,190,244,463,414,464,243,244,190,441,413,286,221,56,189,414,286,413,190,189,56,441,286,442,221,222,56,258,442,286,28,56,222,442,258,443,222,223,28,257,443,258,27,28,223,444,443,259,224,29,223,257,259,443,27,223,29,259,260,444,29,224,30,445,444,260,225,30,224,260,467,445,30,225,247,342,445,467,113,247,225,250,309,458,20,238,79,459,458,309,239,79,238,290,305,392,60,166,75,289,392,305,59,75,166,460,305,328,240,99,75,290,328,305,60,75,99,376,433,401,147,177,213,435,401,433,215,213,177,250,290,309,20,79,60,392,309,290,166,60,79,411,416,376,187,147,192,433,376,416,213,192,147,341,463,453,112,233,243,464,453,463,244,243,233,453,464,357,233,128,244,465,357,464,245,244,128,412,343,465,188,245,114,357,465,343,128,114,245,437,343,399,217,174,114,412,399,343,188,114,174,363,440,360,134,131,220,344,360,440,115,220,131,456,420,399,236,174,198,437,399,420,217,198,174,456,363,420,236,198,134,360,420,363,131,134,198,361,401,288,132,58,177,435,288,401,215,177,58,353,265,383,124,156,35,372,383,265,143,35,156,255,249,339,25,110,7,390,339,249,163,7,110,261,255,448,31,228,25,339,448,255,110,25,228,14,317,13,14,13,87,312,13,317,82,87,13,317,402,312,87,82,178,311,312,402,81,178,82,402,318,311,178,81,88,310,311,318,80,88,81,318,324,310,88,80,95,415,310,324,191,95,80]);

const FACE_OVAL_INDICES = [
  10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];

const statusEl = document.getElementById("status");
const stageEl = document.getElementById("stage");
const dropzoneEl = document.getElementById("dropzone");
const scanlineEl = document.getElementById("scanline");
const uploadBtn = document.getElementById("uploadBtn");
const motionBtn = document.getElementById("motionBtn");
const fileInput = document.getElementById("fileInput");
const settingsBtn = document.getElementById("settingsBtn");
const settingsPanel = document.getElementById("settingsPanel");
const tiltSlider = document.getElementById("tiltSlider");
const speedSlider = document.getElementById("speedSlider");
const tiltValueEl = document.getElementById("tiltValue");
const speedValueEl = document.getElementById("speedValue");

let renderer = null;
let scene = null;
let camera = null;
let mesh = null;
let faceMesh = null;
let depthEstimator = null;
let faceLandmarker = null;
let activeObjectUrl = null;
let orientationCalibration = null;
let tiltRangeDegrees = DEFAULT_TILT_RANGE_DEGREES;
let smoothingFactor = DEFAULT_SMOOTHING_FACTOR;

const targetOffset = { x: 0, y: 0 };
const currentOffset = { x: 0, y: 0 };
let targetCameraZ = CAMERA_BASE_Z;
let currentCameraZ = CAMERA_BASE_Z;

const activePointers = new Map();
let pinchStartDistance = null;
let pinchStartCameraZ = CAMERA_BASE_Z;

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.classList.toggle("error", isError);
}

function revokeActiveObjectUrl() {
  if (activeObjectUrl) {
    URL.revokeObjectURL(activeObjectUrl);
    activeObjectUrl = null;
  }
}

function initScene() {
  const width = stageEl.clientWidth;
  const height = stageEl.clientHeight;

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(width, height);
  renderer.setClearColor(0x0b0b0c, 1);
  stageEl.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
  camera.position.set(0, 0, CAMERA_BASE_Z);
  camera.lookAt(0, 0, 0);

  window.addEventListener("resize", handleResize);
  stageEl.addEventListener("pointerdown", handlePointerDown);
  stageEl.addEventListener("pointermove", handlePointerMove);
  stageEl.addEventListener("pointerup", handlePointerUp);
  stageEl.addEventListener("pointercancel", handlePointerUp);
  stageEl.addEventListener("pointerleave", handlePointerLeave);

  requestAnimationFrame(renderLoop);
}

function handleResize() {
  if (!renderer || !camera) return;
  const width = stageEl.clientWidth;
  const height = stageEl.clientHeight;
  renderer.setSize(width, height);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

function getPointerDistance() {
  const points = Array.from(activePointers.values());
  const deltaX = points[0].x - points[1].x;
  const deltaY = points[0].y - points[1].y;
  return Math.hypot(deltaX, deltaY);
}

function applyPanFromPoint(clientX, clientY) {
  if (orientationCalibration) return;
  const rect = stageEl.getBoundingClientRect();
  const normalizedX = (clientX - rect.left) / rect.width - 0.5;
  const normalizedY = (clientY - rect.top) / rect.height - 0.5;
  targetOffset.x = normalizedX * PARALLAX_RANGE;
  targetOffset.y = normalizedY * PARALLAX_RANGE;
}

function handlePointerDown(event) {
  activePointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (activePointers.size === 2) {
    pinchStartDistance = getPointerDistance();
    pinchStartCameraZ = targetCameraZ;
  }
}

function handlePointerMove(event) {
  if (event.pointerType === "mouse" && !activePointers.has(event.pointerId)) {
    applyPanFromPoint(event.clientX, event.clientY);
    return;
  }

  if (!activePointers.has(event.pointerId)) return;
  activePointers.set(event.pointerId, { x: event.clientX, y: event.clientY });

  if (activePointers.size === 2 && pinchStartDistance) {
    const currentDistance = getPointerDistance();
    const distanceDelta = currentDistance - pinchStartDistance;
    const proposedZ = pinchStartCameraZ - distanceDelta * PINCH_SENSITIVITY;
    targetCameraZ = Math.max(CAMERA_MIN_Z, Math.min(CAMERA_MAX_Z, proposedZ));
    return;
  }

  if (activePointers.size === 1) {
    applyPanFromPoint(event.clientX, event.clientY);
  }
}

function handlePointerUp(event) {
  activePointers.delete(event.pointerId);
  if (activePointers.size < 2) {
    pinchStartDistance = null;
  }
  if (activePointers.size === 0 && event.pointerType === "mouse" && !orientationCalibration) {
    targetOffset.x = 0;
    targetOffset.y = 0;
  }
}

function handlePointerLeave(event) {
  if (event.pointerType !== "mouse") return;
  if (orientationCalibration) return;
  targetOffset.x = 0;
  targetOffset.y = 0;
}

function renderLoop() {
  requestAnimationFrame(renderLoop);
  currentOffset.x += (targetOffset.x - currentOffset.x) * smoothingFactor;
  currentOffset.y += (targetOffset.y - currentOffset.y) * smoothingFactor;
  currentCameraZ += (targetCameraZ - currentCameraZ) * smoothingFactor;
  if (camera) {
    camera.position.x = currentOffset.x;
    camera.position.y = -currentOffset.y;
    camera.position.z = currentCameraZ;
    camera.lookAt(0, 0, 0);
  }
  if (faceMesh) {
    faceMesh.rotation.y = -(currentOffset.x / PARALLAX_RANGE) * FACE_YAW_LIMIT_RADIANS;
    faceMesh.rotation.x = (currentOffset.y / PARALLAX_RANGE) * FACE_PITCH_LIMIT_RADIANS;
  }
  if (renderer && scene && camera) {
    renderer.render(scene, camera);
  }
}

function handleOrientation(event) {
  if (event.beta === null || event.gamma === null) return;
  if (!orientationCalibration) {
    orientationCalibration = { beta: event.beta, gamma: event.gamma };
  }
  const deltaBeta = event.beta - orientationCalibration.beta;
  const deltaGamma = event.gamma - orientationCalibration.gamma;
  const clampedBeta = Math.max(-tiltRangeDegrees, Math.min(tiltRangeDegrees, deltaBeta));
  const clampedGamma = Math.max(-tiltRangeDegrees, Math.min(tiltRangeDegrees, deltaGamma));
  targetOffset.x = (clampedGamma / tiltRangeDegrees) * PARALLAX_RANGE;
  targetOffset.y = (clampedBeta / tiltRangeDegrees) * PARALLAX_RANGE;
}

async function enableMotion() {
  try {
    if (typeof DeviceOrientationEvent !== "undefined" &&
        typeof DeviceOrientationEvent.requestPermission === "function") {
      const permission = await DeviceOrientationEvent.requestPermission();
      if (permission !== "granted") {
        setStatus("لم يُمنح إذن الوصول إلى المستشعرات", true);
        return;
      }
    }
    orientationCalibration = null;
    window.addEventListener("deviceorientation", handleOrientation);
    motionBtn.disabled = true;
    motionBtn.textContent = "الجيروسكوب مفعّل";
    setStatus("جاهز — أملْ الهاتف لتحريك المنظور");
  } catch (error) {
    console.error(error);
    setStatus("تعذّر تفعيل الجيروسكوب", true);
  }
}

function disposeMesh() {
  if (!mesh) return;
  scene.remove(mesh);
  mesh.geometry.dispose();
  mesh.material.map.dispose();
  mesh.material.dispose();
  mesh = null;
}

function disposeFaceMesh() {
  if (!faceMesh) return;
  scene.remove(faceMesh);
  faceMesh.geometry.dispose();
  faceMesh.material.map.dispose();
  faceMesh.material.dispose();
  faceMesh = null;
}

function buildDepthCanvas(depthImage) {
  const channels = depthImage.channels || 1;
  const canvas = document.createElement("canvas");
  canvas.width = depthImage.width;
  canvas.height = depthImage.height;
  const context = canvas.getContext("2d");
  const imageData = context.createImageData(depthImage.width, depthImage.height);
  const source = depthImage.data;
  const pixelCount = depthImage.width * depthImage.height;

  for (let i = 0; i < pixelCount; i++) {
    const value = source[i * channels];
    const offset = i * 4;
    imageData.data[offset] = value;
    imageData.data[offset + 1] = value;
    imageData.data[offset + 2] = value;
    imageData.data[offset + 3] = 255;
  }
  context.putImageData(imageData, 0, 0);
  return canvas;
}

function applyDepthMask(photoCanvas, depthCanvas) {
  const photoContext = photoCanvas.getContext("2d");
  const photoImageData = photoContext.getImageData(0, 0, photoCanvas.width, photoCanvas.height);
  const depthContext = depthCanvas.getContext("2d");
  const depthImageData = depthContext.getImageData(0, 0, depthCanvas.width, depthCanvas.height);
  const photoPixelCount = photoCanvas.width * photoCanvas.height;

  for (let i = 0; i < photoPixelCount; i++) {
    const photoX = i % photoCanvas.width;
    const photoY = Math.floor(i / photoCanvas.width);
    const depthX = Math.min(depthCanvas.width - 1, Math.floor((photoX / photoCanvas.width) * depthCanvas.width));
    const depthY = Math.min(depthCanvas.height - 1, Math.floor((photoY / photoCanvas.height) * depthCanvas.height));
    const depthValue = depthImageData.data[(depthY * depthCanvas.width + depthX) * 4] / 255;
    if (depthValue < BACKGROUND_DEPTH_THRESHOLD) {
      photoImageData.data[i * 4 + 3] = 0;
    }
  }
  photoContext.putImageData(photoImageData, 0, 0);
}

function computeBoundingBox(points) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const point of points) {
    minX = Math.min(minX, point.x);
    minY = Math.min(minY, point.y);
    maxX = Math.max(maxX, point.x);
    maxY = Math.max(maxY, point.y);
  }
  return { minX, minY, maxX, maxY };
}

function isPointInPolygon(x, y, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersects = (yi > y) !== (yj > y) &&
      x < ((xj - xi) * (y - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

function maskFaceOval(photoCanvas, ovalPoints) {
  const context = photoCanvas.getContext("2d");
  const imageData = context.getImageData(0, 0, photoCanvas.width, photoCanvas.height);
  const bounds = computeBoundingBox(ovalPoints);
  const minX = Math.max(0, Math.floor(bounds.minX));
  const minY = Math.max(0, Math.floor(bounds.minY));
  const maxX = Math.min(photoCanvas.width - 1, Math.ceil(bounds.maxX));
  const maxY = Math.min(photoCanvas.height - 1, Math.ceil(bounds.maxY));

  for (let y = minY; y <= maxY; y++) {
    for (let x = minX; x <= maxX; x++) {
      if (isPointInPolygon(x, y, ovalPoints)) {
        const pixelIndex = (y * photoCanvas.width + x) * 4;
        imageData.data[pixelIndex + 3] = 0;
      }
    }
  }
  context.putImageData(imageData, 0, 0);
}

function buildFaceGeometry(landmarks, planeWidth, planeHeight) {
  const positions = new Float32Array(landmarks.length * 3);
  const uvs = new Float32Array(landmarks.length * 2);

  for (let i = 0; i < landmarks.length; i++) {
    const landmark = landmarks[i];
    const u = landmark.x;
    const v = 1 - landmark.y;
    positions[i * 3] = (u - 0.5) * planeWidth;
    positions[i * 3 + 1] = (v - 0.5) * planeHeight;
    positions[i * 3 + 2] = -landmark.z * FACE_DEPTH_SCALE * planeHeight;
    uvs[i * 2] = u;
    uvs[i * 2 + 1] = v;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setIndex(new THREE.BufferAttribute(FACE_MESH_INDICES, 1));
  geometry.computeVertexNormals();
  return geometry;
}

function buildMesh(photoImage, depthCanvas, faceLandmarks) {
  const depthContext = depthCanvas.getContext("2d");
  const depthData = depthContext.getImageData(0, 0, depthCanvas.width, depthCanvas.height).data;

  const aspect = photoImage.width / photoImage.height;
  const planeHeight = 3.2;
  const planeWidth = planeHeight * aspect;

  const geometry = new THREE.PlaneGeometry(planeWidth, planeHeight, SEGMENTS, SEGMENTS);
  const position = geometry.attributes.position;
  const uv = geometry.attributes.uv;

  for (let i = 0; i < position.count; i++) {
    const u = uv.getX(i);
    const v = uv.getY(i);
    const pixelX = Math.min(depthCanvas.width - 1, Math.floor(u * depthCanvas.width));
    const pixelY = Math.min(depthCanvas.height - 1, Math.floor((1 - v) * depthCanvas.height));
    const pixelOffset = (pixelY * depthCanvas.width + pixelX) * 4;
    const depthValue = depthData[pixelOffset] / 255;
    position.setZ(i, depthValue * DISPLACEMENT_SCALE);
  }
  position.needsUpdate = true;
  geometry.computeVertexNormals();

  const backgroundCanvas = document.createElement("canvas");
  backgroundCanvas.width = photoImage.width;
  backgroundCanvas.height = photoImage.height;
  backgroundCanvas.getContext("2d").drawImage(photoImage, 0, 0);
  applyDepthMask(backgroundCanvas, depthCanvas);

  if (faceLandmarks) {
    const ovalPixelPoints = FACE_OVAL_INDICES.map((index) => ({
      x: faceLandmarks[index].x * photoImage.width,
      y: faceLandmarks[index].y * photoImage.height,
    }));
    maskFaceOval(backgroundCanvas, ovalPixelPoints);
  }

  const backgroundTexture = new THREE.CanvasTexture(backgroundCanvas);
  backgroundTexture.colorSpace = THREE.SRGBColorSpace;

  const backgroundMaterial = new THREE.MeshBasicMaterial({
    map: backgroundTexture,
    transparent: true,
    alphaTest: 0.5,
    side: THREE.DoubleSide,
  });
  disposeMesh();
  mesh = new THREE.Mesh(geometry, backgroundMaterial);
  scene.add(mesh);

  disposeFaceMesh();
  if (faceLandmarks) {
    const facePhotoCanvas = document.createElement("canvas");
    facePhotoCanvas.width = photoImage.width;
    facePhotoCanvas.height = photoImage.height;
    facePhotoCanvas.getContext("2d").drawImage(photoImage, 0, 0);

    const faceTexture = new THREE.CanvasTexture(facePhotoCanvas);
    faceTexture.colorSpace = THREE.SRGBColorSpace;

    const faceGeometry = buildFaceGeometry(faceLandmarks, planeWidth, planeHeight);
    const faceMaterial = new THREE.MeshBasicMaterial({
      map: faceTexture,
      side: THREE.DoubleSide,
    });
    faceMesh = new THREE.Mesh(faceGeometry, faceMaterial);
    scene.add(faceMesh);
  }
}

async function ensureEstimator(onProgress) {
  if (depthEstimator) return depthEstimator;
  depthEstimator = await pipeline("depth-estimation", "Xenova/depth-anything-small-hf", {
    progress_callback: onProgress,
  });
  return depthEstimator;
}

async function ensureFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;
  const filesetResolver = await FilesetResolver.forVisionTasks(FACE_VISION_WASM_PATH);
  faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
    baseOptions: { modelAssetPath: FACE_MODEL_ASSET_PATH },
    runningMode: "IMAGE",
    numFaces: 1,
  });
  return faceLandmarker;
}

function detectFaceLandmarks(landmarker, photoImage) {
  const detection = landmarker.detect(photoImage);
  if (!detection || !detection.faceLandmarks || detection.faceLandmarks.length === 0) {
    return null;
  }
  const landmarks = detection.faceLandmarks[0];
  if (landmarks.length !== FACE_LANDMARK_COUNT) {
    return null;
  }
  return landmarks;
}

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("تعذّر قراءة الصورة"));
    image.src = url;
  });
}

function validateFile(file) {
  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    return "نوع الملف غير مدعوم، استخدم JPG أو PNG أو WebP";
  }
  if (file.size > MAX_FILE_BYTES) {
    return "حجم الصورة يتجاوز الحد المسموح (15 ميجابايت)";
  }
  return null;
}

async function processFile(file) {
  const validationError = validateFile(file);
  if (validationError) {
    setStatus(validationError, true);
    return;
  }

  dropzoneEl.style.display = "none";
  scanlineEl.classList.add("active");
  uploadBtn.disabled = true;
  motionBtn.disabled = true;

  revokeActiveObjectUrl();
  const localObjectUrl = URL.createObjectURL(file);
  activeObjectUrl = localObjectUrl;

  try {
    setStatus("جارٍ تحميل الصورة");
    const photoImage = await loadImageElement(localObjectUrl);

    setStatus("جارٍ تحميل نموذج تقدير العمق… 0%");
    const estimator = await ensureEstimator((progress) => {
      if (progress && typeof progress.progress === "number") {
        setStatus(`جارٍ تحميل نموذج تقدير العمق… ${Math.round(progress.progress)}%`);
      }
    });

    setStatus("جارٍ استخراج خريطة العمق");
    const result = await estimator(localObjectUrl);
    const depthCanvas = buildDepthCanvas(result.depth);

    setStatus("جارٍ تحميل نموذج ملامح الوجه");
    let faceLandmarks = null;
    try {
      const landmarker = await ensureFaceLandmarker();
      faceLandmarks = detectFaceLandmarks(landmarker, photoImage);
    } catch (faceError) {
      console.error(faceError);
      faceLandmarks = null;
    }

    setStatus("جارٍ بناء المشهد");
    if (!renderer) {
      initScene();
    }
    buildMesh(photoImage, depthCanvas, faceLandmarks);
    revokeActiveObjectUrl();

    scanlineEl.classList.remove("active");
    uploadBtn.disabled = false;
    uploadBtn.textContent = "صورة أخرى";

    const supportsOrientation = typeof DeviceOrientationEvent !== "undefined";
    motionBtn.disabled = !supportsOrientation;
    motionBtn.textContent = supportsOrientation ? "تفعيل الجيروسكوب" : "غير متاح على هذا الجهاز";
    const faceNote = faceLandmarks ? "، والوجه قابل للدوران المستقل" : "";
    setStatus(supportsOrientation
      ? `جاهز — أملْ الهاتف، أو اسحب بإصبع واحد للتحريك، وقرّب إصبعين أو باعدهما للتحكم بالعمق${faceNote}`
      : `جاهز — اسحب بإصبع واحد للتحريك، وقرّب إصبعين أو باعدهما للتحكم بالعمق${faceNote}`);
  } catch (error) {
    console.error(error);
    revokeActiveObjectUrl();
    scanlineEl.classList.remove("active");
    dropzoneEl.style.display = "flex";
    uploadBtn.disabled = false;
    setStatus("تعذّرت معالجة الصورة، جرّب صورة أخرى", true);
  }
}

uploadBtn.addEventListener("click", () => fileInput.click());
motionBtn.addEventListener("click", enableMotion);
fileInput.addEventListener("change", (event) => {
  const file = event.target.files && event.target.files[0];
  fileInput.value = "";
  if (file) processFile(file);
});

settingsBtn.addEventListener("click", () => {
  const isOpen = settingsPanel.classList.toggle("open");
  settingsBtn.classList.toggle("settings-active", isOpen);
});

tiltSlider.addEventListener("input", () => {
  tiltRangeDegrees = Number(tiltSlider.value);
  tiltValueEl.textContent = `${tiltRangeDegrees}°`;
  orientationCalibration = null;
});

speedSlider.addEventListener("input", () => {
  smoothingFactor = Number(speedSlider.value) / 100;
  speedValueEl.textContent = smoothingFactor.toFixed(2);
});

setStatus("بانتظار الصورة");
