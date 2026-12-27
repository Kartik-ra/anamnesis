// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Face tracking in a background thread, so the page never stalls while MediaPipe runs.
import { asset } from '../base.js';
import { FaceLandmarker, FilesetResolver, ImageSegmenter } from '@mediapipe/tasks-vision';

// MediaPipe loads its wasm glue with a dynamic import. Give it one the dev server will not
// rewrite (MediaPipe uses self.import when it exists).
// Each task re-imports the glue and expects it to run again, so make every import unique.
const dynamicImport = new Function('url', 'return import(url)');
let importCount = 0;
self.import = (url) => dynamicImport(`${url}${String(url).includes('?') ? '&' : '?'}task=${++importCount}`);

let landmarker = null;
let stillLandmarker = null; // IMAGE mode, for one still picture (the cartoon key picture)
let fileset = null;
let segmenter = null; // person/background separation, used once per picture (not per frame)
let lastT = -1;

async function create(fileset, delegate) {
  return FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: asset('models/face_landmarker.task'), delegate },
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
}

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    try {
      fileset = await FilesetResolver.forVisionTasks(asset('mediapipe-wasm'), true);
      let delegate = 'GPU';
      try {
        landmarker = await create(fileset, 'GPU');
      } catch {
        delegate = 'CPU';
        landmarker = await create(fileset, 'CPU');
      }
      segmenter = await ImageSegmenter.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: asset('models/selfie_segmenter.tflite'), delegate: 'CPU' },
        runningMode: 'IMAGE',
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      });
      self.postMessage({ type: 'ready', delegate });
    } catch (err) {
      self.postMessage({ type: 'error', message: String(err && err.message ? err.message : err) });
    }
    return;
  }
  if (m.type === 'still') {
    // Face points of one still picture (no tracking state shared with the live stream).
    const { bitmap, id } = m;
    let out = { type: 'still', id, landmarks: null };
    try {
      if (!stillLandmarker) {
        stillLandmarker = await FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: asset('models/face_landmarker.task'), delegate: 'CPU' },
          runningMode: 'IMAGE',
          numFaces: 1,
        });
      }
      const r = stillLandmarker.detect(bitmap);
      if (r.faceLandmarks && r.faceLandmarks.length) {
        const lm = r.faceLandmarks[0];
        const pts = new Float32Array(lm.length * 3);
        for (let i = 0; i < lm.length; i++) {
          pts[i * 3] = lm[i].x;
          pts[i * 3 + 1] = lm[i].y;
          pts[i * 3 + 2] = lm[i].z;
        }
        out.landmarks = pts;
      }
    } catch (err) {
      out.error = String(err);
    } finally {
      bitmap.close();
    }
    self.postMessage(out, out.landmarks ? [out.landmarks.buffer] : []);
    return;
  }
  if (m.type === 'segment') {
    const { bitmap, id } = m;
    let out = { type: 'mask', id, width: 0, height: 0, data: null };
    try {
      const r = segmenter.segment(bitmap);
      const masks = r.confidenceMasks;
      const mask = masks[masks.length - 1];
      const f = mask.getAsFloat32Array();
      const data = new Uint8Array(f.length);
      for (let i = 0; i < f.length; i++) data[i] = Math.max(0, Math.min(255, Math.round(f[i] * 255)));
      out = { type: 'mask', id, width: mask.width, height: mask.height, data };
      r.close();
    } catch (err) {
      out.error = String(err);
    } finally {
      bitmap.close();
    }
    self.postMessage(out, out.data ? [out.data.buffer] : []);
    return;
  }
  if (m.type === 'frame') {
    const { bitmap } = m;
    const t = Math.max(Math.round(m.t), lastT + 1);
    lastT = t;
    const out = { type: 'result', t: m.t, width: bitmap.width, height: bitmap.height, found: false, ms: 0 };
    const transfer = [];
    try {
      const t0 = performance.now();
      const r = landmarker.detectForVideo(bitmap, t);
      out.ms = performance.now() - t0;
      if (r.faceLandmarks && r.faceLandmarks.length) {
        out.found = true;
        const lm = r.faceLandmarks[0];
        const pts = new Float32Array(lm.length * 3);
        for (let i = 0; i < lm.length; i++) {
          pts[i * 3] = lm[i].x;
          pts[i * 3 + 1] = lm[i].y;
          pts[i * 3 + 2] = lm[i].z;
        }
        out.landmarks = pts;
        transfer.push(pts.buffer);
        if (r.faceBlendshapes && r.faceBlendshapes.length) {
          out.blendshapes = r.faceBlendshapes[0].categories.map((c) => [c.categoryName, c.score]);
        }
        if (r.facialTransformationMatrixes && r.facialTransformationMatrixes.length) {
          out.matrix = Float32Array.from(r.facialTransformationMatrixes[0].data);
        }
      }
    } catch (err) {
      out.error = String(err);
    } finally {
      bitmap.close();
    }
    self.postMessage(out, transfer);
  }
};
