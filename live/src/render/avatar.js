// Anamnesis, (c) 2026 the Anamnesis team. See LICENSE.
// Receiver-side renderer: a 3D head with the 52 standard expression shapes (privacy mode).
// Also used as a virtual camera for the synthetic talker when no webcam is available.
import { asset } from '../base.js';

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { BLENDSHAPES, CHANNELS, POSE_OFFSET } from '../codec/schema.js';
import { AvatarStyle } from './avatarStyle.js';

const NO_SUFFIX = new Set(['jawLeft', 'jawRight', 'mouthLeft', 'mouthRight']);
function arkitName(name) {
  if (NO_SUFFIX.has(name)) return name;
  if (name.endsWith('Left')) return name.slice(0, -4) + '_L';
  if (name.endsWith('Right')) return name.slice(0, -5) + '_R';
  return name;
}

const idx = (n) => CHANNELS.indexOf(n);
const LOOK = {
  inL: idx('eyeLookInLeft'), outL: idx('eyeLookOutLeft'), upL: idx('eyeLookUpLeft'), downL: idx('eyeLookDownLeft'),
  inR: idx('eyeLookInRight'), outR: idx('eyeLookOutRight'), upR: idx('eyeLookUpRight'), downR: idx('eyeLookDownRight'),
};

export class AvatarRenderer {
  constructor(canvas, { background = null, width = 0, height = 0, styled = false } = {}) {
    this.styled = styled;
    this.canvas = canvas;
    this.fixedSize = width && height ? [width, height] : null;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: !background, preserveDrawingBuffer: !!background });
    this.renderer.setPixelRatio(this.fixedSize ? 1 : Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.scene = new THREE.Scene();
    if (background) this.scene.background = new THREE.Color(background);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
    this.pivot = new THREE.Group();
    this.scene.add(this.pivot);
    this.targets = []; // [{ mesh, map: Int16Array(channel -> morph index) }]
    this.ready = false;
    this.baseTz = null;
  }

  async load(url = asset('models/facecap.glb')) {
    const ktx2 = new KTX2Loader().setTranscoderPath(asset('basis/')).detectSupport(this.renderer);
    const loader = new GLTFLoader().setKTX2Loader(ktx2).setMeshoptDecoder(MeshoptDecoder);
    const gltf = await loader.loadAsync(url);
    const model = gltf.scene;
    // Centre the head on the pivot so rotations happen around the neck/head centre.
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const centre = box.getCenter(new THREE.Vector3());
    model.position.sub(centre);
    this.pivot.add(model);
    this.headSize = size.y;
    this.camera.position.set(0, size.y * 0.04, size.y * 1.9);
    this.camera.lookAt(0, size.y * 0.02, 0);
    model.traverse((o) => {
      if (o.isMesh && o.morphTargetDictionary) {
        const map = new Int16Array(BLENDSHAPES.length).fill(-1);
        BLENDSHAPES.forEach((n, i) => {
          const k = o.morphTargetDictionary[arkitName(n)];
          if (k !== undefined) map[i] = k;
        });
        this.targets.push({ mesh: o, map });
      }
    });
    this.eyeL = model.getObjectByName('eyeLeft');
    this.eyeR = model.getObjectByName('eyeRight');
    this.ready = true;
    if (this.styled) {
      this.look = new AvatarStyle(this);
      this.look.set(this.pendingStyle || 'masculine');
    }
    this.resize();
  }

  resize() {
    const [w, h] = this.fixedSize || [this.canvas.clientWidth || 320, this.canvas.clientHeight || 240];
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  apply(values) {
    if (!this.ready) return;
    for (const { mesh, map } of this.targets) {
      const inf = mesh.morphTargetInfluences;
      for (let i = 0; i < map.length; i++) if (map[i] >= 0) inf[map[i]] = Math.max(0, Math.min(1, values[i]));
    }
    const p = values[POSE_OFFSET];
    const y = values[POSE_OFFSET + 1];
    const r = values[POSE_OFFSET + 2];
    this.pivot.rotation.set(p, y, r, 'YXZ');
    if (this.baseTz === null && values[POSE_OFFSET + 5] < -5) this.baseTz = values[POSE_OFFSET + 5];
    const k = this.headSize / 22; // MediaPipe head is ~22 cm tall
    this.pivot.position.set(values[POSE_OFFSET + 3] * k * 0.5, values[POSE_OFFSET + 4] * k * 0.5,
      this.baseTz === null ? 0 : (values[POSE_OFFSET + 5] - this.baseTz) * k * 0.3);
    if (this.look) this.look.apply(values);
    if (this.eyeL && this.eyeR) {
      const v = values;
      this.eyeL.rotation.set((v[LOOK.downL] - v[LOOK.upL]) * 0.45, (v[LOOK.inL] - v[LOOK.outL]) * 0.6, 0);
      this.eyeR.rotation.set((v[LOOK.downR] - v[LOOK.upR]) * 0.45, (v[LOOK.outR] - v[LOOK.inR]) * 0.6, 0);
    }
  }

  setStyle(style) {
    if (this.look) this.look.set(style);
    else this.pendingStyle = style;
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}
