import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export class VaultGraph3D {
  constructor(container, onHover) {
    this.container = container;
    this.onHover = onHover;
    this.pickables = [];
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();

    try {
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch (e) {
      container.innerHTML = '<div style="display:grid;place-items:center;height:100%;color:var(--text-muted)">WebGL unavailable.</div>';
      return;
    }

    const w = container.clientWidth || 420;
    const h = container.clientHeight || 470;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, w / h, 0.1, 200);
    this.camera.position.set(4.5, 3.4, 5.0);
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    container.prepend(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.9));

    this.bgGroup = new THREE.Group();
    this.qGroup = new THREE.Group();
    this.scene.add(this.bgGroup, this.qGroup);

    this.renderer.domElement.addEventListener('pointermove', (e) => {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hits = this.raycaster.intersectObjects(this.pickables, false);
      if (hits.length > 0) this.onHover(hits[0].object.userData.label);
    });

    this.animate();
  }

  setBackground(sample) {
    if (!this.renderer) return;
    const pos = [];
    (sample || []).forEach((s) => pos.push(s.xyz[0], s.xyz[1], s.xyz[2]));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    this.bgGroup.add(new THREE.Points(geo, new THREE.PointsMaterial({ size: 0.045, color: 0xa78bfa, transparent: true, opacity: 0.4 })));
  }

  highlightQuery(qXyz, hits) {
    if (!this.renderer || !qXyz) return;
    while (this.qGroup.children.length > 0) {
      const o = this.qGroup.children.pop();
      o.geometry?.dispose();
      o.material?.dispose();
    }
    this.pickables = [];

    const qVec = new THREE.Vector3(...qXyz);
    const qMesh = new THREE.Mesh(new THREE.OctahedronGeometry(0.15, 1), new THREE.MeshBasicMaterial({ color: 0x22d3ee }));
    qMesh.position.copy(qVec);
    qMesh.userData = { label: 'Your Query Vector' };
    this.qGroup.add(qMesh);
    this.pickables.push(qMesh);

    (hits || []).forEach((h) => {
      const hVec = new THREE.Vector3(...h.xyz);
      const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.1, 12, 12), new THREE.MeshBasicMaterial({ color: 0xf59e0b }));
      mesh.position.copy(hVec);
      mesh.userData = { label: `[${h.source}] ${h.title} (score ${h.score})` };
      this.qGroup.add(mesh);
      this.pickables.push(mesh);
      this.qGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([qVec, hVec]), new THREE.LineBasicMaterial({ color: 0x22d3ee })));
    });
  }

  animate() {
    if (!this.renderer) return;
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
