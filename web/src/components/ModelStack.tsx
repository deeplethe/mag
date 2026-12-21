// The model as drawn in the paper's Figure 1 (paper/figures/fig1_col.html): eight hexagonal plates, one per block of
// four layers, tinted darker with depth. Quiet by default. Live, by colour only: the plates down to the depth working
// right now (4 layers for first-stage retrieval, 12 for the prefilter, all 32 for the judge, the agent and the later
// stages) take the accent colour, breathing gently. Hover a plate: the plates of its stage slide out together, and an
// elbowed leader draws out from the stage's exit plate to one note on what that stage does.
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";

import { type Activity, depthOf } from "../activity";

const LAYERS = 8, HEX = 118, GAPY = 56, FOV = 16, TILT = (32 * Math.PI) / 180, PI = Math.PI;
const RR = (HEX + 10) / Math.cos(PI / 6); // hexagon circumradius
const TINT = ["#eef0f2", "#dde0e4", "#c3c7cc", "#a0a5ab", "#797e85", "#55595f", "#303338", "#0e0f11"]; // depth 0 (top) .. 7 (bottom)
// on a dark page the paper's ramp sinks into the background at the bottom, so the ramp runs the other way: depth reads
// as more contrast with the page either way
const TINT_DARK = ["#2b2e33", "#373a40", "#464a50", "#5a5f66", "#737880", "#8f949b", "#acb0b6", "#c8cbd0"];
const EDGE = (dark: boolean, d: number) => (dark ? (d >= 5 ? "#dfe2e6" : "#8a9099") : d >= 5 ? "#6f757c" : "#9aa1ab");
const yd = (d: number) => ((LAYERS - 1) / 2 - d) * GAPY + 12; // world height of the plate at depth d
/** the plate each working depth ends on */
const EXIT: Record<number, number> = { 4: 0, 12: 2, 32: 7 };
const SLIDE = 16; // how far a hovered plate slides out (world units)

// hover works by stage, not by plate: a stage is the plates its exit uses (Retrieve: plate 0; Rerank: plates 0-2;
// Reason: all), they slide out together top to bottom, and one note hangs off the exit plate
const STAGE_EXIT = [0, 2, 7];
const stageOf = (d: number) => (d === 0 ? 0 : d <= 2 ? 1 : 2);
const CASCADE = 45; // ms between one plate of a stage starting to slide and the next
type Note = { title: string; text: string };
const NOTES: Note[] = [
  {
    title: "Retrieve.",
    text: "Layers 1–4, the first exit. Every passage is encoded once, one vector per token; a question is matched against them token by token and fused with BM25 to find candidates across the whole library.",
  },
  {
    title: "Rerank.",
    text: "Layers 1–12, the second exit. Reads each candidate together with the question, scores it as evidence, and keeps the most promising for the full model.",
  },
  {
    title: "Reason.",
    text: "All 32 layers, the full model. Judges the remaining candidates, writes the agent's searches, reranks the pool and orders the evidence; without the MAG LoRA, the same weights write the chat answers.",
  },
];

type Callout = { d: number; ax: number; ay: number; lx: number; w: number };

export function ModelStack({ activity, dark = false }: { activity: Activity; dark?: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const act = useRef<Activity>(activity);
  act.current = activity;
  const darkRef = useRef(dark);
  darkRef.current = dark;
  const [call, setCall] = useState<Callout | null>(null);

  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.9;
    scene.add(new THREE.AmbientLight(0xffffff, 0.35));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(-260, 900, 420);
    scene.add(sun);

    // the plates: shape, finish and tints of the paper's figure
    const shape = new THREE.Shape();
    for (let k = 0; k < 6; k++) {
      const a = PI / 6 + (k * PI) / 3;
      if (k) shape.lineTo(RR * Math.cos(a), RR * Math.sin(a));
      else shape.moveTo(RR * Math.cos(a), RR * Math.sin(a));
    }
    const geo = new THREE.ExtrudeGeometry(shape, { depth: 2.2, bevelEnabled: true, bevelThickness: 0.6, bevelSize: 0.6, bevelSegments: 2 });
    const edges = new THREE.EdgesGeometry(geo, 30);
    const accent = new THREE.Color("#00a2c7"), white = new THREE.Color("#ffffff");
    type Plate = {
      mesh: THREE.Mesh; line: THREE.LineSegments; mat: THREE.MeshPhysicalMaterial; edge: THREE.LineBasicMaterial;
      light: THREE.Color; dark: THREE.Color; edgeLight: THREE.Color; edgeDark: THREE.Color; slide: number;
    };
    const plates: Plate[] = [];
    for (let d = LAYERS - 1; d >= 0; d--) {
      const deep = d >= 5;
      const mat = new THREE.MeshPhysicalMaterial({
        color: TINT[d], metalness: 0, roughness: 0.35, transparent: true, opacity: 0.9, clearcoat: deep ? 0.25 : 0.8, clearcoatRoughness: 0.2,
        specularIntensity: deep ? 0.3 : 1, envMapIntensity: deep ? 0.35 : 1,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.rotation.x = PI / 2;
      mesh.position.y = yd(d);
      mesh.userData.d = d;
      scene.add(mesh);
      const edge = new THREE.LineBasicMaterial({ color: EDGE(false, d) });
      const line = new THREE.LineSegments(edges, edge);
      line.rotation.x = PI / 2;
      line.position.y = mesh.position.y;
      scene.add(line);
      plates[d] = {
        mesh, line, mat, edge, slide: 0,
        light: new THREE.Color(TINT[d]), dark: new THREE.Color(TINT_DARK[d]), edgeLight: new THREE.Color(EDGE(false, d)), edgeDark: new THREE.Color(EDGE(true, d)),
      };
    }

    const camera = new THREE.PerspectiveCamera(FOV, 1, 10, 10000);
    let W = 0, H = 0, labelX = 0;
    const proj = (x: number, y: number, z: number) => {
      const p = new THREE.Vector3(x, y, z).project(camera);
      return [((p.x + 1) / 2) * W, ((1 - p.y) / 2) * H];
    };
    const fit = () => {
      W = el.clientWidth;
      H = el.clientHeight;
      renderer.setSize(W, H, false);
      renderer.domElement.style.width = `${W}px`;
      renderer.domElement.style.height = `${H}px`;
      const D = H / 2 / Math.tan(((FOV / 2) * PI) / 180);
      camera.aspect = W / H;
      camera.position.set(0, D * Math.sin(TILT), D * Math.cos(TILT));
      camera.lookAt(0, 0, 0);
      camera.zoom = 0.85;
      camera.setViewOffset(W, H, W * 0.14, -H * 0.02, W, H); // the column left of centre, room on the right for a note
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      // notes start a little way right of the column's widest point (its right corners, slid out)
      labelX = Math.max(...[0, LAYERS - 1].map((d) => proj(HEX + 10 + SLIDE, yd(d), RR / 2)[0])) + 44;
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);

    // hover: the stage of the front-most plate under the pointer
    const ray = new THREE.Raycaster(), ptr = new THREE.Vector2();
    let hover = -1, hoverAt = 0;
    const onMove = (e: PointerEvent) => {
      const r = renderer.domElement.getBoundingClientRect();
      ptr.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      ray.setFromCamera(ptr, camera);
      const hit = ray.intersectObjects(plates.map((p) => p.mesh), false)[0];
      const st = hit ? stageOf(hit.object.userData.d as number) : -1;
      if (st !== hover) {
        hover = st; hoverAt = performance.now();
        renderer.domElement.style.cursor = st >= 0 ? "pointer" : "";
        setCall(null);
      }
    };
    const onLeave = () => {
      hover = -1;
      renderer.domElement.style.cursor = "";
      setCall(null);
    };
    renderer.domElement.addEventListener("pointermove", onMove);
    renderer.domElement.addEventListener("pointerleave", onLeave);

    let raf = 0, shown = -1, lastW = -1;
    const tmp = new THREE.Color();
    const frame = (now: number) => {
      const depth = depthOf(act.current, now);
      // the plates down to the working depth take the accent, breathing between two strengths
      const target = depth ? EXIT[depth] : -1;
      const breathe = 0.5 + 0.5 * Math.sin((now / 1000) * 2 * PI * 0.8);
      const dk = darkRef.current;
      plates.forEach((p, d) => {
        const tint = dk ? p.dark : p.light;
        tmp.copy(tint);
        if (d <= target) tmp.lerp(accent, 0.45 + 0.25 * breathe);
        // the hovered stage's plates slide out one after another and lighten a little; the slide eases in and out
        const on = hover >= 0 && d <= STAGE_EXIT[hover] && now - hoverAt >= d * CASCADE;
        p.slide += ((on ? 1 : 0) - p.slide) * 0.18;
        if (p.slide > 0.01) tmp.lerp(dk ? white : white, 0.12 * p.slide);
        p.mat.color.copy(tmp);
        p.mesh.position.x = p.line.position.x = SLIDE * p.slide;
        p.edge.color.copy(dk ? p.edgeDark : p.edgeLight);
        // the room reflections and clear coat lift dark plates to near white: much less of both on a dark page
        p.mat.envMapIntensity = dk ? 0.12 : d >= 5 ? 0.35 : 1;
        p.mat.clearcoat = dk ? 0.15 : d >= 5 ? 0.25 : 0.8;
      });
      renderer.render(scene, camera);
      // the note hangs off the stage's exit plate (its front-right corner), once that plate is most of the way out
      if (hover >= 0 && (hover !== shown || W !== lastW) && plates[STAGE_EXIT[hover]].slide > 0.6) {
        const [ax, ay] = proj(HEX + 10 + SLIDE, yd(STAGE_EXIT[hover]), RR / 2);
        setCall({ d: hover, ax, ay, lx: labelX, w: W });
        lastW = W; shown = hover;
      }
      if (hover < 0) shown = -1;
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointermove", onMove);
      renderer.domElement.removeEventListener("pointerleave", onLeave);
      renderer.dispose();
      pmrem.dispose();
      geo.dispose();
      edges.dispose();
      plates.forEach((p) => (p.mat.dispose(), p.edge.dispose()));
      el.removeChild(renderer.domElement);
    };
  }, []);

  return (
    <div className="relative h-full w-full">
      <div ref={host} className="absolute inset-0" />
      {call && <Note key={call.d} call={call} note={NOTES[call.d]} />}
    </div>
  );
}

/** The elbowed leader (out from the plate's corner, up at 45°, then level) drawing itself, then the note. No end dots. */
function Note({ call, note }: { call: Callout; note: Note }) {
  const { ax, ay, lx, w } = call;
  const rise = 22, ex = ax + rise, ey = ay - rise;
  const end = Math.max(lx, ex + 24);
  return (
    <>
      <svg className="pointer-events-none absolute inset-0 h-full w-full overflow-visible">
        <polyline
          points={`${ax},${ay} ${ex},${ey} ${end},${ey}`}
          fill="none"
          stroke="var(--gray-12)"
          strokeWidth={1.2}
          pathLength={1}
          className="mag-draw"
        />
      </svg>
      <div className="mag-note pointer-events-none absolute text-[13px] leading-[19px] text-[var(--gray-12)]" style={{ left: end + 10, top: ey - 10, width: Math.min(260, w - end - 18) }}>
        <p>
          <span className="font-semibold">{note.title}</span> {note.text}
        </p>
      </div>
    </>
  );
}
