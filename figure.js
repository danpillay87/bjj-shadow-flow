// figure.js - single-figure retarget core for Shadow Flow 3D, adapted from Grip Drill's rig.js / shadow.js (read-only source).
//
//   const fig = await loadFigure('assets/you-real.glb');   // fig.group goes into the scene
//   const out = fig.pose({ rh, lh, rf, lf }, nowMs);        // THREE.Vector3 targets in FIGURE-LOCAL space (see below)
//
// Figure-local space (metres): y up, the figure faces +Z, its LEFT is +X (the rig's own convention).
// The page puts fig.group in the scene turned half a turn, so the figure faces -Z and its right is +X in the world.
//
// Everything is world-space retargeting from the bind pose captured at load (no animation clip):
//  - uniform scale so the hip joints sit at a fixed standing height (rotations only afterwards, never bone scaling);
//  - the pelvis is placed between the feet, dropped by a heuristic from hand height / foot spread (level change, shots, snaps),
//    capped by leg reach so a foot never has to stretch; the torso leans toward the hands;
//  - arms and legs: two-bone IK with a pole vector (elbows out/down, knees forward over the toes), then each bone is rotated
//    (shortest arc + roll about the pole) from its bind direction onto the solved direction;
//  - ELBOW_MIN keeps skin from pinching; PALM extends the wrist to the palm centre (the rig has no finger bones).
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const NAMES = ['Hips', 'Spine02', 'Spine01', 'Spine', 'neck', 'Head', 'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase'];
const PALM = 0.085;        // wrist to palm centre (rig metres)
const ELBOW_MIN = 0.52;    // tightest interior elbow angle (rad)
const HIP_HEIGHT = 0.96;   // standing hip-joint height the rig is scaled to
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

// ---------- scratch ----------
const q1 = new THREE.Quaternion(), q2 = new THREE.Quaternion(), q3 = new THREE.Quaternion(), qI = new THREE.Quaternion();
const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), v3 = new THREE.Vector3(), v4 = new THREE.Vector3();
const bm = new THREE.Matrix4();
const UP = new THREE.Vector3(0, 1, 0);

/** Orientation whose Y axis is `y` and whose Z axis is `zHint` made perpendicular to it. */
function frameYZ(out, y, zHint) {
  v1.copy(y).normalize();
  v2.copy(zHint).addScaledVector(v1, -zHint.dot(v1)); if (v2.lengthSq() < 1e-8) v2.set(0, 0, 1).addScaledVector(v1, -v1.z); v2.normalize();
  v3.crossVectors(v1, v2);
  bm.makeBasis(v3, v1, v2); return out.setFromRotationMatrix(bm);
}
/** Body frame: X = their left, Y = up, Z = forward. */
function frameBody(out, left, up, fwd) { bm.makeBasis(left, up, fwd); return out.setFromRotationMatrix(bm); }

/** Two-bone IK (Grip Drill shadow.js ik, on Vector3s). The middle joint sits on the pole side of the root-end line. */
function ik(root, target, l1, l2, pole, out) {
  const dv = v1.subVectors(target, root), dist = dv.length();
  const a = v2.copy(dv); if (dist > 1e-9) a.divideScalar(dist); else a.copy(pole).normalize();
  const dc = clamp(dist, Math.abs(l1 - l2) + 0.01, (l1 + l2) * 0.9995);
  const x = (l1 * l1 - l2 * l2 + dc * dc) / (2 * dc), h = Math.sqrt(Math.max(0, l1 * l1 - x * x));
  const pp = v3.copy(pole).addScaledVector(a, -pole.dot(a));
  if (pp.lengthSq() < 1e-8) pp.crossVectors(a, Math.abs(a.y) < 0.9 ? UP : v4.set(1, 0, 0));
  pp.normalize();
  out.mid.copy(root).addScaledVector(a, x).addScaledVector(pp, h);
  out.end.copy(root).addScaledVector(a, dc);
  out.pole.copy(pp);
  return out;
}

// ---------- look: Grip Drill's "Open Mat" realistic-skin shading, with the dark kit lifted so it reads on the dark set ----------
const OM = { kitRough: 0.55, hairRough: 0.78, skinSat: 0.9, kitSpec: 0.9, skinSpec: 0.75, hairSpec: 0.5, kitSheen: 0.3, wrap: 0.22, keyGain: 1.25, rimGain: 1.5, rimKit: 0.45, rimSkin: 0.14, rimHair: 0.14 };
const glsl = (x) => x.toFixed(3);
const DIR_GAIN = `( UNROLLED_LOOP_INDEX == 0 ? ${glsl(OM.keyGain)} : ${glsl(OM.rimGain)} )`;
const LIGHTS_BEGIN_OM = THREE.ShaderChunk.lights_fragment_begin.replace('getDirectionalLightInfo( directionalLight, directLight );',
  `getDirectionalLightInfo( directionalLight, directLight );
		directLight.color *= ${DIR_GAIN};`);
function figureMaterial(src, envIntensity, kitColor) {
  const rm = src.roughnessMap || src.metalnessMap;
  const m = new THREE.MeshPhysicalMaterial({
    map: src.map, normalMap: src.normalMap, roughnessMap: rm, color: src.color, roughness: 1, metalness: 0, envMapIntensity: envIntensity, side: THREE.FrontSide,
    sheen: 1, sheenRoughness: 0.42, sheenColor: new THREE.Color(1, 1, 1), specularIntensity: 1, specularColor: new THREE.Color(1, 1, 1),
  });
  if (src.normalScale) m.normalScale.set(0.8, 0.8);
  if (!rm) return m; // no skin mask texture: plain textured material
  const kc = `vec3(${glsl(kitColor[0])}, ${glsl(kitColor[1])}, ${glsl(kitColor[2])})`;
  m.onBeforeCompile = (sh) => {
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        float gdSkin = texelRoughness.r;                                         // 1 = skin (and eyes)
        float gdKit = (1.0 - gdSkin) * smoothstep(0.82, 0.95, texelRoughness.g); // the rash guard and shorts
        float gdHair = (1.0 - gdSkin) * (1.0 - gdKit);
        roughnessFactor = mix(roughnessFactor, ${glsl(OM.kitRough)}, gdKit);
        roughnessFactor = mix(roughnessFactor, max(roughnessFactor, ${glsl(OM.hairRough)}), gdHair);
        float gdLum = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
        diffuseColor.rgb = mix(diffuseColor.rgb, mix(vec3(gdLum), diffuseColor.rgb, ${glsl(OM.skinSat)}), gdSkin);
        diffuseColor.rgb = mix(diffuseColor.rgb, ${kc}, gdKit);                  // kit colour (the bake is near-black; lifted to read on the dark set)`)
      .replace('#include <lights_fragment_begin>', LIGHTS_BEGIN_OM)
      .replace('#include <lights_physical_fragment>', `#include <lights_physical_fragment>
        float gdSpec = gdKit * ${glsl(OM.kitSpec)} + gdSkin * ${glsl(OM.skinSpec)} + gdHair * ${glsl(OM.hairSpec)};
        material.specularColor *= gdSpec; material.specularF90 = min(material.specularF90 * gdSpec, 1.0);
        #ifdef USE_SHEEN
          material.sheenColor = vec3(${glsl(OM.kitSheen)}) * gdKit + vec3(0.1, 0.095, 0.09) * gdSkin + vec3(0.05) * gdHair;
        #endif`)
      .replace('#include <opaque_fragment>', `
        #if NUM_DIR_LIGHTS > 0
          float ndl = dot(normal, directionalLights[0].direction);
          float wrapBand = clamp((ndl + 0.5) / 1.5, 0.0, 1.0) - clamp(ndl, 0.0, 1.0);
          outgoingLight += diffuseColor.rgb * vec3(1.0, 0.5, 0.4) * wrapBand * ${glsl(OM.wrap)} * gdSkin;
        #endif
        float rimF = pow(1.0 - clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0), 3.0);
        float rimW = 0.4 + 0.3 * clamp(normal.y, 0.0, 1.0);
        outgoingLight += vec3(0.6, 0.76, 1.0) * rimF * rimW * (gdKit * ${glsl(OM.rimKit)} + gdSkin * ${glsl(OM.rimSkin)} + gdHair * ${glsl(OM.rimHair)});
        #include <opaque_fragment>`);
  };
  m.customProgramCacheKey = () => 'bjj-figure';
  return m;
}

export async function loadFigure(url, { envIntensity = 0.8, kitColor = [0.05, 0.09, 0.20] } = {}) {
  const gltf = await new GLTFLoader().loadAsync(url);
  const group = new THREE.Group(); group.add(gltf.scene);
  let mesh = null; gltf.scene.traverse((o) => { if (o.isSkinnedMesh && !mesh) mesh = o; });
  if (!mesh) throw new Error('figure: no skinned mesh in ' + url);
  const bones = {};
  for (const b of mesh.skeleton.bones) bones[b.name] = b;
  for (const n of NAMES) if (!bones[n]) throw new Error('figure: missing joint ' + n);
  mesh.frustumCulled = false;
  mesh.material = figureMaterial(mesh.material, envIntensity, kitColor);

  // ---------- bind pose ----------
  group.updateMatrixWorld(true);
  const armature = bones.Hips.parent, armScale = armature.scale.x || 1;
  const B = {};
  for (const n of NAMES) {
    const b = bones[n], o = { p: new THREE.Vector3(), q: new THREE.Quaternion(), parent: NAMES.includes(b.parent.name) ? b.parent.name : null, off: new THREE.Vector3() };
    b.getWorldPosition(o.p); b.getWorldQuaternion(o.q); o.invQ = o.q.clone().invert(); B[n] = o;
  }
  for (const n of NAMES) if (B[n].parent) { const P = B[B[n].parent]; B[n].off.subVectors(B[n].p, P.p).applyQuaternion(P.invQ); }
  const hipMid = new THREE.Vector3().addVectors(B.LeftUpLeg.p, B.RightUpLeg.p).multiplyScalar(0.5), hipsOff = new THREE.Vector3().subVectors(B.Hips.p, hipMid);
  const s = HIP_HEIGHT / hipMid.y;
  group.scale.setScalar(s);
  const len = (a, b) => B[a].p.distanceTo(B[b].p);
  const L = { upArm: len('LeftArm', 'LeftForeArm'), foreArm: len('LeftForeArm', 'LeftHand'), thigh: len('LeftUpLeg', 'LeftLeg'), shin: len('LeftLeg', 'LeftFoot') };
  const footY0 = (B.LeftFoot.p.y + B.RightFoot.p.y) / 2;
  const ballD = Math.hypot(B.LeftToeBase.p.x - B.LeftFoot.p.x, B.LeftToeBase.p.z - B.LeftFoot.p.z), ballH = B.LeftFoot.p.y - B.LeftToeBase.p.y;
  const ankleY = footY0 * s, legLen = (L.thigh + L.shin) * s, halfHip = Math.abs(B.LeftUpLeg.p.x - B.RightUpLeg.p.x) / 2 * s;
  const standHipY = ankleY + legLen * 0.995;

  const bindPole = (a, b, c, fallback) => {
    const line = new THREE.Vector3().subVectors(B[c].p, B[a].p).normalize(), e = new THREE.Vector3().subVectors(B[b].p, B[a].p);
    e.addScaledVector(line, -e.dot(line)); return e.length() > 0.006 ? e.normalize() : fallback.clone();
  };
  const bindDir = (a, b) => new THREE.Vector3().subVectors(B[b].p, B[a].p).normalize();
  const side = {
    l: { sh: 'LeftShoulder', arm: 'LeftArm', fore: 'LeftForeArm', hand: 'LeftHand', up: 'LeftUpLeg', leg: 'LeftLeg', foot: 'LeftFoot', toe: 'LeftToeBase', sgn: 1 },
    r: { sh: 'RightShoulder', arm: 'RightArm', fore: 'RightForeArm', hand: 'RightHand', up: 'RightUpLeg', leg: 'RightLeg', foot: 'RightFoot', toe: 'RightToeBase', sgn: -1 },
  };
  const BF = {};
  for (const k of ['l', 'r']) {
    const S = side[k], ap = bindPole(S.arm, S.fore, S.hand, new THREE.Vector3(0, 0, -1)), lp = bindPole(S.up, S.leg, S.foot, new THREE.Vector3(0, 0, 1));
    const f = (bone, child, pole) => frameYZ(new THREE.Quaternion(), bindDir(bone, child), pole).invert();
    BF[S.arm] = f(S.arm, S.fore, ap); BF[S.fore] = f(S.fore, S.hand, ap); BF[S.up] = f(S.up, S.leg, lp); BF[S.leg] = f(S.leg, S.foot, lp);
    B[S.arm].dirRest = bindDir(S.arm, S.fore);
  }

  // ---------- per frame ----------
  const DQ = {}, DP = {};
  for (const n of NAMES) { DQ[n] = new THREE.Quaternion(); DP[n] = new THREE.Vector3(); }
  const upT2 = new THREE.Vector3(), fwdT2 = new THREE.Vector3(), dFp = new THREE.Quaternion();
  const dH = new THREE.Quaternion(), dT = new THREE.Quaternion(), dHead = new THREE.Quaternion(), dF = new THREE.Quaternion(), breath = new THREE.Quaternion(), qS = new THREE.Quaternion(), qS2 = new THREE.Quaternion();
  const leftP = new THREE.Vector3(), fwdP = new THREE.Vector3(), leftT = new THREE.Vector3(), fwdT = new THREE.Vector3(), upT = new THREE.Vector3();
  const pelvis = new THREE.Vector3(), wH = new THREE.Vector3(), wA = new THREE.Vector3(), wB = new THREE.Vector3(), pole = new THREE.Vector3(), tmp = new THREE.Vector3();
  const sol = { mid: new THREE.Vector3(), end: new THREE.Vector3(), pole: new THREE.Vector3() };
  const hands = { l: new THREE.Vector3(), r: new THREE.Vector3() };
  const fk = (n) => { const P = B[n].parent; DP[n].copy(B[n].off).multiplyScalar(s).applyQuaternion(DQ[P]).add(DP[P]); };
  const set = (n, dq) => DQ[n].copy(dq).multiply(B[n].q);
  const lock = (n, ref) => DQ[n].copy(DQ[ref]).multiply(B[ref].invQ).multiply(B[n].q);
  const aim = (n, a, b, pl) => { v4.subVectors(b, a); frameYZ(q1, v4, pl).multiply(BF[n]); DQ[n].copy(q1).multiply(B[n].q); };
  const info = { drop: 0, lean: 0 };

  /** T = { rh, lh, rf, lf } figure-local Vector3 targets (feet: x/z used, they sit on the mat). Returns the palm points. */
  function pose(T, now) {
    const t = now / 1000;
    // --- how low the hips go: hands carried low (level change, snaps) and a long stride both sit the hips down; legs cap it below
    const spread = Math.hypot(T.rf.x - T.lf.x, T.rf.z - T.lf.z);
    const drop = clamp(T.hip != null ? T.hip : 0.15 + 0.3 * Math.max(0, spread - 0.3), 0.04, 0.6);
    // --- pelvis between the feet, a little toward the hands; yaw follows the lead foot
    const hx = (T.rh.x + T.lh.x) / 2, hz = (T.rh.z + T.lh.z) / 2, fx = (T.rf.x + T.lf.x) / 2, fz = (T.rf.z + T.lf.z) / 2;
    pelvis.set(fx + clamp(hx - fx, -0.15, 0.15) * 0.3, 0, fz + clamp(hz - fz, -0.3, 0.3) * 0.3);
    const tw = T.tw || 0, py = T.py || 0;   // tw: torso turn, py: extra pelvis turn, + = toward the figure's right (data frame)
    const yaw = -clamp((T.lf.z - T.rf.z) * 0.9, -0.4, 0.4) - py;
    leftP.set(Math.cos(yaw), 0, -Math.sin(yaw)); fwdP.set(Math.sin(yaw), 0, Math.cos(yaw));
    // hip joints must reach their feet: cap the pelvis height by leg length
    let hipY = standHipY - drop;
    for (const k of ['l', 'r']) {
      const ft = k === 'l' ? T.lf : T.rf, jx = pelvis.x + leftP.x * halfHip * side[k].sgn, jz = pelvis.z + leftP.z * halfHip * side[k].sgn;
      const dh = Math.hypot(ft.x - jx, ft.z - jz), R = legLen * 0.985;
      hipY = Math.min(hipY, ankleY + Math.sqrt(Math.max(0.0001, R * R - dh * dh)));
    }
    pelvis.y = hipY;
    info.drop = standHipY - hipY;
    // --- torso: leans forward with the drop (and a little side bend toward the hands), turns half the pelvis yaw
    const lean = clamp(T.lean != null ? T.lean : 0.10 + 1.3 * (info.drop - 0.10), 0.02, 0.7), sb = clamp((hx - pelvis.x) * 0.5, -0.18, 0.18);
    info.lean = lean;
    const yt = yaw * 0.5 - tw;
    leftT.set(Math.cos(yt), 0, -Math.sin(yt)); fwdT.set(Math.sin(yt), 0, Math.cos(yt));
    upT.set(0, Math.cos(lean), 0).addScaledVector(fwdT, Math.sin(lean)).addScaledVector(leftT, sb).normalize();
    fwdT.addScaledVector(upT, -fwdT.dot(upT)).normalize(); leftT.crossVectors(upT, fwdT);
    frameBody(dH, leftP, UP, fwdP); frameBody(dT, leftT, upT, fwdT);
    const br = Math.sin(t * 2.3) * 0.018; breath.setFromAxisAngle(leftT, br);

    DQ.Hips.copy(dH).multiply(B.Hips.q);
    DP.Hips.copy(hipsOff).multiplyScalar(s).applyQuaternion(dH).add(pelvis);
    for (const [n, w] of [['Spine02', 0.34], ['Spine01', 0.67], ['Spine', 1]]) {
      q2.copy(dH).slerp(dT, w); q3.identity().slerp(breath, w); q2.premultiply(q3);
      set(n, q2); fk(n);
    }
    // head stays level and looks ahead (toward the opponent), the neck takes some of the torso lean
    // head: looks ahead (toward the opponent); hy turns it toward the figure's right, hp drops it (ducks / head control)
    const ha = yt - (T.hy || 0), hpch = T.hp || 0;
    wA.set(Math.sin(ha) * Math.cos(hpch), -Math.sin(hpch) - 0.06, Math.cos(ha) * Math.cos(hpch)).normalize();
    wB.copy(UP).addScaledVector(wA, -UP.dot(wA)).normalize(); frameBody(dHead, tmp.crossVectors(wB, wA), wB, wA);
    q2.copy(dT).slerp(dHead, 0.5); set('neck', q2); fk('neck');
    set('Head', dHead); fk('Head');
    leftP.set(Math.cos(yaw), 0, -Math.sin(yaw)); // restore pelvis left for the feet

    for (const k of ['l', 'r']) {
      const S = side[k], sg = S.sgn;
      set(S.sh, dT); fk(S.sh); fk(S.arm);
      wH.copy(k === 'l' ? T.lh : T.rh);
      const l1 = L.upArm * s, l2 = (L.foreArm + PALM) * s;
      // elbow: out to the side and down, slightly back (never up/inside), relative to the torso
      pole.set(0, 0, 0).addScaledVector(leftT, 0.65 * sg).addScaledVector(upT, -0.75).addScaledVector(fwdT, -0.15);
      const dMin = Math.sqrt(l1 * l1 + l2 * l2 - 2 * l1 * l2 * Math.cos(ELBOW_MIN));
      wA.subVectors(wH, DP[S.arm]); const dh = wA.length(); if (dh < dMin && dh > 1e-6) wH.copy(DP[S.arm]).addScaledVector(wA, dMin / dh);
      ik(DP[S.arm], wH, l1, l2, pole, sol);
      // clavicle: follows the arm a little (a shrug) so the shoulder does not look nailed to the ribs
      wA.subVectors(sol.mid, DP[S.arm]).normalize();
      wB.copy(B[S.arm].dirRest).applyQuaternion(dT);
      qS.setFromUnitVectors(wB, wA); qS2.identity().slerp(qS, 0.2);
      DQ[S.sh].copy(qS2).multiply(dT).multiply(B[S.sh].q); fk(S.sh); fk(S.arm);
      ik(DP[S.arm], wH, l1, l2, pole, sol);
      DP[S.fore].copy(sol.mid); hands[k].copy(sol.end);
      aim(S.arm, DP[S.arm], DP[S.fore], sol.pole);
      aim(S.fore, DP[S.fore], hands[k], sol.pole);
      wA.subVectors(hands[k], DP[S.fore]).normalize();
      DP[S.hand].copy(wA).multiplyScalar(L.foreArm * s).add(DP[S.fore]);
      lock(S.hand, S.fore);

      // leg: knee forward over the toes (a touch outward); foot flat on the mat, facing the pelvis direction
      fk(S.up);
      const ft = k === 'l' ? T.lf : T.rf;
      // heel lift (0..1): the foot pitches toes-down about its ball while the toe bone stays flat on the mat
      const th = clamp(k === 'l' ? (T.hll || 0) : (T.hlr || 0), 0, 1) * 0.96, rise = th ? (ballD * Math.sin(th) - ballH * (1 - Math.cos(th))) * s : 0;
      wH.set(ft.x, ankleY + rise, ft.z);
      pole.copy(fwdP).addScaledVector(leftP, 0.22 * sg);
      ik(DP[S.up], wH, L.thigh * s, L.shin * s, pole, sol);
      DP[S.leg].copy(sol.mid); DP[S.foot].copy(sol.end);
      aim(S.up, DP[S.up], DP[S.leg], sol.pole);
      aim(S.leg, DP[S.leg], DP[S.foot], sol.pole);
      frameBody(dF, leftP, UP, fwdP);
      if (th) {
        const c = Math.cos(th), sn = Math.sin(th);
        upT2.copy(UP).multiplyScalar(c).addScaledVector(fwdP, sn); fwdT2.copy(fwdP).multiplyScalar(c).addScaledVector(UP, -sn);
        set(S.foot, frameBody(dFp, leftP, upT2, fwdT2)); set(S.toe, dF);
      } else { set(S.foot, dF); lock(S.toe, S.foot); }
    }

    bones.Hips.position.copy(DP.Hips).divideScalar(s * armScale);
    for (const n of NAMES) {
      const P = B[n].parent; q1.copy(P ? DQ[P] : qI.identity()).invert().multiply(DQ[n]); bones[n].quaternion.copy(q1);
    }
    return hands;
  }
  return { group, mesh, pose, hands, info, ankleY };
}
