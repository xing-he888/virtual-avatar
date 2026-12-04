// 识海 · 星云 v2 —— 「记忆海」渲染层。
//
// v1 的问题：点是软圆点、线是 1px 静态线、气体是 256² 的 canvas 软斑、
// 没有任何后期。所有东西叠在一起就是一片发白的糊。
//
// v2 的四件事：
//   1. 后期链路  RenderPass → UnrealBloomPass → GradePass(ACES+色差+暗角+颗粒+sRGB)
//      泛光是「发光体」和「白色叠加」的分界线；r152 没有 OutputPass，
//      tone mapping 和 sRGB 编码必须自己写，而且 renderer.toneMapping 必须
//      保持 NoToneMapping（r152 里它对 render target 也会生效，会把 bloom
//      的高光阈值废掉）。
//   2. 星点质感  gl_PointCoord 上做「极亮核 + 软晕 + 十字衍射星芒 + 径向色散」。
//   3. 流光连线  每条边自带 phase，片元里用沿边参数 t 做「光点沿边流动」。
//      不用 LineSegments2（实例化 quad，fill-rate 贵，而且 LineMaterial 没有
//      per-segment phase 的概念，要加只能 fork shader）。
//   4. 体积星云  fbm + domain warping 的片元着色器替代 canvas 软斑，
//      按星团染色、随时间缓慢流动。
//
// 坑（都踩过）：
//   - `attribute vec3 color` 在 USE_COLOR 下由 three 自动注入（three.module.js:19411），
//     着色器里再声明一次 → program 编译失败 → 满屏
//     `useProgram: program not valid` + 黑屏。这里一律用 `aColor`。
//   - EffectComposer 的默认 render target 是 UnsignedByte，HDR 会被截到 [0,1]，
//     bloom 阈值直接失效 → 必须自己传 HalfFloat RT。
//   - 传了 renderTarget 之后 composer 的 _width/_height 取的是 RT 像素尺寸，
//     之后 setSize 又会乘 pixelRatio → 双重放大。传完必须立刻
//     setPixelRatio + setSize。
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";

const $ = (id) => document.getElementById(id);
const canvas = $("sea");

// ====================================================================
// 渲染器 + 后期链路
// ====================================================================
const renderer = new THREE.WebGLRenderer({
  canvas, antialias: false, alpha: false,
  preserveDrawingBuffer: true,          // 截图要留
  powerPreference: "high-performance",  // macOS 上不写可能选到核显
});
renderer.outputColorSpace = THREE.SRGBColorSpace;
// ★ r152 铁律：toneMapping 对 render target 也生效，留着会把 bloom 的
//   高光阈值废掉。色调映射挪到 GradePass 里手写。
renderer.toneMapping = THREE.NoToneMapping;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x010104);
const camera = new THREE.PerspectiveCamera(55, 1, 0.1, 30000);

let composer = null, bloomPass = null, gradePass = null;
const FOG_DENSITY = 0.00085;

// --------------------------------------------------------------------
// GradePass：ACES + 色差 + 饱和/对比 + 暗角 + 胶片颗粒 + sRGB 编码。
// 一个 pass 全包，零额外 render target。
// 顺序有讲究：色差在 tone map 之前（对 HDR 偏移），颗粒在 tone map 之后
// （否则会被 tone curve 放大到刺眼）。
// --------------------------------------------------------------------
const GradeShader = {
  uniforms: {
    tDiffuse: { value: null },
    uTime: { value: 0 },
    uExposure: { value: 1.0 },
    uCA: { value: 0.0030 },
    uVignette: { value: 0.80 },
    uVigOffset: { value: 0.82 },
    uGrain: { value: 0.032 },
    uSaturation: { value: 1.10 },
    uContrast: { value: 1.06 },
    uResolution: { value: new THREE.Vector2(1, 1) },
  },
  vertexShader: /* glsl */`
    varying vec2 vUv;
    void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
  fragmentShader: /* glsl */`
    uniform sampler2D tDiffuse;
    uniform float uTime, uExposure, uCA, uVignette, uVigOffset, uGrain, uSaturation, uContrast;
    uniform vec2 uResolution;
    varying vec2 vUv;

    // ACES Filmic —— 与 three r152 的 tonemapping_pars_fragment 同款
    vec3 RRTAndODTFit(vec3 v){
      vec3 a = v * (v + 0.0245786) - 0.000090537;
      vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
      return a / b;
    }
    vec3 ACESFilmic(vec3 color){
      const mat3 inM = mat3(0.59719, 0.07600, 0.02840,
                            0.35458, 0.90834, 0.13383,
                            0.04823, 0.01566, 0.83777);
      const mat3 outM = mat3( 1.60475, -0.10208, -0.00327,
                             -0.53108,  1.10813, -0.07276,
                             -0.07367, -0.00605,  1.07602);
      color *= uExposure / 0.6;
      color = inM * color;
      color = RRTAndODTFit(color);
      color = outM * color;
      return clamp(color, 0.0, 1.0);
    }
    vec3 toSRGB(vec3 c){
      return mix(c * 12.92,
                 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055,
                 step(0.0031308, c));
    }
    float hash12(vec2 p){
      vec3 p3 = fract(vec3(p.xyx) * 0.1031);
      p3 += dot(p3, p3.yzx + 33.33);
      return fract((p3.x + p3.y) * p3.z);
    }

    void main(){
      vec2 c = vUv - 0.5;
      float r2 = dot(c, c);

      // 色差：径向偏移，越靠边越强，R/B 反向
      vec2 off = c * r2 * uCA * 4.0;
      vec3 col;
      col.r = texture2D(tDiffuse, vUv + off).r;
      col.g = texture2D(tDiffuse, vUv).g;
      col.b = texture2D(tDiffuse, vUv - off).b;

      col = ACESFilmic(col);

      float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
      col = mix(vec3(luma), col, uSaturation);
      col = (col - 0.5) * uContrast + 0.5;

      // 暗角：只在暗部压，保留星点高光
      float vig = smoothstep(uVigOffset, 0.95, sqrt(r2) * 1.35);
      col *= 1.0 - uVignette * vig;

      col = toSRGB(max(col, vec3(0.0)));

      // 颗粒放在编码之后，看起来才均匀；亮度越高颗粒越弱
      float n = hash12(vUv * uResolution + fract(uTime) * 437.0) - 0.5;
      col += n * uGrain * (1.0 - 0.6 * luma);

      gl_FragColor = vec4(col, 1.0);
    }`,
};

function setupComposer() {
  const pr = renderer.getPixelRatio();
  const w = window.innerWidth, h = window.innerHeight;
  // ★ HalfFloat：不传就是 UnsignedByte，HDR 被截到 [0,1]，bloom 阈值失效
  const rt = new THREE.WebGLRenderTarget(
    Math.max(1, Math.round(w * pr)), Math.max(1, Math.round(h * pr)), {
      type: THREE.HalfFloatType,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
      depthBuffer: true, stencilBuffer: false,
    });
  composer = new EffectComposer(renderer, rt);
  // ★ 传了 RT 时 composer 内部 _width/_height 取的是像素尺寸，
  //   之后 setSize 又乘 pixelRatio → 立刻纠正
  composer.setPixelRatio(pr);
  composer.setSize(w, h);

  composer.addPass(new RenderPass(scene, camera));

  // UnrealBloomPass 内部已经 /2，不要再手动降半
  bloomPass = new UnrealBloomPass(new THREE.Vector2(w, h), 0.95, 0.60, 0.02);
  composer.addPass(bloomPass);

  gradePass = new ShaderPass(GradeShader);
  composer.addPass(gradePass);        // 必须是最后一个
  gradePass.uniforms.uResolution.value.set(w * pr, h * pr);
}

// ====================================================================
// 相机：手写球坐标 orbit + 目标阻尼（fly-to / auto-tour 都要直接写参数，
// 和 OrbitControls 的内部增量状态会打架，所以不用它）
// ====================================================================
const orbit = { theta: 0.6, phi: 1.15, r: 900, target: new THREE.Vector3() };
const goal = { theta: 0.6, phi: 1.15, r: 900, target: new THREE.Vector3() };
let framedR = null;
let zoomK = 1.0;
let touring = false;
let tourT = 0;

function applyCamera() {
  camera.position.set(
    orbit.target.x + orbit.r * Math.sin(orbit.phi) * Math.cos(orbit.theta),
    orbit.target.y + orbit.r * Math.cos(orbit.phi),
    orbit.target.z + orbit.r * Math.sin(orbit.phi) * Math.sin(orbit.theta));
  camera.lookAt(orbit.target);
}
function tickCamera(dt) {
  const k = touring ? 0 : 5.5;
  const a = 1.0 - Math.exp(-k * dt);
  // 角度走最短路径，避免绕远路
  let d = goal.theta - orbit.theta;
  d = Math.atan2(Math.sin(d), Math.cos(d));
  orbit.theta += d * a;
  orbit.phi += (goal.phi - orbit.phi) * a;
  orbit.r += (goal.r - orbit.r) * a;
  orbit.target.lerp(goal.target, a);
  applyCamera();
}
function flyTo(pos, dist, opts = {}) {
  touring = false;
  goal.target.copy(pos);
  goal.r = dist;
  if (opts.theta !== undefined) goal.theta = opts.theta;
  if (opts.phi !== undefined) goal.phi = opts.phi;
}
function frameToContent() {
  const box = new THREE.Box3();
  let any = false;
  for (const n of nodes) {
    if (n.kind === "dust") continue;
    box.expandByPoint(new THREE.Vector3(n.x, n.y, n.z));
    any = true;
  }
  if (!any) return;
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  goal.target.copy(sphere.center);
  orbit.target.copy(sphere.center);
  // 用到质心距离的 85% 分位当取景半径：包围球会被少数离群点撑大，
  // 结果就是整片星云缩在画面中间三分之一。
  const ds = [];
  for (const n of nodes) {
    if (n.kind === "dust") continue;
    ds.push(Math.hypot(n.x - sphere.center.x, n.y - sphere.center.y, n.z - sphere.center.z));
  }
  ds.sort((a, b) => a - b);
  const r85 = ds.length ? ds[Math.floor(ds.length * 0.85)] : sphere.radius;
  const fit = r85 / Math.tan(camera.fov * Math.PI / 360) * 1.05 + 30;
  framedR = fit;
  orbit.r = goal.r = fit * zoomK;
}

// ====================================================================
// 噪声库：所有体积着色器共用
// ====================================================================
const NOISE_GLSL = /* glsl */`
vec4 permute(vec4 x){ return mod(((x*34.0)+1.0)*x, 289.0); }
vec4 taylorInvSqrt(vec4 r){ return 1.79284291400159 - 0.85373472095314*r; }
float snoise(vec3 v){
  const vec2 C = vec2(1.0/6.0, 1.0/3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i  = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod(i, 289.0);
  vec4 p = permute(permute(permute(
             i.z + vec4(0.0,i1.z,i2.z,1.0))
           + i.y + vec4(0.0,i1.y,i2.y,1.0))
           + i.x + vec4(0.0,i1.x,i2.x,1.0));
  float n_ = 1.0/7.0;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0)*2.0 + 1.0;
  vec4 s1 = floor(b1)*2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw*sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw*sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0,p0), dot(p1,p1), dot(p2,p2), dot(p3,p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.6 - vec4(dot(x0,x0), dot(x1,x1), dot(x2,x2), dot(x3,x3)), 0.0);
  m = m * m;
  return 42.0 * dot(m*m, vec4(dot(p0,x0), dot(p1,x1), dot(p2,x2), dot(p3,x3)));
}
// fbm：每层带旋转矩阵，消除轴向伪影
float fbm(vec3 p){
  float a = 0.5, s = 0.0;
  mat3 R = mat3(0.00, 0.80, 0.60,
               -0.80, 0.36,-0.48,
               -0.60,-0.48, 0.64);
  for (int i = 0; i < 3; i++) { s += a * snoise(p); p = R * p * 2.03 + 17.3; a *= 0.5; }
  return s;
}
// 两层 domain warping → 0..1 的气体密度
float gasDensity(vec3 p, float t){
  // 只做一层轻 warp：两层会把气体搅成大理石花纹，细节抢走星点。
  vec3 q = vec3(fbm(p + vec3(0.0, 0.0, t*0.05)),
                fbm(p + vec3(5.2, 1.3, -t*0.04)),
                fbm(p + vec3(2.8, 7.1,  t*0.03)));
  float d = fbm(p + 1.1*q);
  return clamp(0.5 + 0.5*d, 0.0, 1.0);
}
vec3 gasRamp(float d, vec3 colA, vec3 colB, vec3 colCore){
  vec3 c = mix(vec3(0.0), colA, smoothstep(0.30, 0.55, d));
  c = mix(c, colB, smoothstep(0.50, 0.78, d));
  c = mix(c, colCore, smoothstep(0.80, 0.98, d));
  return c;
}`;

// ====================================================================
// 贴图（只给背景星幕用；星点现在走纯 shader）
// ====================================================================
function glowTexture(inner, outer) {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grad.addColorStop(0, inner);
  grad.addColorStop(0.3, outer);
  grad.addColorStop(1, "rgba(0,0,0,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}
const TEX_STAR = glowTexture("rgba(255,255,255,1)", "rgba(180,195,255,0.5)");

// ====================================================================
// 深空星幕（三层）+ 银河带背景气体
// ====================================================================
const BG_LAYERS = [
  { n: 1100, rMin: 2600, rMax: 4200, size: 2.6, hue: 0xdfe6ff },
  { n: 800, rMin: 4300, rMax: 6200, size: 1.9, hue: 0xaab6e8 },
  { n: 600, rMin: 6300, rMax: 8600, size: 1.3, hue: 0x8792c8 },
];
let bgGas = null;
function buildBackdrop() {
  for (const L of BG_LAYERS) {
    const pos = new Float32Array(L.n * 3);
    const col = new Float32Array(L.n * 3);
    for (let i = 0; i < L.n; i++) {
      const u = Math.random() * 2 - 1, th = Math.random() * Math.PI * 2;
      const rr = L.rMin + Math.random() * (L.rMax - L.rMin);
      const s2 = Math.sqrt(1 - u * u);
      pos[i * 3] = rr * s2 * Math.cos(th);
      pos[i * 3 + 1] = rr * u;
      pos[i * 3 + 2] = rr * s2 * Math.sin(th);
      const base = new THREE.Color(L.hue).multiplyScalar(0.35 + Math.random() * 0.65);
      col[i * 3] = base.r; col[i * 3 + 1] = base.g; col[i * 3 + 2] = base.b;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const pts = new THREE.Points(geo, new THREE.PointsMaterial({
      size: L.size, map: TEX_STAR, vertexColors: true, transparent: true,
      opacity: 0.8, blending: THREE.AdditiveBlending, depthWrite: false,
      sizeAttenuation: true, fog: false,
    }));
    pts.frustumCulled = false;
    pts.renderOrder = -20;
    scene.add(pts);
  }
  // 银河带：一个巨大的 BackSide 球，fbm 气体压到赤道附近
  bgGas = new THREE.Mesh(
    new THREE.SphereGeometry(12000, 32, 16),
    new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uColA: { value: new THREE.Color(0x070b22) },
        uColB: { value: new THREE.Color(0x1d1240) },
      },
      vertexShader: /* glsl */`
        varying vec3 vDir;
        void main(){
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,
      fragmentShader: /* glsl */`
        ${NOISE_GLSL}
        uniform float uTime; uniform vec3 uColA, uColB;
        varying vec3 vDir;
        void main(){
          vec3 d3 = normalize(vDir);
          float d = gasDensity(d3 * 2.2, uTime * 0.4);
          float band = smoothstep(0.38, 0.82, d);
          band *= 1.0 - 0.75 * pow(abs(d3.y), 1.5);
          gl_FragColor = vec4(mix(uColA, uColB, d) * band * 0.16, 1.0);
        }`,
      side: THREE.BackSide, depthWrite: false, depthTest: false,
      blending: THREE.AdditiveBlending, transparent: true,
    }));
  bgGas.frustumCulled = false;
  bgGas.renderOrder = -30;
  scene.add(bgGas);
}

// ====================================================================
// 星温
// ====================================================================
const C_NEUTRAL = new THREE.Color(0xcdd6ff);
const C_WARM = new THREE.Color(0xffd9a0);
const C_COOL = new THREE.Color(0x8fb8ff);
const C_HUB = new THREE.Color(0xffe9a8);
const C_CORE = new THREE.Color(0xff9ad0);   // 人格核心
const C_FACT = new THREE.Color(0x7ee0c8);   // 事实星
const C_DUST = new THREE.Color(0x6b7398);
const C_MOOD = new THREE.Color(0xff7fa8);   // 情绪星（appraisal）
function valenceColor(v) {
  if (v === null || v === undefined) return C_NEUTRAL.clone();
  return C_NEUTRAL.clone().lerp(v >= 0 ? C_WARM : C_COOL,
                                Math.min(1, Math.abs(v) * 1.2));
}

// ====================================================================
// 星点着色器：极亮核 + 软晕 + 十字衍射星芒 + 径向色散
// ====================================================================
const POINT_VERT = /* glsl */`
attribute vec3 aColor;
attribute float aSize;
attribute float aPhase;
attribute float aBright;
attribute float aGlow;
uniform float uTime, uPixelRatio, uScale, uSizeMin, uSizeMax, uTwinkle, uFogDensity;
varying vec3 vColor;
varying float vBright;
varying float vFade;
varying float vSpike;
varying float vGlow;
void main() {
  vColor = aColor;
  vGlow = aGlow;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  float dist = max(-mv.z, 0.001);
  float px = aSize * uScale * uPixelRatio / dist;
  // 闪烁：低频呼吸 + 高频抖动
  float tw = 0.78 + 0.22 * sin(uTime * (1.1 + aPhase * 2.3) + aPhase * 6.2831853)
           + uTwinkle * 0.5 * sin(uTime * (6.0 + aPhase * 9.0) + aPhase * 40.0);
  // 点亮（扩散激活）时把星芒一起放出来
  float boost = 1.0 + aGlow * 1.6;
  vBright = aBright * tw * boost * 1.6;
  // 只有亮星长星芒，且随距离衰减（远星芒会糊成噪点）
  vSpike = smoothstep(0.42, 0.85, aBright + aGlow * 0.8) * clamp(px / 4.0, 0.0, 1.0);
  float sizePx = px * (1.0 + 2.8 * vSpike) * (0.85 + 0.15 * tw);
  gl_PointSize = clamp(sizePx, uSizeMin, uSizeMax);
  // 被硬件上限 clamp 时用亮度补偿，避免大小突变
  vBright *= min(1.0, sizePx / uSizeMax);
  vFade = exp(-uFogDensity * uFogDensity * dist * dist);
  gl_Position = projectionMatrix * mv;
}`;

const POINT_FRAG = /* glsl */`
uniform float uSpike, uDispersion;
varying vec3 vColor;
varying float vBright;
varying float vFade;
varying float vSpike;
varying float vGlow;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r = length(p);
  if (r > 1.0) discard;

  float core = exp(-r * r * 55.0);
  float halo = exp(-r * r * 6.0) * 0.22;
  float body = core + halo;

  vec2 ap = abs(p);
  // 细长尖峰：沿轴衰减慢、垂直方向极窄。
  // 用乘法而不是 pow(1-x, n)：pow 的底数一旦为负是未定义行为（很多驱动返回 NaN）。
  float tx = 1.0 - ap.x, ty = 1.0 - ap.y;
  float sx = 1.0 / (1.0 + 420.0 * ap.y * ap.y) * tx * tx;
  float sy = 1.0 / (1.0 + 420.0 * ap.x * ap.x) * ty * ty;
  float cross_ = sx + sy;
  vec2 q = vec2(p.x + p.y, p.x - p.y) * 0.70710678;
  vec2 aq = abs(q);
  float u1 = 1.0 - aq.x, u2 = 1.0 - aq.y;
  float d1 = 1.0 / (1.0 + 280.0 * aq.y * aq.y) * u1 * u1 * u1;
  float d2 = 1.0 / (1.0 + 280.0 * aq.x * aq.x) * u2 * u2 * u2;
  float spikes = (cross_ + (d1 + d2) * 0.32) * vSpike * uSpike;

  vec3 col = vec3(
    body * vColor.r + spikes * vColor.r * 1.00,
    body * vColor.g + spikes * vColor.g * 0.92,
    body * vColor.b + spikes * vColor.b * 0.80);
  // 径向色散：外圈做蓝/红边（棱镜效应）。同样用乘法，避免 pow 负底数。
  float e1 = (r - 0.62) * 9.0, e2 = (r - 0.72) * 9.0;
  col.r += exp(-e1 * e1) * 0.10 * vColor.r * uDispersion;
  col.b += exp(-e2 * e2) * 0.16 * vColor.b * uDispersion;
  // 点亮时核心往银白走
  col = mix(col, vec3(0.96, 0.98, 1.0) * (body + spikes), min(1.0, vGlow));

  float a = body + spikes;
  if (a < 0.002) discard;
  gl_FragColor = vec4(col * vBright * vFade, 1.0);
}`;

let timeUniform = { value: 0 };
let PX_SCALE = 1;            // 世界单位 → 像素；resize 里算，点云创建时立刻套用
let PX_MAX = 96;
const pointMats = [];
function makePointCloud(items, sizeScale) {
  const n = items.length;
  const pos = new Float32Array(n * 3);
  const col = new Float32Array(n * 3);
  const aSize = new Float32Array(n);
  const aPhase = new Float32Array(n);
  const aBright = new Float32Array(n);
  const aGlow = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const it = items[i];
    pos[i * 3] = it.x; pos[i * 3 + 1] = it.y; pos[i * 3 + 2] = it.z;
    const c = it._color;
    col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b;
    aSize[i] = it._size * sizeScale;
    aPhase[i] = Math.random() * Math.PI * 2;
    aBright[i] = it._bright;
    aGlow[i] = 0;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("aSize", new THREE.BufferAttribute(aSize, 1));
  geo.setAttribute("aPhase", new THREE.BufferAttribute(aPhase, 1));
  geo.setAttribute("aBright", new THREE.BufferAttribute(aBright, 1));
  geo.setAttribute("aGlow", new THREE.BufferAttribute(aGlow, 1));
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: timeUniform,
      uPixelRatio: { value: 1 },
      uScale: { value: PX_SCALE },
      uSizeMin: { value: 1.0 },
      uSizeMax: { value: PX_MAX },
      uTwinkle: { value: 0.22 },
      uSpike: { value: 1.0 },
      uDispersion: { value: 0.35 },
      uFogDensity: { value: FOG_DENSITY },
    },
    vertexShader: POINT_VERT,
    fragmentShader: POINT_FRAG,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: true,
  });
  pointMats.push(mat);
  const pts = new THREE.Points(geo, mat);
  pts.frustumCulled = false;
  return pts;
}

// ====================================================================
// 流光连线：每条边自带 phase，光点沿边循环流动
// ====================================================================
const LINE_VERT = /* glsl */`
attribute vec3 aColor;
attribute float aT;
attribute float aPhase;
attribute float aW;
uniform float uTime, uSpeed, uBase, uPulse, uWidth, uFogDensity;
varying vec3 vColor;
varying float vGlow;
varying float vFog;
void main() {
  vColor = aColor;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  // 连线纯静态：不流光、不呼吸，闪动只留给星点（uTwinkle）。
  vGlow = uBase;
  vFog = 1.0 - exp(-uFogDensity * uFogDensity * mv.z * mv.z);
  gl_Position = projectionMatrix * mv;
}`;
const LINE_FRAG = /* glsl */`
varying vec3 vColor;
varying float vGlow;
varying float vFog;
void main() {
  // 加性混合：alpha 无意义，直接输出颜色；远处淡入背景
  gl_FragColor = vec4(vColor * vGlow * (1.0 - vFog * 0.9), 1.0);
}`;

const EDGE_COLOR = {
  sem: new THREE.Color(0xa86ad8),
  turn: new THREE.Color(0xd8b86a),
  seq: new THREE.Color(0x3d4670),
  ent: new THREE.Color(0x5a8db8),
  hub: new THREE.Color(0xffe9a8),
  dust: new THREE.Color(0x2c3358),
  fact: new THREE.Color(0x7ee0c8),
  mood: new THREE.Color(0xff7fa8),
  core: new THREE.Color(0xff9ad0),
  wake: new THREE.Color(0xffffff),
  dup: new THREE.Color(0x3a3560),
};
const edgeVisible = { sem: true, turn: true, seq: true, ent: true, hub: true,
                      dust: false, fact: true, mood: true, core: true, wake: true,
                      dup: false };

let lines = null;
let lineBase = null;
let lineMat = null;
let lineEdges = [];

function buildLines(all) {
  let list = all;
  if (list.length > MAX_EDGES) {
    const keep = list.filter(e => e.kind !== "dust");
    const rest = list.filter(e => e.kind === "dust")
                     .sort((a, b) => (b.w || 0) - (a.w || 0));
    list = keep.concat(rest.slice(0, Math.max(0, MAX_EDGES - keep.length)));
  }
  // 按权重降序：自适应质量要靠 setDrawRange 砍尾部
  list.sort((a, b) => (b.w || 0) - (a.w || 0));
  lineEdges = list;
  const n = list.length;
  const pos = new Float32Array(n * 6);
  const col = new Float32Array(n * 6);
  const aT = new Float32Array(n * 2);
  const aPhase = new Float32Array(n * 2);
  const aW = new Float32Array(n * 2);
  lineBase = new Float32Array(n * 6);
  for (let i = 0; i < n; i++) {
    const e = list[i];
    const a = nodeById.get(e.a), b = nodeById.get(e.b);
    if (!a || !b) { aT[i * 2] = aT[i * 2 + 1] = 0; continue; }
    pos[i * 6] = a.x; pos[i * 6 + 1] = a.y; pos[i * 6 + 2] = a.z;
    pos[i * 6 + 3] = b.x; pos[i * 6 + 4] = b.y; pos[i * 6 + 5] = b.z;
    const c = (EDGE_COLOR[e.kind] || EDGE_COLOR.sem).clone();
    const w = 0.30 + 0.70 * Math.min(1, e.w || 0.5);
    c.multiplyScalar(w);
    for (let k = 0; k < 2; k++) {
      col[i * 6 + k * 3] = c.r;
      col[i * 6 + k * 3 + 1] = c.g;
      col[i * 6 + k * 3 + 2] = c.b;
    }
    aT[i * 2] = 0; aT[i * 2 + 1] = 1;
    const ph = Math.random();
    aPhase[i * 2] = ph; aPhase[i * 2 + 1] = ph;
    const ww = Math.min(1, e.w || 0.5);
    aW[i * 2] = ww; aW[i * 2 + 1] = ww;
  }
  lineBase.set(col);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("aT", new THREE.BufferAttribute(aT, 1));
  geo.setAttribute("aPhase", new THREE.BufferAttribute(aPhase, 1));
  geo.setAttribute("aW", new THREE.BufferAttribute(aW, 1));
  lineMat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: timeUniform,
      uSpeed: { value: 0.22 },
      // 静态连线：uBase 直接就是亮度（旧版 0.016 只是流光下的底线）
      uBase: { value: 0.085 },
      uPulse: { value: 0.0 },
      uWidth: { value: 0.045 },
      uFogDensity: { value: FOG_DENSITY },
    },
    vertexShader: LINE_VERT,
    fragmentShader: LINE_FRAG,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    depthTest: true,
  });
  lines = new THREE.LineSegments(geo, lineMat);
  lines.frustumCulled = false;
  lines.renderOrder = 1;
  scene.add(lines);
  drawLines();
  lineTotal = n;
  lineN = n;
}
function drawLines() {
  if (!lines) return;
  const col = lines.geometry.attributes.aColor.array;
  for (let i = 0; i < lineEdges.length; i++) {
    const on = edgeVisible[lineEdges[i].kind] !== false;
    for (let k = 0; k < 6; k++) {
      col[i * 6 + k] = on ? lineBase[i * 6 + k] : 0;
    }
  }
  lines.geometry.attributes.aColor.needsUpdate = true;
}

// 对话流主干：按 oid 把 dialogue 连成一条暗线
function buildTrail() {
  const seq = nodes.filter(n => n.kind === "dialogue" && n.oid)
                   .sort((a, b) => a.oid - b.oid);
  if (seq.length < 2) return;
  const pos = new Float32Array((seq.length - 1) * 6);
  for (let i = 0; i < seq.length - 1; i++) {
    const a = seq[i], b = seq[i + 1];
    pos[i * 6] = a.x; pos[i * 6 + 1] = a.y; pos[i * 6 + 2] = a.z;
    pos[i * 6 + 3] = b.x; pos[i * 6 + 4] = b.y; pos[i * 6 + 5] = b.z;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const t = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({
    color: 0x1a2040, transparent: true, opacity: 0.22,
    blending: THREE.AdditiveBlending, depthWrite: false,
  }));
  t.frustumCulled = false;
  t.renderOrder = 0;
  scene.add(t);
  return t;
}

// ====================================================================
// 体积星云：每团一个相机朝向 quad，fbm + domain warp
// ====================================================================
const gasMeshes = [];
const GAS_VERT = /* glsl */`
uniform float uRadius;
varying vec2 vUv; varying float vDist;
void main(){
  vUv = uv;
  vec3 center = modelMatrix[3].xyz;
  vec3 right = vec3(viewMatrix[0][0], viewMatrix[1][0], viewMatrix[2][0]);
  vec3 up    = vec3(viewMatrix[0][1], viewMatrix[1][1], viewMatrix[2][1]);
  vec3 wp = center + (right * (uv.x - 0.5) + up * (uv.y - 0.5)) * 2.0 * uRadius;
  vec4 mv = viewMatrix * vec4(wp, 1.0);
  vDist = -mv.z;
  gl_Position = projectionMatrix * mv;
}`;
const GAS_FRAG = /* glsl */`
${NOISE_GLSL}
uniform float uTime, uSeed, uStrength, uFogDensity;
uniform vec3 uColA, uColB, uColCore;
varying vec2 vUv; varying float vDist;
void main(){
  vec2 p = vUv * 2.0 - 1.0;
  float r = length(p);
  if (r > 1.0) discard;
  float falloff = pow(1.0 - r, 2.2);
  if (falloff < 0.02) discard;
  vec3 sp = vec3(p * 0.42, uSeed * 3.7 + r * 0.3);
  float d = gasDensity(sp, uTime);
  float dens = smoothstep(0.26, 0.92, d) * falloff * (0.55 + 0.45 * d);
  if (dens < 0.004) discard;
  vec3 col = gasRamp(d * (0.55 + 0.45 * falloff), uColA, uColB, uColCore) * dens * uStrength;
  float fog = exp(-uFogDensity * uFogDensity * vDist * vDist);
  gl_FragColor = vec4(col * fog, 1.0);
}`;

function makeGas(center, radius, hue, seed) {
  const c = new THREE.Color(hue);
  const mat = new THREE.ShaderMaterial({
    uniforms: {
      uTime: timeUniform,
      uSeed: { value: seed },
      uColA: { value: c.clone().multiplyScalar(0.34) },
      uColB: { value: c.clone().offsetHSL(0.06, 0.0, 0.10) },
      uColCore: { value: c.clone().lerp(new THREE.Color(0xffffff), 0.35) },
      uStrength: { value: 0.22 },
      uRadius: { value: radius },
      uFogDensity: { value: FOG_DENSITY },
    },
    vertexShader: GAS_VERT,
    fragmentShader: GAS_FRAG,
    blending: THREE.AdditiveBlending, transparent: true,
    depthWrite: false, depthTest: true, side: THREE.DoubleSide,
  });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), mat);
  m.position.copy(center);
  m.frustumCulled = false;   // 顶点被 shader 挪动，包围盒无效
  m.renderOrder = -1;        // 气体在星点下面
  scene.add(m);
  gasMeshes.push(m);
  return m;
}

// ====================================================================
// 状态
// ====================================================================
let nodes = [];
let nodeById = new Map();
let clusters = [];
let stars = null, dust = null, hubs = null, facts = null, moods = null;
let trail = null;
let starIdx = new Map();   // node.id → 所在点云的 aGlow 下标
const MAX_EDGES = 60000;

function buildScene(data) {
  clusters = data.clusters || [];
  nodes = data.nodes || [];
  nodeById = new Map(nodes.map(n => [n.id, n]));

  const degs = nodes.filter(n => n.kind === "dialogue").map(n => n.deg || 1);
  degs.sort((a, b) => a - b);
  const dMax = degs.length ? degs[degs.length - 1] : 1;
  for (const n of nodes) {
    if (n.kind === "entity") {
      n._size = 9 + Math.min(9, (n.deg || 1) * 0.08);
      n._color = C_HUB.clone();
      n._bright = 0.9;
    } else if (n.kind === "core") {
      n._size = 11;
      n._color = C_CORE.clone();
      n._bright = 1.0;
    } else if (n.kind === "fact") {
      // active 亮金 / superseded 暗银 / retracted 暗红（「曾经以为的事」）
      const st = n.status || "active";
      n._size = st === "active" ? 6.5 : st === "superseded" ? 5.0 : 4.2;
      n._color = st === "active" ? C_FACT.clone()
                : st === "superseded" ? new THREE.Color(0x8a93b8)
                : new THREE.Color(0xb84860);
      n._bright = st === "active" ? 0.85 : st === "superseded" ? 0.5 : 0.42;
    } else if (n.kind === "predicate") {
      n._size = 7;
      n._color = C_CORE.clone();
      n._bright = 0.85;
    } else if (n.kind === "appraisal") {
      // 情绪星：按 |valence| 从暗粉到亮粉
      const v = Math.abs(n.valence || 0);
      n._size = 1.6 + 2.2 * v;
      n._color = C_MOOD.clone();
      n._bright = 0.30 + 0.45 * v;
    } else if (n.kind === "dust") {
      n._size = 1.1;
      n._color = C_DUST.clone();
      n._bright = 0.32;
    } else {
      const w = Math.sqrt(Math.min(1, (n.deg || 1) / Math.max(dMax, 1)));
      n._size = 2.6 + 4.6 * w + 2.6 * (n.salience || 0.15);
      n._color = valenceColor(n.valence);
      n._bright = 0.30 + 0.45 * w + 0.35 * (n.salience || 0.15);
      // 重复原话（「你好」×10）压暗，星云才不糊成一片
      if (n.dup !== undefined && n.dup !== n.oid) {
        n._color.multiplyScalar(0.55);
        n._bright *= 0.55;
      }
    }
  }

  const pick = (k) => nodes.filter(n => n.kind === k);
  starIdx = new Map();
  const mkCloud = (items, scale, order) => {
    if (!items.length) return null;
    const c = makePointCloud(items, scale);
    c.renderOrder = order;
    scene.add(c);
    const glowAttr = c.geometry.attributes.aGlow;
    items.forEach((n, i) => starIdx.set(n.id, [glowAttr.array, i]));
    return c;
  };
  stars = mkCloud(pick("dialogue"), 4.2, 3);
  dust = mkCloud(pick("dust"), 3.0, 2);
  hubs = mkCloud(pick("entity"), 0.85, 4);
  facts = mkCloud(pick("fact").concat(pick("core")).concat(pick("predicate")), 2.0, 4);
  moods = mkCloud(pick("appraisal"), 2.6, 2);

  // 体积星云：每个星团一团
  const dStars = pick("dialogue");
  for (const c of clusters) {
    const members = dStars.filter(n => n.comm === c.id);
    if (members.length < 6) continue;
    let cx = 0, cy = 0, cz = 0;
    for (const m of members) { cx += m.x; cy += m.y; cz += m.z; }
    cx /= members.length; cy /= members.length; cz /= members.length;
    let rr = 0;
    for (const m of members) rr = Math.max(rr, Math.hypot(m.x - cx, m.y - cy, m.z - cz));
    const hue = new THREE.Color().setHSL((c.id * 0.31 + 0.58) % 1, 0.72, 0.50);
    c._pos = new THREE.Vector3(cx, cy, cz);
    c._r = Math.max(110, rr * 1.35);
    makeGas(c._pos, c._r, hue, c.id);
  }

  buildLines(data.edges || []);
  trail = buildTrail();
  frameToContent();
  ensureLabels();
}

function clearScene() {
  for (const o of [stars, dust, hubs, facts, lines, trail]) {
    if (o) { scene.remove(o); o.geometry.dispose(); o.material.dispose(); }
  }
  for (const m of gasMeshes) { scene.remove(m); m.geometry.dispose(); m.material.dispose(); }
  gasMeshes.length = 0;
  pointMats.length = 0;
  stars = dust = hubs = facts = lines = trail = null;
  lineEdges = [];
  nodes = []; nodeById = new Map();
  for (const el of labelEls) el.remove();
  labelEls.length = 0;
}

// ====================================================================
// 悬停拾取（屏幕空间，不用 Raycaster）
// ====================================================================
let proj = null;
function projectAll() {
  const n = nodes.length;
  if (!proj || proj.length < n * 3) proj = new Float32Array(n * 3);
  const v = new THREE.Vector3();
  const W = window.innerWidth, H = window.innerHeight;
  camera.updateMatrixWorld();
  const m = camera.projectionMatrix.elements, mv = camera.matrixWorldInverse.elements;
  for (let i = 0; i < n; i++) {
    const nd = nodes[i];
    const x = nd.x, y = nd.y, z = nd.z;
    const ex = mv[0] * x + mv[4] * y + mv[8] * z + mv[12];
    const ey = mv[1] * x + mv[5] * y + mv[9] * z + mv[13];
    const ez = mv[2] * x + mv[6] * y + mv[10] * z + mv[14];
    if (ez > -0.1) { proj[i * 3 + 2] = -1; continue; }
    const cw = -ez;
    const cx = (m[0] * ex + m[8] * ez) / cw;
    const cy = (m[5] * ey + m[9] * ez) / cw;
    proj[i * 3] = (cx * 0.5 + 0.5) * W;
    proj[i * 3 + 1] = (-cy * 0.5 + 0.5) * H;
    proj[i * 3 + 2] = cw;
  }
}
function pick(mx, my) {
  if (!proj) return null;
  let best = null, bestScore = Infinity;
  for (let i = 0; i < nodes.length; i++) {
    const nd = nodes[i];
    if (nd.kind === "dust" && dust && !dust.visible) continue;
    const z = proj[i * 3 + 2];
    if (z < 0) continue;
    const dx = proj[i * 3] - mx, dy = proj[i * 3 + 1] - my;
    const d2 = dx * dx + dy * dy;
    const tol = (nd.kind === "entity" || nd.kind === "core" ||
                 nd.kind === "predicate" || nd.kind === "fact") ? 30 : 20;
    if (d2 > tol * tol) continue;
    const score = d2 / (tol * tol) + z * 1e-6;
    if (score < bestScore) { best = nd; bestScore = score; }
  }
  return best;
}

// ====================================================================
// 交互
// ====================================================================
let dragging = false, lastX = 0, lastY = 0, moved = 0;
canvas.addEventListener("mousedown", (e) => {
  dragging = true; lastX = e.clientX; lastY = e.clientY; moved = 0;
  touring = false;
});
window.addEventListener("mouseup", () => { dragging = false; });
window.addEventListener("mousemove", (e) => {
  if (dragging) {
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    moved += Math.abs(dx) + Math.abs(dy);
    goal.theta += dx * 0.005;
    goal.phi = Math.min(3.0, Math.max(0.12, goal.phi - dy * 0.005));
    lastX = e.clientX; lastY = e.clientY;
    $("tip").hidden = true;
  } else {
    hoverAt(e.clientX, e.clientY);
  }
});
canvas.addEventListener("mouseleave", () => { $("tip").hidden = true; });
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  touring = false;
  zoomK = Math.min(6, Math.max(0.12, zoomK * (e.deltaY > 0 ? 1.10 : 0.91)));
  if (framedR !== null) goal.r = framedR * zoomK;
}, { passive: false });

// 点一下：飞进去
canvas.addEventListener("click", (e) => {
  if (moved > 4) return;
  const n = pick(e.clientX, e.clientY);
  if (!n) return;
  const dist = (n.kind === "entity" || n.kind === "core" ||
                n.kind === "predicate") ? 260 : 90;
  flyTo(new THREE.Vector3(n.x, n.y, n.z), dist);
  if (n.kind === "dialogue" || n.kind === "fact" || n.kind === "predicate")
    flashNeighbors(n);
});

function hoverAt(x, y) {
  const n = pick(x, y);
  const tip = $("tip");
  if (!n) { tip.hidden = true; return; }
  const when = n.t ? new Date(n.t * 1000).toLocaleString("zh-CN", {
    month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit",
    hour12: false }) : "";
  if (n.kind === "entity") {
    tip.innerHTML = `<b>${esc(n.label)}</b><div class="meta">实体枢纽 · 名下 ${n.deg} 条经历</div>`;
  } else if (n.kind === "core") {
    tip.innerHTML = `<b>${esc(n.label)}</b><div class="meta">人格核心</div>`;
  } else if (n.kind === "fact") {
    const st = { active: "仍然有效", superseded: "已被取代",
                 retracted: "已撤回" }[n.status] || n.status || "";
    const vt = n.valid_to ? ` · 至 ${new Date(n.valid_to * 1000)
      .toLocaleString("zh-CN", { month: "2-digit", day: "2-digit",
        hour: "2-digit", minute: "2-digit", hour12: false })}` : " · 至今";
    tip.innerHTML = `<b>${esc(n.label)}</b><div class="meta">记忆事实 · ${esc(st)}${vt}</div>` +
      `<div class="meta">${esc(n.text || "")}</div>`;
  } else if (n.kind === "predicate") {
    tip.innerHTML = `<b>${esc(n.label)}</b><div class="meta">谓词 · ` +
      `${esc(n.source || "")} · 名下 ${n.deg} 条事实</div>`;
  } else if (n.kind === "appraisal") {
    const v = (n.valence === null || n.valence === undefined) ? "?" : n.valence.toFixed(2);
    tip.innerHTML = `<b>情绪评估</b><div class="meta">效价 ${v} · ${when}` +
      (n.dt !== undefined ? ` · 距台词 ${n.dt.toFixed(2)}s` : "") + `</div>` +
      `<div class="meta">${esc((n.text || "").slice(0, 160))}</div>`;
  } else if (n.kind === "dust") {
    const kind = n.channel === "appraisal" ? "情绪评估" : n.channel;
    tip.innerHTML = `<b>${esc(kind)}</b><div class="meta">元数据经历 · ${when}</div>` +
      `<div class="meta">${esc((n.text || "").slice(0, 120))}</div>`;
  } else {
    const who = n.source === "用户" ? "你" : n.source;
    tip.innerHTML = `<b>${esc((n.text || "").slice(0, 200))}</b>` +
      `<div class="meta">${esc(who)} · ${when}` +
      (n.valence !== null && n.valence !== undefined ? ` · 效价 ${n.valence.toFixed(2)}` : "") +
      ` · ${n.deg} 缕</div>`;
  }
  tip.style.left = Math.min(x + 16, window.innerWidth - 340) + "px";
  tip.style.top = Math.min(y + 16, window.innerHeight - 120) + "px";
  tip.hidden = false;
}
function esc(s) {
  return (s || "").replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}

// 扩散激活沿边传播：点亮节点 + 它的一跳邻居
function flashNeighbors(n) {
  const want = new Set([n.id]);
  for (const e of lineEdges) {
    if (e.a === n.id) want.add(e.b);
    else if (e.b === n.id) want.add(e.a);
  }
  for (const id of want) {
    const slot = starIdx.get(id);
    if (!slot) continue;
    slot[0][slot[1]] = Math.min(1.4, slot[0][slot[1]] + (id === n.id ? 1.2 : 0.45));
  }
  for (const c of [stars, dust, hubs, facts]) {
    if (c) c.geometry.attributes.aGlow.needsUpdate = true;
  }
}

// ====================================================================
// 星团名（DOM 标签）
// ====================================================================
const labelEls = [];
function ensureLabels() {
  for (const el of labelEls) el.remove();
  labelEls.length = 0;
  for (const c of clusters) {
    if (!c._pos) continue;
    const el = document.createElement("div");
    el.className = "cluster-label";
    el.textContent = c.name || ("星团 " + c.id);
    el.dataset.count = c.n;
    el.style.pointerEvents = "auto";
    el.style.cursor = "pointer";
    el.addEventListener("click", () => {
      flyTo(c._pos, Math.max(140, c._r * 1.6));
    });
    document.body.appendChild(el);
    labelEls.push(el);
  }
}
function updateLabels() {
  if (!labelEls.length) return;
  const v = new THREE.Vector3();
  const W = window.innerWidth, H = window.innerHeight;
  const M = 64;
  v.copy(orbit.target).project(camera);
  const gx = (v.x * 0.5 + 0.5) * W, gy = (-v.y * 0.5 + 0.5) * H;
  const maxN = Math.max(1, ...clusters.map(c => c.n || 1));
  let i = 0;
  for (const c of clusters) {
    if (!c._pos) continue;
    const el = labelEls[i++];
    v.copy(c._pos).project(camera);
    if (v.z > 1) { el.style.opacity = "0"; continue; }
    const px = (v.x * 0.5 + 0.5) * W;
    const py = (-v.y * 0.5 + 0.5) * H;
    let dx = px - gx, dy = py - gy;
    let len = Math.hypot(dx, dy);
    if (len < 1e-3) {
      const ang = (i * 2.399) % (Math.PI * 2);
      dx = Math.cos(ang); dy = Math.sin(ang); len = 1;
    }
    const push = 30 + 78 * Math.sqrt((c.n || 1) / maxN);
    const cx = Math.min(W - M, Math.max(M, px + dx / len * push));
    const cy = Math.min(H - M, Math.max(M, py + dy / len * push));
    el.style.opacity = "1";
    el.style.transform = `translate(-50%,-50%) translate(${cx}px,${cy}px)`;
  }
}

// ====================================================================
// 图例开关
// ====================================================================
for (const span of document.querySelectorAll(".legend span[data-kind]")) {
  const kind = span.dataset.kind;
  if (kind === "dustNode" || kind === "labels") {
    span.addEventListener("click", () => {
      span.classList.toggle("off");
      const on = !span.classList.contains("off");
      if (kind === "dustNode" && dust) dust.visible = on;
      if (kind === "labels") labelEls.forEach(e => e.style.visibility = on ? "visible" : "hidden");
    });
    continue;
  }
  if (kind === "dust") span.classList.add("off");
  span.addEventListener("click", () => {
    edgeVisible[kind] = !edgeVisible[kind];
    span.classList.toggle("off", !edgeVisible[kind]);
    drawLines();
  });
}
const btnTour = $("btnTour");
if (btnTour) {
  btnTour.addEventListener("click", () => {
    touring = !touring;
    btnTour.classList.toggle("on", touring);
    btnTour.textContent = touring ? "❚❚ 巡航中" : "▶ 自动巡航";
  });
}
const btnReset = $("btnReset");
if (btnReset) {
  btnReset.addEventListener("click", () => {
    touring = false;
    if (btnTour) { btnTour.classList.remove("on"); btnTour.textContent = "▶ 自动巡航"; }
    zoomK = 1.0;
    if (framedR !== null) goal.r = framedR;
    goal.target.copy(orbit.target);
  });
}

// ====================================================================
// 数据拉取
// ====================================================================
let builtAt = -1;
const statsEl = $("stats");
async function pullNebula(force) {
  try {
    const r = await fetch("/api/nebula" + (force ? "?force=1" : ""));
    const d = await r.json();
    if (!d || !d.nodes) return;
    if (!force && d.meta && d.meta.built_at === builtAt) return;
    builtAt = d.meta.built_at;
    clearScene();
    buildScene(d);
    const m = d.meta;
    const parts = [`${m.n_dialogue} 句话`];
    if (m.n_appraise) parts.push(`${m.n_appraise} 情绪`);
    if (m.n_fact) parts.push(`${m.n_fact} 事实`);
    if (m.n_event) parts.push(`${m.n_event} 事件`);
    if (m.n_dup) parts.push(`${m.n_dup} 重复`);
    parts.push(`${m.n_edges} 缕`, `${m.build_seconds}s`);
    statsEl.textContent = parts.join(" · ");
  } catch (e) { /* 服务没起 */ }
}

// 点亮：/api/state 的 activations（真值层真实发生的扩散激活）
let lastActT = Date.now() / 1000 - 2;
function applyActivation(acc) {
  let hit = 0;
  const dirty = new Set();
  for (const [nid, v] of Object.entries(acc || {})) {
    const slot = starIdx.get(nid);
    if (!slot) continue;
    slot[0][slot[1]] = Math.min(1.4, slot[0][slot[1]] + 0.5 + v);
    dirty.add(slot[0]);
    hit++;
  }
  for (const c of [stars, dust, hubs, facts]) {
    if (c) c.geometry.attributes.aGlow.needsUpdate = true;
  }
}
async function pullActivations() {
  try {
    const r = await fetch("/api/state");
    const s = await r.json();
    $("moodLine").textContent = s.mood ? ("心情：" + s.mood.label) : "";
    for (const act of (s.activations || [])) {
      if (act.t <= lastActT) continue;
      lastActT = act.t;
      applyActivation(act.obs || act.acc || {});
    }
  } catch (e) { /* 忽略 */ }
}

// ====================================================================
// 尺寸
// ====================================================================
const gl = renderer.getContext();
const POINT_RANGE = gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE) || [1, 64];
function resize() {
  const W = window.innerWidth, H = window.innerHeight;
  const pr = Math.min(window.devicePixelRatio || 1, 1.75);   // retina 上 2 会让 bloom 翻车
  renderer.setPixelRatio(pr);
  renderer.setSize(W, H, false);
  camera.aspect = W / H;
  camera.updateProjectionMatrix();
  if (composer) {
    composer.setPixelRatio(pr);
    composer.setSize(W, H);
    gradePass.uniforms.uResolution.value.set(W * pr, H * pr);
  }
  // 世界单位 → 像素 的换算系数
  const fovRad = THREE.MathUtils.degToRad(camera.fov);
  PX_SCALE = (H * pr) / (2 * Math.tan(fovRad / 2));
  PX_MAX = Math.min(110, POINT_RANGE[1]);
  for (const m of pointMats) {
    m.uniforms.uPixelRatio.value = 1;   // PX_SCALE 里已经含 pr
    m.uniforms.uScale.value = PX_SCALE;
    m.uniforms.uSizeMax.value = PX_MAX;
  }
}
window.addEventListener("resize", resize);

// ====================================================================
// 自适应质量
// ====================================================================
let emaMs = 16.7, lineN = 0, lineTotal = 0;
function adapt(ms) {
  emaMs += (ms - emaMs) * 0.05;
  if (!lines) return;
  if (emaMs > 24 && lineN > 1500) {
    lineN = Math.floor(lineN * 0.88);
    lines.geometry.setDrawRange(0, lineN * 2);
  } else if (emaMs < 15 && lineN < lineTotal) {
    lineN = Math.min(lineTotal, Math.floor(lineN * 1.12) + 1);
    lines.geometry.setDrawRange(0, lineN * 2);
  }
}

// ====================================================================
// 主循环
// ====================================================================
const clock = new THREE.Clock();
let lastNow = performance.now();
function tick() {
  const now = performance.now();
  const rawDt = (now - lastNow) / 1000;
  lastNow = now;
  const dt = Math.min(0.05, clock.getDelta());
  timeUniform.value += dt;
  const t = timeUniform.value;
  if (gradePass) gradePass.uniforms.uTime.value = t;
  if (bgGas) bgGas.material.uniforms.uTime.value = t;

  // 自动巡航：绕星云转 + 缓慢推拉
  if (touring) {
    tourT += dt * 0.045;
    goal.theta = orbit.theta + dt * 0.12;
    goal.phi = 1.15 + 0.45 * Math.sin(tourT * 2.4);
    goal.r = (framedR || 900) * (0.85 + 0.35 * Math.sin(tourT * 1.7));
    orbit.theta += (goal.theta - orbit.theta) * 0.2;
    orbit.phi += (goal.phi - orbit.phi) * 0.2;
    orbit.r += (goal.r - orbit.r) * 0.2;
    applyCamera();
  } else {
    tickCamera(Math.max(dt, 0.001));
  }

  // 气体呼吸（只改 uniform，不重建）
  for (let i = 0; i < gasMeshes.length; i++) {
    const u = gasMeshes[i].material.uniforms;
    u.uStrength.value = 0.20 + 0.06 * Math.sin(t * 0.35 + i * 1.7);
  }
  // 点亮余晖衰减：aGlow 每帧乘 0.995（半衰期约 2.3s）
  for (const c of [stars, dust, hubs, facts]) {
    if (!c) continue;
    const attr = c.geometry.attributes.aGlow;
    const arr = attr.array;
    let dirty = false;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] > 0.002) { arr[i] *= 0.995; dirty = true; }
      else if (arr[i] !== 0) { arr[i] = 0; dirty = true; }
    }
    if (dirty) attr.needsUpdate = true;
  }

  projectAll();
  updateLabels();
  if (composer) composer.render(); else renderer.render(scene, camera);
  adapt(rawDt * 1000);
  requestAnimationFrame(tick);
}

// ====================================================================
// 启动
// ====================================================================
resize();
buildBackdrop();
setupComposer();
resize();
canvas.style.width = "100%";
canvas.style.height = "100%";

window.__nebula = {
  scene, camera, renderer, THREE,
  get composer() { return composer; },
  get bloom() { return bloomPass; },
  get grade() { return gradePass; },
  get nodes() { return nodes; },
  get lines() { return lines; },
  get lineMat() { return lineMat; },
  get gas() { return gasMeshes; },
  get pointMats() { return pointMats; },
  get orbit() { return orbit; },
  get goal() { return goal; },
  get clouds() { return { stars, dust, hubs, facts }; },
  flyTo, frameToContent, flashNeighbors,
};

pullNebula();
pullActivations();
setInterval(() => pullNebula(false), 5000);
setInterval(pullActivations, 1500);
tick();
