import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import * as THREE from 'three';
import { VRButton } from 'three/addons/webxr/VRButton.js';
import { GIFEncoder, quantize, applyPalette } from 'gifenc';

// --- CONFIGURATION DEFAULTS ---
const DEFAULT_CONFIG = {
  gridWidth: 320,  // Increased resolution for better definition
  gridHeight: 240, // Matches 4:3 Aspect Ratio approx
  historySize: 120, 
  separationZ: 40,
  spreadX: 120,    // Wider spread
  spreadY: 90,     // Height spread (4:3 ratio)
  particleSize: 0.25, // Smaller, sharper particles
  trailOpacity: 0.12, // Reduced trails to prevent smearing
};

// --- SHADERS ---

// NEW: Post-Processing Vertex Shader
const POST_VERTEX_SHADER = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// NEW: Post-Processing Fragment Shader (Chromatic Aberration + Vignette)
const POST_FRAGMENT_SHADER = `
  uniform sampler2D tDiffuse;
  varying vec2 vUv;

  void main() {
    vec2 center = vec2(0.5);
    vec2 uv = vUv;
    vec2 distVec = uv - center;
    float distSq = dot(distVec, distVec);
    
    // Chromatic Aberration Strength: Increases with distance squared
    float aber = 0.02 * distSq * 8.0; 

    // Sample channels with offsets
    float r = texture2D(tDiffuse, uv + distVec * aber).r;
    float g = texture2D(tDiffuse, uv).g;
    float b = texture2D(tDiffuse, uv - distVec * aber).b;
    
    // Vignette: Darken edges to simulate camera lens
    float vignette = 1.0 - smoothstep(0.4, 1.4, length(distVec) * 2.0);

    gl_FragColor = vec4(vec3(r, g, b) * vignette, 1.0);
  }
`;

// UPDATED Vertex Shader: Adds Noise, Ripple, INTERACTIVE REPULSION, and NEIGHBOR COLLISION
const VERTEX_SHADER = `
  uniform sampler2D uTexture;
  uniform float uDisplacementStrength;
  uniform float uSize;
  uniform vec2 uGridDimensions;
  uniform vec2 uSpread;
  uniform float uTime;
  uniform float uNoiseStrength;
  uniform vec3 uInteractor; // Mouse or VR Controller position
  uniform float uInteractRadius;
  
  // NEW: Neighbor sampling for collision
  uniform vec2 uTexelSize; 

  varying float vBrightness;
  varying float vNoise;
  varying float vDistToCenter; // For internal shader calculations if needed

  // Simple pseudo-random function
  float rand(vec2 co){
      return fract(sin(dot(co.xy ,vec2(12.9898,78.233))) * 43758.5453);
  }

  void main() {
      vec2 gridUV = vec2(
          mod(float(gl_InstanceID), uGridDimensions.x) / uGridDimensions.x,
          1.0 - floor(float(gl_InstanceID) / uGridDimensions.x) / uGridDimensions.y
      );

      vec4 texColor = texture2D(uTexture, gridUV);
      float brightness = dot(texColor.rgb, vec3(0.299, 0.587, 0.114));
      vBrightness = brightness;

      // --- DIMENSIONAL WARPING ---
      
      // 1. Ripple Effect - Reduced intensity for clarity
      float ripple = sin(gridUV.y * 10.0 + uTime * 2.0) * cos(gridUV.x * 10.0 + uTime) * uNoiseStrength * 1.5;
      
      // 2. High frequency Jitter - Reduced intensity for clarity
      float jitter = (rand(gridUV + uTime) - 0.5) * uNoiseStrength * 2.0 * brightness;
      vNoise = jitter;

      vec3 transformed = position;
      float sizeMod = 1.0 + (jitter * 0.5);
      transformed *= uSize * sizeMod; 

      // --- NEW: PARTICLE COLLISION / SLOPE RESPONSE ---
      // Check neighbors to detect steep gradients ("cliffs")
      // If the texture brightness changes rapidly, we push particles apart to prevent stacking
      float hL = dot(texture2D(uTexture, gridUV - vec2(uTexelSize.x, 0.0)).rgb, vec3(0.33));
      float hR = dot(texture2D(uTexture, gridUV + vec2(uTexelSize.x, 0.0)).rgb, vec3(0.33));
      float hD = dot(texture2D(uTexture, gridUV - vec2(0.0, uTexelSize.y)).rgb, vec3(0.33));
      float hU = dot(texture2D(uTexture, gridUV + vec2(0.0, uTexelSize.y)).rgb, vec3(0.33));

      // Calculate pseudo-normal or gradient slope
      vec2 slope = vec2(hR - hL, hU - hD) * 15.0; // Slightly reduced strength

      // If slope is steep, push particle "downhill" or away from the cliff
      vec3 collisionOffset = vec3(-slope.x * uSpread.x * 0.05, -slope.y * uSpread.y * 0.05, 0.0);

      // 3. Grid Positioning
      vec3 initialPos = vec3(
          (gridUV.x - 0.5) * uSpread.x + ripple * 0.5 + collisionOffset.x, 
          (gridUV.y - 0.5) * uSpread.y + ripple * 0.5 + collisionOffset.y, 
          (brightness * uDisplacementStrength) + ripple + jitter
      );

      // 4. INTERACTIVE REPULSION FIELD (Collision)
      float dist = distance(initialPos, uInteractor);
      if (dist < uInteractRadius) {
          vec3 pushDir = normalize(initialPos - uInteractor);
          float force = (uInteractRadius - dist) / uInteractRadius;
          force = pow(force, 2.0) * 20.0; 
          initialPos += pushDir * force;
      }

      vec4 mvPosition = modelViewMatrix * vec4(initialPos + transformed, 1.0);
      
      vDistToCenter = length(mvPosition.xy) / 50.0;

      gl_Position = projectionMatrix * mvPosition;
  }
`;

// Fragment Shader: Lens Flare shape + Spectral tinting
const FRAGMENT_SHADER = `
  uniform vec3 uColor;
  varying float vBrightness;
  varying float vNoise;
  varying float vDistToCenter;

  void main() {
      vec2 coord = gl_PointCoord - vec2(0.5);
      float dist = length(coord);
      
      // Lens Flare Shape
      float core = 1.0 - smoothstep(0.0, 0.4, dist);
      float hStreak = 1.0 - smoothstep(0.0, 0.5, abs(coord.y) * 4.0 + abs(coord.x) * 0.5);
      float vStreak = 1.0 - smoothstep(0.0, 0.5, abs(coord.x) * 4.0 + abs(coord.y) * 0.5);
      float shape = core + (hStreak * 0.3) + (vStreak * 0.3);
      
      if (shape < 0.1) discard;

      // Basic tinting per particle (Post-process handles global aberration now, but we keep this for VR)
      vec3 finalColor = uColor;
      
      // Dim dark particles
      float alpha = shape;
      alpha *= smoothstep(0.1, 0.3, vBrightness + (abs(vNoise)*0.1));

      gl_FragColor = vec4(finalColor * 1.5, alpha);
  }
`;

// --- REACT COMPONENT ---

const App = () => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [started, setStarted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  // GIF Recording State
  const [isRecording, setIsRecording] = useState(false);
  const triggerRecordRef = useRef<() => void>(null);

  // Dynamic Controls State
  const [params, setParams] = useState({
    timeSeparation: 5,  // REDUCED: Tighter offset keeps body coherent
    noiseStrength: 0.1, // REDUCED: Less glitch, more definition
    depth: 50,          // Z displacement
  });

  // Ref to pass params to the animation loop without re-triggering effects
  const paramsRef = useRef(params);
  useEffect(() => { paramsRef.current = params; }, [params]);

  const startExperience = async () => {
    try {
      setStarted(true);
      const { captureGif } = await initThreeJS(mountRef.current!, paramsRef, (recordingStatus) => {
          setIsRecording(recordingStatus);
      });
      triggerRecordRef.current = captureGif;
    } catch (e: any) {
      setError(e.message || 'Failed to initialize');
      setStarted(false);
    }
  };

  const handleRecordClick = () => {
    if (triggerRecordRef.current && !isRecording) {
      triggerRecordRef.current();
    }
  };

  return (
    <div style={{ width: '100%', height: '100%', position: 'relative', background: '#000', overflow: 'hidden' }}>
      <div ref={mountRef} style={{ width: '100%', height: '100%' }} />
      
      {/* INITIALIZATION OVERLAY */}
      {!started && !error && (
        <div style={{
          position: 'absolute', top: 0, left: 0, width: '100%', height: '100%',
          display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
          backgroundColor: 'rgba(0,0,0,0.9)', color: 'white', zIndex: 20,
          background: 'radial-gradient(circle, rgba(20,20,30,1) 0%, rgba(0,0,0,1) 100%)'
        }}>
          <h1 style={{ 
            fontFamily: '"Courier New", Courier, monospace', 
            letterSpacing: '8px', 
            textShadow: '0 0 20px #0ff, 2px 2px 0px #f0f',
            fontSize: '3rem',
            marginBottom: '10px',
            textAlign: 'center'
          }}>DIMENSIONAL_RIFT<br/><span style={{fontSize:'1.5rem', color:'#888'}}>VR_READY</span></h1>
          <p style={{ fontFamily: 'monospace', color: '#888', marginBottom: '40px' }}>
            // WEBCAM_INPUT_REQUIRED //<br/>
            // CONNECT VR HEADSET FOR STEREO DIMENSION //
          </p>
          <button 
            onClick={startExperience}
            style={{
              background: 'rgba(0,0,0,0.5)', 
              color: '#0ff', 
              border: '1px solid #0ff',
              padding: '20px 40px', 
              fontSize: '1rem', 
              cursor: 'pointer',
              textTransform: 'uppercase', 
              letterSpacing: '4px', 
              fontFamily: 'monospace',
              boxShadow: '0 0 15px rgba(0,255,255,0.2)',
              transition: 'all 0.3s ease'
            }}
            onMouseOver={(e) => {
              e.currentTarget.style.background = '#0ff';
              e.currentTarget.style.color = '#000';
              e.currentTarget.style.boxShadow = '0 0 30px rgba(0,255,255,0.8)';
            }}
            onMouseOut={(e) => {
              e.currentTarget.style.background = 'rgba(0,0,0,0.5)';
              e.currentTarget.style.color = '#0ff';
              e.currentTarget.style.boxShadow = '0 0 15px rgba(0,255,255,0.2)';
            }}
          >
            Initialize System
          </button>
        </div>
      )}

      {/* CONTROLS OVERLAY (Visible when started, HIDDEN IN VR) */}
      {started && (
        <div id="ui-overlay" style={{
          position: 'absolute', bottom: 30, left: '50%', transform: 'translateX(-50%)',
          width: '90%', maxWidth: '700px',
          display: 'flex', gap: '20px', alignItems: 'center', justifyContent: 'center',
          zIndex: 10, padding: '20px', 
          background: 'linear-gradient(90deg, rgba(0,0,0,0) 0%, rgba(0,0,0,0.8) 20%, rgba(0,0,0,0.8) 80%, rgba(0,0,0,0) 100%)',
          fontFamily: 'monospace', color: '#0ff'
        }}>
          <div style={{ flex: 1 }}>
            <label style={{ display: 'block', marginBottom: '5px', fontSize: '0.8rem', textShadow: '0 0 5px #0ff' }}>
              TIME_SEPARATION
            </label>
            <input 
              type="range" min="0" max="40" step="1" 
              value={params.timeSeparation}
              onChange={(e) => setParams(p => ({...p, timeSeparation: parseInt(e.target.value)}))}
              style={{ width: '100%', accentColor: '#0ff' }}
            />
          </div>
          <div style={{ flex: 1 }}>
            <label style={{ display: 'block', marginBottom: '5px', fontSize: '0.8rem', textShadow: '0 0 5px #f0f' }}>
              REALITY_WARP
            </label>
            <input 
              type="range" min="0" max="2" step="0.01" 
              value={params.noiseStrength}
              onChange={(e) => setParams(p => ({...p, noiseStrength: parseFloat(e.target.value)}))}
              style={{ width: '100%', accentColor: '#f0f' }}
            />
          </div>
           <div style={{ flex: 1 }}>
            <label style={{ display: 'block', marginBottom: '5px', fontSize: '0.8rem', textShadow: '0 0 5px #ff0' }}>
              DEPTH_FIELD
            </label>
            <input 
              type="range" min="10" max="150" step="1" 
              value={params.depth}
              onChange={(e) => setParams(p => ({...p, depth: parseInt(e.target.value)}))}
              style={{ width: '100%', accentColor: '#ff0' }}
            />
          </div>
          
          {/* GIF BUTTON */}
          <div style={{ flex: '0 0 auto', display: 'flex', alignItems: 'center' }}>
            <button 
              onClick={handleRecordClick}
              disabled={isRecording}
              style={{
                background: isRecording ? '#f00' : 'transparent',
                color: isRecording ? '#fff' : '#0ff',
                border: '1px solid #0ff',
                borderRadius: '50%',
                width: '60px',
                height: '60px',
                cursor: isRecording ? 'wait' : 'pointer',
                fontFamily: 'monospace',
                fontSize: '0.7rem',
                textShadow: '0 0 5px #0ff',
                boxShadow: isRecording ? '0 0 20px #f00' : '0 0 10px #0ff',
                transition: 'all 0.3s ease',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                textAlign: 'center'
              }}
            >
              {isRecording ? 'REC...' : 'MAKE GIF'}
            </button>
          </div>
        </div>
      )}

      {error && (
        <div style={{
          position: 'absolute', top: 0, left: 0, width: '100%', height: '100%',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          backgroundColor: '#000', color: '#f00', zIndex: 10, fontFamily: 'monospace'
        }}>
          <p>SYSTEM_FAILURE: {error}</p>
        </div>
      )}
    </div>
  );
};

// --- THREE.JS LOGIC ---

async function initThreeJS(
    container: HTMLElement, 
    paramsRef: React.MutableRefObject<any>,
    onRecordingStatus: (status: boolean) => void
) {
  // 1. Scene
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x000000, 0.008); 

  const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
  camera.position.z = 60;
  
  const renderer = new THREE.WebGLRenderer({ 
      antialias: false, 
      preserveDrawingBuffer: true, // ENABLED for GIF Capture logic availability
      powerPreference: "high-performance"
  });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.autoClear = false;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.xr.enabled = true; // Enable VR
  container.appendChild(renderer.domElement);

  // Add VR Button
  document.body.appendChild(VRButton.createButton(renderer));

  // --- POST PROCESSING SETUP ---
  const renderTarget = new THREE.WebGLRenderTarget(
    window.innerWidth * renderer.getPixelRatio(),
    window.innerHeight * renderer.getPixelRatio(),
    {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
    }
  );
  
  const postScene = new THREE.Scene();
  const postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const postMaterial = new THREE.ShaderMaterial({
    vertexShader: POST_VERTEX_SHADER,
    fragmentShader: POST_FRAGMENT_SHADER,
    uniforms: {
      tDiffuse: { value: null }
    },
    depthTest: false,
    depthWrite: false
  });
  const postMesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), postMaterial);
  postScene.add(postMesh);


  // 2. Interaction & Collision Setup
  const interactorPos = new THREE.Vector3(999, 999, 999); 
  
  // VR Controllers
  const controller1 = renderer.xr.getController(0);
  scene.add(controller1);
  const controller2 = renderer.xr.getController(1);
  scene.add(controller2);

  // 3. Webcam
  const video = document.createElement('video');
  video.autoplay = true; 
  video.muted = true; 
  video.playsInline = true;
  
  const stream = await navigator.mediaDevices.getUserMedia({ 
      video: { width: 640, height: 480, frameRate: { ideal: 60 } } 
  });
  video.srcObject = stream;
  await video.play();

  const videoTexture = new THREE.VideoTexture(video);
  videoTexture.minFilter = THREE.LinearFilter;
  videoTexture.magFilter = THREE.LinearFilter;
  videoTexture.format = THREE.RGBAFormat;

  // 4. History Buffer (Ring Buffer)
  const copyScene = new THREE.Scene();
  const copyCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const copyMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2), 
    new THREE.MeshBasicMaterial({ map: videoTexture })
  );
  copyScene.add(copyMesh);

  const historyBuffers: THREE.WebGLRenderTarget[] = [];
  for (let i = 0; i < DEFAULT_CONFIG.historySize; i++) {
    historyBuffers.push(new THREE.WebGLRenderTarget(512, 512, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      type: THREE.HalfFloatType,
      generateMipmaps: false
    }));
  }
  let bufferIndex = 0;

  // 5. Particles
  const particleCount = DEFAULT_CONFIG.gridWidth * DEFAULT_CONFIG.gridHeight;
  const instancedGeo = new THREE.InstancedBufferGeometry();
  const baseGeo = new THREE.PlaneGeometry(1, 1);
  instancedGeo.index = baseGeo.index;
  instancedGeo.attributes.position = baseGeo.attributes.position;
  instancedGeo.attributes.uv = baseGeo.attributes.uv;

  // Create Shader Material
  const createMaterial = (color: THREE.Vector3) => {
    return new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms: {
        uTexture: { value: null },
        uColor: { value: color },
        uGridDimensions: { value: new THREE.Vector2(DEFAULT_CONFIG.gridWidth, DEFAULT_CONFIG.gridHeight) },
        uDisplacementStrength: { value: DEFAULT_CONFIG.separationZ },
        uSize: { value: DEFAULT_CONFIG.particleSize },
        uSpread: { value: new THREE.Vector2(DEFAULT_CONFIG.spreadX, DEFAULT_CONFIG.spreadY) },
        uTime: { value: 0 },
        uNoiseStrength: { value: 0 },
        uInteractor: { value: interactorPos },
        uInteractRadius: { value: 15.0 },
        uTexelSize: { value: new THREE.Vector2(1.0/512.0, 1.0/512.0) } // Assuming 512x512 texture size from history buffer
      },
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.AdditiveBlending,
    });
  };

  const matR = createMaterial(new THREE.Vector3(1.0, 0.1, 0.2));  
  const matG = createMaterial(new THREE.Vector3(0.1, 1.0, 0.8)); 
  const matB = createMaterial(new THREE.Vector3(0.2, 0.3, 1.0)); 

  const meshR = new THREE.InstancedMesh(instancedGeo, matR, particleCount);
  const meshG = new THREE.InstancedMesh(instancedGeo, matG, particleCount);
  const meshB = new THREE.InstancedMesh(instancedGeo, matB, particleCount);

  // Group
  const cloudGroup = new THREE.Group();
  cloudGroup.add(meshR);
  cloudGroup.add(meshG);
  cloudGroup.add(meshB);
  scene.add(cloudGroup);

  // 6. Trails
  const fadeMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(2, 2), 
    new THREE.MeshBasicMaterial({ color: 0x000000, transparent: true, opacity: DEFAULT_CONFIG.trailOpacity })
  );
  const fadeScene = new THREE.Scene();
  fadeScene.add(fadeMesh);

  // 7. Interaction
  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  let time = 0;
  
  const onMouseMove = (e: MouseEvent) => {
    mouse.x = (e.clientX / window.innerWidth) * 2 - 1;
    mouse.y = -(e.clientY / window.innerHeight) * 2 + 1;
    
    // Rotation
    const mouseX = (e.clientX - window.innerWidth / 2) * 0.001;
    const mouseY = (e.clientY - window.innerHeight / 2) * 0.001;
    cloudGroup.rotation.x = mouseY * 1.5;
    cloudGroup.rotation.y = mouseX * 1.5;
  };
  window.addEventListener('mousemove', onMouseMove);

  const onResize = () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderTarget.setSize(window.innerWidth * renderer.getPixelRatio(), window.innerHeight * renderer.getPixelRatio());
  };
  window.addEventListener('resize', onResize);

  const getSafeIndex = (index: number, length: number) => {
    return ((index % length) + length) % length;
  };

  // --- GIF RECORDING LOGIC ---
  const GIF_WIDTH = 400; // Small size for performance
  const GIF_HEIGHT = 300;
  const GIF_DURATION_FRAMES = 60; // 3 seconds at 20fps
  
  let gifEncoder: any = null;
  let recordingFrames = 0;
  let isRecording = false;

  // Temporary canvas for resizing frames
  const tempCanvas = document.createElement('canvas');
  tempCanvas.width = GIF_WIDTH;
  tempCanvas.height = GIF_HEIGHT;
  const tempCtx = tempCanvas.getContext('2d', { willReadFrequently: true });

  const captureGif = () => {
      if (isRecording) return;
      isRecording = true;
      recordingFrames = 0;
      onRecordingStatus(true);

      // Init Encoder
      gifEncoder = new GIFEncoder();
      
      console.log('Started GIF recording...');
  };

  const processGifFrame = () => {
      if (!isRecording || !gifEncoder || !tempCtx) return;

      // Draw the current Three.js canvas to temp canvas (resize)
      // Note: renderer.domElement has the content because we rendered to screen last
      tempCtx.drawImage(renderer.domElement, 0, 0, GIF_WIDTH, GIF_HEIGHT);
      
      const { data, width, height } = tempCtx.getImageData(0, 0, GIF_WIDTH, GIF_HEIGHT);
      const palette = quantize(data, 256);
      const index = applyPalette(data, palette);
      
      gifEncoder.writeFrame(index, width, height, { palette, delay: 50 }); // 50ms = 20fps

      recordingFrames++;

      if (recordingFrames >= GIF_DURATION_FRAMES) {
          finishGif();
      }
  };

  const finishGif = () => {
      isRecording = false;
      onRecordingStatus(false);
      
      const bytes = gifEncoder.finish();
      const blob = new Blob([bytes], { type: 'image/gif' });
      const url = URL.createObjectURL(blob);
      
      const link = document.createElement('a');
      link.href = url;
      link.download = `dimensional_rift_${Date.now()}.gif`;
      link.click();
      
      console.log('GIF Downloaded');
      gifEncoder = null;
  };

  // --- ANIMATION LOOP ---
  
  renderer.setAnimationLoop(() => {
    time += 0.02;
    const currentParams = paramsRef.current;

    // A. Update History
    if (video.readyState >= video.HAVE_CURRENT_DATA) {
      renderer.setRenderTarget(historyBuffers[bufferIndex]);
      renderer.render(copyScene, copyCamera);
      renderer.setRenderTarget(null);

      const hSize = DEFAULT_CONFIG.historySize;
      const sep = currentParams.timeSeparation;
      
      const idxR = getSafeIndex(bufferIndex, hSize);
      const idxG = getSafeIndex(bufferIndex - sep, hSize);
      const idxB = getSafeIndex(bufferIndex - (sep * 2), hSize);

      matR.uniforms.uTexture.value = historyBuffers[idxR].texture;
      matG.uniforms.uTexture.value = historyBuffers[idxG].texture;
      matB.uniforms.uTexture.value = historyBuffers[idxB].texture;

      bufferIndex = (bufferIndex + 1) % hSize;
    }

    // B. Interaction
    if (renderer.xr.isPresenting) {
      interactorPos.copy(controller1.position);
      cloudGroup.rotation.y += controller2.position.x * 0.05;
    } else {
      raycaster.setFromCamera(mouse, camera);
      const planeZ = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
      const target = new THREE.Vector3();
      raycaster.ray.intersectPlane(planeZ, target);
      if (target) {
        interactorPos.copy(target);
      }
    }

    // C. Uniforms
    [matR, matG, matB].forEach(mat => {
      mat.uniforms.uTime.value = time;
      mat.uniforms.uNoiseStrength.value = currentParams.noiseStrength;
      mat.uniforms.uDisplacementStrength.value = currentParams.depth;
      mat.uniforms.uInteractor.value = interactorPos;
    });

    // D. Render
    if (renderer.xr.isPresenting) {
        renderer.render(scene, camera); 
    } else {
        // Desktop Render with Post-Processing
        renderer.setRenderTarget(renderTarget);
        renderer.render(fadeScene, copyCamera); 
        renderer.render(scene, camera);
        
        // Final pass to screen
        renderer.setRenderTarget(null);
        postMaterial.uniforms.tDiffuse.value = renderTarget.texture;
        renderer.render(postScene, postCamera);

        // E. Capture GIF Frame (Only on Desktop)
        if (isRecording) {
            processGifFrame();
        }
    }
  });

  // Return controls
  return {
      captureGif,
      cleanup: () => {
        renderer.setAnimationLoop(null);
        window.removeEventListener('mousemove', onMouseMove);
        window.removeEventListener('resize', onResize);
        video.pause();
        stream.getTracks().forEach(track => track.stop());
        renderer.dispose();
        renderTarget.dispose();
        document.body.removeChild(document.body.lastChild!);
      }
  };
}

const root = createRoot(document.getElementById('root')!);
root.render(<App />);