# axlgl

**Near-EEVEE 3D PBR rendering at 6×–60× the speed—in pure Python & ModernGL, with zero Blender install.**

Runs natively on **Windows (WGL)**, **macOS (CGL)**, **Linux (GLX/EGL)**, and headless cloud GPUs (**Colab L4/T4**). Built for fast 3D animation, `.glb` turntables, skinned character renders, and automated short-form video pipelines.

## Key Features

- **1-Command `.glb` Rendering & Turntables:** Drop any `.glb` model or animated glTF scene—auto-framed with 3-point studio lighting and direct FFmpeg MP4/PNG output.
- **GPU Skeletal Skinning (`v3.0`):** Smooth weighted bone deformation (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, up to 128 bones) + keyframe TRS & quaternion slerp animation for Mixamo, Blender armatures, and Roblox R15/R6.
- **EEVEE-Class PBR & Post-FX Stack:**
  - GGX microfacet PBR + normal maps + metallic/roughness + emissive glow
  - 360° 4-light omni point-light shadow atlas (`2304×1536`) + 16-tap PCF directional sun shadows
  - Screen-Space Reflections (16-step SSR) & Dual-Radius HBAO
  - **Screen-Space Glass Refraction (`v3.0`):** IOR refraction + subtle chromatic dispersion + Fresnel for `KHR_materials_transmission` and transparent glass
  - **Volumetric Sun God-Rays (`v3.0`):** 16-step radial sky-occluded light shafts
  - **24-Tap Hero-Locked Bokeh DoF:** Golden-Angle Vogel Disk with foreground depth-gating (zero dark halos)
  - NaN-proof 4-level Dual-Kawase HDR Bloom + Blender `Standard` / `AgX` / `ACES` tonemapping + FXAA

## Honest Speed & Quality Benchmark

Measured on a 35-second, 1080×1920 @ 24fps animated short (~835 frames):

| Renderer | Typical Time (835 frames) | Speed vs. `axlgl` | Notes |
| :--- | :--- | :--- | :--- |
| **`axlgl` (RTX 3060 / Colab L4)** | **~2.0–3.5 min** | **1×** | ~90% EEVEE parity, zero Blender startup |
| Blender EEVEE Next (GPU) | ~20–55 min | 6×–18× slower | True raytraced GI & off-screen reflections |
| Blender Cycles (GPU OptiX) | ~55 min–3.5 hrs | 20×–70× slower | Path-traced photorealism |

*Honest note:* `axlgl` is a rasterized OpenGL 3.3 cinema renderer, not a path tracer. For cloth or fluid physics, bake the simulation in Blender to `.glb` and let `axlgl` render it 10×–50× faster.

## Quick Start (Local: Windows / macOS / Linux)

Requires Python 3.9+ and `ffmpeg` on your `PATH`.

```bash
git clone https://github.com/<your-username>/axlgl.git
cd axlgl
pip install -e .
```

### 1. Render Any `.glb` Model as a 360° Turntable MP4
```bash
axlgl model.glb turntable.mp4 --turntable --res 1920x1080 --duration 4 --look warm_studio
```

### 2. Render a Skinned Animated `.glb` (Mixamo / Blender / Roblox R15)
```bash
axlgl character.glb out.mp4 --res 1080x1920 --look pink_sunset --godrays 0.25
```

### 3. Render a Single High-Res PNG Frame
```bash
axlgl model.glb preview.png --res 1920x1080 --look daylight
```

### 4. Render a `town-story-engine` `bake.json` Scene
```bash
axlgl path/to/bake.json out.mp4 --glb-cache ./glb_cache --res 1080x1920
```

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--res` | `1920x1080` | Output resolution (`WIDTHxHEIGHT`, e.g. `1080x1920` for vertical) |
| `--look` | `warm_studio` | Lighting preset: `daylight`, `warm_studio`, `pink_sunset`, `dusk`, `midnight`, `blue_bedroom`, `lamp_night` |
| `--turntable` | off | Smooth 360° orbit camera around `.glb` input |
| `--duration` | `4.0` | Video length in seconds for `.glb` output |
| `--fps` | `24` | Output frame rate |
| `--anim` | `0` | glTF animation clip index |
| `--godrays` | `0.22` | Volumetric sun light-shaft strength (`0` to disable) |
| `--dof` | `0.0` | `0` = auto bokeh DoF, `< 0` = off, `> 0` = custom strength |
| `--tonemap` | `standard` | `standard` (Blender Standard), `agx`, or `aces` |
| `--studs` | off | Enable classic 1-stud floor shading on `.glb` ground |

## License

MIT — see [LICENSE](LICENSE).
