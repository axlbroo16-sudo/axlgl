# axlgl

**Near-EEVEE 3D PBR rendering at 6×–60× the speed—in pure Python & ModernGL, with zero Blender install.**

Runs natively on **Windows (WGL)**, **macOS (CGL)**, **Linux (GLX/EGL)**, and headless cloud GPUs (**Colab L4/T4**). Built for fast 3D animation, `.glb` turntables, skinned character renders, and automated short-form video pipelines.

## Key Features

- **1-Command `.glb` Rendering & Turntables:** Drop any `.glb` model or animated glTF scene—auto-framed with 3-point studio lighting and direct FFmpeg MP4/PNG output.
- **GPU Skeletal Skinning (`v3.0`):** Smooth weighted bone deformation (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, up to 128 bones) + keyframe TRS & quaternion slerp animation for Mixamo, Blender armatures, and Roblox R15/R6.
- **Cinema Pipeline (`v5.1`–`v5.6`):**
  - **Merged Shadow VAOs & Static Omni-Shadow Depth Cache (`v5.1`):** 1-quad GPU `gl_FragDepth` cache, pre-transposed uniforms, and state-change skipping (lossless 21× speedup over `v4.9`).
  - **2-Pass PCSS Contact-Hardening Soft Shadows (`v5.2`):** Blocker search + variable-radius IGN-TAA Poisson filtering for the `2048×2048` sun shadow map and all 4 omni point lights (`384×384` × 24 atlas).
  - **Baked L2 Spherical-Harmonic (SH) Light Probes (`v5.3.1`):** Evaluates directional 360° room bounce from `<set>_lights.json` probes automatically.
  - **Shadow-Mapped Volumetric Light Beams (`v5.4`):** Half-res IGN-jittered ray marching against the omni/sun shadow maps + depth-aware separable bilateral denoise.
  - **Velocity Buffer + Real TAA + 16-Tap Motion Blur (`v5.5`):** Dedicated `RG16F` screen-space velocity pass with YCoCg 3×3 variance-clipped 1-pass temporal AA, cut/teleport resets, and foreground depth-guarded motion blur.
  - **Direct FFmpeg / `h264_nvenc` Segment Pipe (`v5.6`):** Auto-probed hardware NVENC (`-cq 14`, `libx264 -crf 12` fallback), GPU-side vertical flip (`u_vflip`), bounded-queue async pipe writer, Rec.709 VUI tags, and `+faststart`.
- **EEVEE-Class PBR & Post-FX Stack:**
  - GGX microfacet PBR + normal maps + metallic/roughness + emissive glow
  - Screen-Space Reflections (16-step SSR) & Dual-Radius HBAO
  - **Screen-Space Glass Refraction (`v3.0`):** IOR refraction + subtle chromatic dispersion + Fresnel for `KHR_materials_transmission` and transparent glass
  - **Volumetric Sun God-Rays (`v3.0`):** 16-step radial sky-occluded light shafts
  - **24-Tap Hero-Locked Bokeh DoF:** Golden-Angle Vogel Disk with foreground depth-gating (zero dark halos)
  - NaN-proof 4-level Dual-Kawase HDR Bloom + Blender `Standard` / `AgX` / `ACES` tonemapping + FXAA

## Honest Speed & Quality Benchmark

### `v4.9` → `v5.6` Progression (185 frames @ 1080×1920, Colab GPU, `panchiko_deathmetal_v2/segs/1`)

| Version | Key Upgrade | Render Time (185f) | Throughput | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `v4.9` | Verified baseline | `278.2s` | `0.66 FPS` | Original per-object shadow pass |
| `v5.1` | Merged shadow VAOs + static omni cache | `13.06s` | `14.2 FPS` | Bit-exact lossless 21× speedup |
| `v5.4` | + PCSS + L2 SH + volumetric beams | `14.55s` | `12.7 FPS` | `png_dir`, 8 PBR passes/frame |
| `v5.5` | + `RG16F` velocity TAA + 16-tap MB | `11.87s` | `15.6 FPS` | `png_dir`, 1 PBR pass/frame |
| **`v5.6`** | **+ Direct `h264_nvenc` MP4 pipe** | **`10.31s`** | **`17.9 FPS`** | **~27× vs `v4.9`, `44.47 dB` PSNR vs PNG, `8.42 MB` MP4** |

### 5-Set EEVEE 5.0.1 Parity (`panchiko_deathmetal_v2`)

Across 5 representative sets (`charity_shop`, `bedroom_2000` × 2, `pc_den`, `neon_balcony`), `v5.5` measured:
- **NVIDIA FLIP:** `0.2802` | **LPIPS:** `0.2967` | **L1:** `0.0850`
- `v5.6` direct `h264_nvenc -cq 14` pipe matches lossless PNG at **`44.47 dB` PSNR** (`mean_diff = 1.16`, `max_diff = 17` on `f77`).

### Reference Comparison (35s Short, ~835 frames @ 1080×1920 @ 24fps)

| Renderer | Typical Time (835 frames) | Speed vs. `axlgl` | Notes |
| :--- | :--- | :--- | :--- |
| **`axlgl` (`v5.6`, Colab L4 / RTX 3060)** | **~47s render** | **1×** | Direct NVENC MP4, zero Blender startup |
| Blender EEVEE Next (GPU) | ~20–55 min | 25×–70× slower | True raytraced GI & off-screen reflections |
| Blender Cycles (GPU OptiX) | ~55 min–3.5 hrs | 70×–260× slower | Path-traced photorealism |

*Honest note:* `axlgl` is a rasterized OpenGL 3.3 cinema renderer, not a path tracer. For cloth or fluid physics, bake the simulation in Blender to `.glb` and let `axlgl` render it dramatically faster. In Colab runs where NVENC is known present, set `AXLGL_CODEC=h264_nvenc` to skip the ~2s FFmpeg encoder probe per segment.

## Quick Start (Local: Windows / macOS / Linux)

Requires Python 3.9+ and `ffmpeg` on your `PATH`.

```bash
git clone https://github.com/axlbroo16-sudo/axlgl.git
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

## Environment Variables (`v5.x`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `AXLGL_TAA` | `4` | Halton-N supersampling count for single frames, frame 0, and hard cuts |
| `AXLGL_SH` | `1` | Enable baked L2 spherical-harmonic room bounce probes (`0` to disable) |
| `AXLGL_VOLUMETRIC` | `1.0` | Shadow-mapped volumetric light beam strength (`0` to disable) |
| `AXLGL_VEL_MB` | `1` | Enable `RG16F` velocity buffer + 1-pass TAA + 16-tap motion blur (`0` = `v5.4` fallback) |
| `AXLGL_CODEC` | `auto` | MP4 encoder: `auto` (probes `h264_nvenc`, falls back to `libx264`), `h264_nvenc`, or `libx264` |
| `AXLGL_NVENC_CQ` | `14` | Constant-quality target for `h264_nvenc` VBR encoding |
| `AXLGL_X264_CRF` | `12` | CRF quality target for `libx264` fallback (`AXLGL_X264_PRESET` defaults to `veryfast`) |
| `AXLGL_PIPE_VFLIP` | `1` | Flip vertically on the GPU in `FXAA_FS` when piping MP4 (`0` = FFmpeg CPU `-vf vflip`) |
| `AXLGL_PIPE_ASYNC` | `1` | Stream raw RGB frames to FFmpeg via bounded 4-frame background thread (`0` = synchronous) |

## License

MIT — see [LICENSE](LICENSE).
