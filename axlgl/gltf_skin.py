"""Pure-Python glTF 2.0 (.glb) skeletal skinning, animation, and glass-material parser.

Zero extra dependencies beyond NumPy + Pillow. Supports:
- Static and skinned meshes (JOINTS_0, WEIGHTS_0, inverseBindMatrices, up to 128 bones)
- Keyframe TRS animations with linear interpolation + quaternion slerp
- PBR textures (baseColor, normal, metallicRoughness, emissive) & KHR_materials_transmission / alpha glass detection
"""

import io
import json
import math
import struct
import numpy as np
from PIL import Image


_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _quat_to_mat4(q):
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(4, dtype=np.float32)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)


def _trs_to_mat4(t, r, s):
    m = _quat_to_mat4(r)
    m[:3, 0] *= float(s[0])
    m[:3, 1] *= float(s[1])
    m[:3, 2] *= float(s[2])
    m[:3, 3] = [float(t[0]), float(t[1]), float(t[2])]
    return m


def _slerp(q0, q1, u):
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 /= max(np.linalg.norm(q0), 1e-8)
    q1 /= max(np.linalg.norm(q1), 1e-8)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + u * (q1 - q0)
        return (out / max(np.linalg.norm(out), 1e-8)).astype(np.float32)
    theta = math.acos(max(-1.0, min(1.0, dot)))
    st = math.sin(theta)
    w0 = math.sin((1.0 - u) * theta) / st
    w1 = math.sin(u * theta) / st
    return (w0 * q0 + w1 * q1).astype(np.float32)


class GLBScene:
    """Parsed glTF 2.0 binary (.glb) asset with optional skeletal skinning and animation clips."""

    def __init__(self, path):
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) < 20 or raw[:4] != b"glTF":
            raise ValueError(f"Not a valid binary .glb file: {path}")
        _magic, _ver, _length = struct.unpack_from("<4sII", raw, 0)
        off = 12
        gltf = None
        bin_data = b""
        while off + 8 <= len(raw):
            clen, ctype = struct.unpack_from("<II", raw, off)
            off += 8
            chunk = raw[off:off + clen]
            off += clen
            if ctype == 0x4E4F534A:  # JSON
                gltf = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:  # BIN
                bin_data = chunk
        if gltf is None:
            raise ValueError(f"Missing JSON chunk in {path}")
        self.gltf = gltf
        self.bin = bin_data
        self.nodes = gltf.get("nodes", [])
        self.skins = gltf.get("skins", [])
        self.animations = gltf.get("animations", [])
        self.materials = gltf.get("materials", [])
        self.textures = gltf.get("textures", [])
        self.images = gltf.get("images", [])
        self._pil_cache = {}
        self.parent_map = {}
        for pi, nd in enumerate(self.nodes):
            for ci in nd.get("children", []):
                self.parent_map[ci] = pi
        self.skin_ibms = []
        for sk in self.skins:
            if "inverseBindMatrices" in sk:
                ibms = self._read_accessor(sk["inverseBindMatrices"]).reshape(-1, 4, 4)
                # glTF stores MAT4 column-major -> transpose to row-major numpy
                ibms = np.transpose(ibms, (0, 2, 1)).astype(np.float32)
            else:
                ibms = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], len(sk.get("joints", [])), axis=0)
            self.skin_ibms.append(ibms)

        # Convert glTF Y-up -> Z-up (matching axlgl / Blender world convention)
        self.yup_to_zup = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)

    def _read_accessor(self, acc_idx):
        acc = self.gltf["accessors"][acc_idx]
        bv = self.gltf["bufferViews"][acc["bufferView"]]
        dtype = _COMP_DTYPE[acc["componentType"]]
        ncomp = _TYPE_COUNT[acc["type"]]
        count = acc["count"]
        byte_off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        item_sz = np.dtype(dtype).itemsize * ncomp
        if stride and stride != item_sz:
            out = np.empty((count, ncomp), dtype=dtype)
            for i in range(count):
                s = byte_off + i * stride
                out[i] = np.frombuffer(self.bin, dtype=dtype, count=ncomp, offset=s)
        else:
            out = np.frombuffer(self.bin, dtype=dtype, count=count * ncomp, offset=byte_off).reshape(count, ncomp).copy()
        if acc.get("normalized") and np.issubdtype(dtype, np.integer):
            out = out.astype(np.float32) / float(np.iinfo(dtype).max)
        return out

    def _load_tex_pil(self, tex_info):
        if not tex_info or "index" not in tex_info:
            return None
        tidx = tex_info["index"]
        if tidx in self._pil_cache:
            return self._pil_cache[tidx]
        tex = self.textures[tidx]
        img_idx = tex.get("source")
        if img_idx is None:
            return None
        img_def = self.images[img_idx]
        if "bufferView" in img_def:
            bv = self.gltf["bufferViews"][img_def["bufferView"]]
            bo = bv.get("byteOffset", 0)
            bl = bv["byteLength"]
            pil = Image.open(io.BytesIO(self.bin[bo:bo + bl])).convert("RGBA")
            self._pil_cache[tidx] = pil
            return pil
        return None

    def animation_duration(self, anim_idx=0):
        if not self.animations or anim_idx >= len(self.animations):
            return 0.0
        anim = self.animations[anim_idx]
        tmax = 0.0
        for sm in anim.get("samplers", []):
            inp = self._read_accessor(sm["input"]).reshape(-1)
            if len(inp):
                tmax = max(tmax, float(inp[-1]))
        return tmax

    def evaluate_world_transforms(self, t_sec=0.0, anim_idx=0):
        n = len(self.nodes)
        t_list, r_list, s_list, fixed = [], [], [], []
        for nd in self.nodes:
            if "matrix" in nd:
                m = np.array(nd["matrix"], dtype=np.float32).reshape(4, 4).T
                fixed.append(m)
                t_list.append(None); r_list.append(None); s_list.append(None)
            else:
                fixed.append(None)
                t_list.append(np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32))
                r_list.append(np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32))
                s_list.append(np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32))

        if self.animations and 0 <= anim_idx < len(self.animations):
            anim = self.animations[anim_idx]
            dur = self.animation_duration(anim_idx)
            tt = (t_sec % dur) if dur > 1e-5 else 0.0
            samplers = anim.get("samplers", [])
            for ch in anim.get("channels", []):
                tgt = ch.get("target", {})
                ni = tgt.get("node")
                path = tgt.get("path")
                if ni is None or fixed[ni] is not None or path not in ("translation", "rotation", "scale"):
                    continue
                sm = samplers[ch["sampler"]]
                times = self._read_accessor(sm["input"]).reshape(-1)
                vals = self._read_accessor(sm["output"])
                if len(times) == 0:
                    continue
                if len(times) == 1 or tt <= times[0]:
                    v = vals[0]
                elif tt >= times[-1]:
                    v = vals[-1]
                else:
                    hi = int(np.searchsorted(times, tt, side="right"))
                    lo = max(0, hi - 1)
                    hi = min(len(times) - 1, hi)
                    u = float((tt - times[lo]) / max(times[hi] - times[lo], 1e-6))
                    if sm.get("interpolation") == "STEP":
                        v = vals[lo]
                    elif path == "rotation":
                        v = _slerp(vals[lo], vals[hi], u)
                    else:
                        v = vals[lo] * (1.0 - u) + vals[hi] * u
                if path == "translation":
                    t_list[ni] = v.astype(np.float32)
                elif path == "rotation":
                    r_list[ni] = v.astype(np.float32)
                elif path == "scale":
                    s_list[ni] = v.astype(np.float32)

        locals_m = [fixed[i] if fixed[i] is not None else _trs_to_mat4(t_list[i], r_list[i], s_list[i]) for i in range(n)]
        worlds = [None] * n

        def _world(i):
            if worlds[i] is not None:
                return worlds[i]
            p = self.parent_map.get(i)
            worlds[i] = locals_m[i] if p is None else (_world(p) @ locals_m[i])
            return worlds[i]

        for i in range(n):
            _world(i)
        return worlds

    def extract_primitives(self):
        """Returns list of mesh primitive dicts ready for GPU upload (static or skinned, opaque or glass)."""
        worlds0 = self.evaluate_world_transforms(0.0, 0)
        meshes = self.gltf.get("meshes", [])
        out = []
        for ni, nd in enumerate(self.nodes):
            if "mesh" not in nd:
                continue
            mesh_def = meshes[nd["mesh"]]
            skin_idx = nd.get("skin")
            for prim in mesh_def.get("primitives", []):
                if prim.get("mode", 4) != 4:
                    continue
                attrs = prim["attributes"]
                if "POSITION" not in attrs:
                    continue
                pos = self._read_accessor(attrs["POSITION"]).astype(np.float32)
                if "NORMAL" in attrs:
                    nrm = self._read_accessor(attrs["NORMAL"]).astype(np.float32)
                else:
                    nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pos), 1))
                if "TEXCOORD_0" in attrs:
                    uv = self._read_accessor(attrs["TEXCOORD_0"]).astype(np.float32)
                else:
                    uv = np.zeros((len(pos), 2), dtype=np.float32)
                is_skinned = (skin_idx is not None and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs)
                if is_skinned:
                    jnts = self._read_accessor(attrs["JOINTS_0"]).astype(np.float32)
                    wgts = self._read_accessor(attrs["WEIGHTS_0"]).astype(np.float32)
                    wsum = np.sum(wgts, axis=1, keepdims=True)
                    wgts = np.where(wsum > 1e-6, wgts / np.maximum(wsum, 1e-6), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
                else:
                    jnts = np.zeros((len(pos), 4), dtype=np.float32)
                    wgts = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (len(pos), 1))

                if "indices" in prim:
                    idx = self._read_accessor(prim["indices"]).reshape(-1).astype(np.int64)
                    pos, nrm, uv = pos[idx], nrm[idx], uv[idx]
                    jnts, wgts = jnts[idx], wgts[idx]

                col = (0.72, 0.72, 0.75)
                alpha = 1.0
                rough, metal = 0.50, 0.0
                emit_col = (0.0, 0.0, 0.0)
                transmission = 0.0
                ior = 1.45
                tex_albedo = tex_norm = tex_emit = tex_mr = None
                if "material" in prim and prim["material"] < len(self.materials):
                    mat = self.materials[prim["material"]]
                    pbr = mat.get("pbrMetallicRoughness", {})
                    bcf = pbr.get("baseColorFactor")
                    if bcf and len(bcf) >= 3:
                        col = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
                    if bcf and len(bcf) >= 4:
                        alpha = float(bcf[3])
                    rough = float(pbr.get("roughnessFactor", 0.50))
                    metal = float(pbr.get("metallicFactor", 0.0))
                    ef = mat.get("emissiveFactor")
                    if ef and len(ef) >= 3:
                        emit_col = (float(ef[0]) * 1.35, float(ef[1]) * 1.35, float(ef[2]) * 1.35)
                    ext = mat.get("extensions", {})
                    if "KHR_materials_transmission" in ext:
                        transmission = float(ext["KHR_materials_transmission"].get("transmissionFactor", 0.0))
                    if "KHR_materials_ior" in ext:
                        ior = float(ext["KHR_materials_ior"].get("ior", 1.45))
                    if mat.get("alphaMode") == "BLEND" and alpha < 0.94:
                        transmission = max(transmission, 1.0 - alpha)
                    tex_albedo = self._load_tex_pil(pbr.get("baseColorTexture"))
                    tex_norm = self._load_tex_pil(mat.get("normalTexture"))
                    tex_emit = self._load_tex_pil(mat.get("emissiveTexture"))
                    tex_mr = self._load_tex_pil(pbr.get("metallicRoughnessTexture"))

                out.append({
                    "node_idx": ni,
                    "skin_idx": skin_idx if is_skinned else None,
                    "is_skinned": is_skinned,
                    "is_glass": transmission > 0.05,
                    "transmission": transmission,
                    "ior": ior,
                    "alpha": alpha,
                    "pos": pos, "norm": nrm, "uv": uv, "joints": jnts, "weights": wgts,
                    "color": col, "rough": rough, "metal": metal, "emit_col": emit_col,
                    "tex_albedo": tex_albedo, "tex_norm": tex_norm, "tex_emit": tex_emit, "tex_mr": tex_mr,
                    "rest_world": self.yup_to_zup @ worlds0[ni],
                })
        return out

    def compute_bone_matrices(self, skin_idx, worlds, max_bones=128):
        sk = self.skins[skin_idx]
        joints = sk.get("joints", [])
        ibms = self.skin_ibms[skin_idx]
        mats = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], max_bones, axis=0)
        for bi, ji in enumerate(joints[:max_bones]):
            mats[bi] = worlds[ji] @ ibms[bi]
        return mats
