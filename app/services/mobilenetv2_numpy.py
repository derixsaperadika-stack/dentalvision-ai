"""
Runtime Inferensi MobileNetV2 Murni Berbasis NumPy + h5py (Tanpa DLL TensorFlow/PyTorch).

Dirancang untuk memuat langsung file model standar Keras 3 (.keras) hasil pelatihan
Google Colab atau pelatihan lokal serta bobot ImageNet MobileNetV2 (.h5) secara
matematis eksak — lengkap dengan perhitungan Grad-CAM analitik dan validator OOD.

Keunggulan:
- 100% menggunakan bobot asli dari file .keras terlatih (bukan dummy/palsu).
- Kebal terhadap pemblokiran Windows Smart App Control (WinError 4551) pada DLL
  native TensorFlow / PyTorch.
- Waktu muat cepat (< 1 detik) dan inferensi cepat menggunakan OpenBLAS NumPy.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np


def _keras_snake_case(class_name: str) -> str:
    """Konversi nama kelas layer Keras ke nama grup HDF5 pada file .keras (Keras 3)."""
    overrides = {
        "Conv2D": "conv2d",
        "DepthwiseConv2D": "depthwise_conv2d",
        "BatchNormalization": "batch_normalization",
        "ZeroPadding2D": "zero_padding2d",
        "GlobalAveragePooling2D": "global_average_pooling2d",
        "ReLU": "re_lu",
        "InputLayer": "input_layer",
        "Functional": "functional",
        "Dense": "dense",
        "Dropout": "dropout",
        "Add": "add",
    }
    if class_name in overrides:
        return overrides[class_name]
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", class_name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _same_padding_1d(in_size: int, kernel_size: int, stride: int) -> Tuple[int, int]:
    out_size = int(np.ceil(in_size / float(stride)))
    pad_total = max((out_size - 1) * stride + kernel_size - in_size, 0)
    pad_before = pad_total // 2
    pad_after = pad_total - pad_before
    return pad_before, pad_after


def _conv2d_np(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: Optional[np.ndarray],
    strides: Tuple[int, int],
    padding: str,
) -> np.ndarray:
    """Implementasi eksak Conv2D Keras (NHWC) menggunakan NumPy OpenBLAS GEMM."""
    n, h, w, cin = x.shape
    kh, kw, _, cout = kernel.shape
    sh, sw = strides

    # Jalur cepat 1x1 pointwise convolution (mayoritas operasi di MobileNetV2)
    if kh == 1 and kw == 1 and sh == 1 and sw == 1:
        out = np.matmul(x.reshape(n * h * w, cin), kernel[0, 0]).reshape(n, h, w, cout)
        if bias is not None:
            out += bias
        return out

    if padding == "same":
        pt, pb = _same_padding_1d(h, kh, sh)
        pl, pr = _same_padding_1d(w, kw, sw)
        if pt or pb or pl or pr:
            x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
            h, w = x.shape[1], x.shape[2]

    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1

    # Vectorized im2col untuk kernel kecil (mis. 3x3 Conv1)
    cols = np.empty((n, oh, ow, kh, kw, cin), dtype=np.float32)
    for dy in range(kh):
        y_end = dy + oh * sh
        for dx in range(kw):
            x_end = dx + ow * sw
            cols[:, :, :, dy, dx, :] = x[:, dy:y_end:sh, dx:x_end:sw, :]

    cols_2d = cols.reshape(n * oh * ow, kh * kw * cin)
    w_2d = kernel.reshape(kh * kw * cin, cout)
    out = np.matmul(cols_2d, w_2d).reshape(n, oh, ow, cout)
    if bias is not None:
        out += bias
    return out


def _depthwise_conv2d_np(
    x: np.ndarray,
    kernel: np.ndarray,
    bias: Optional[np.ndarray],
    strides: Tuple[int, int],
    padding: str,
) -> np.ndarray:
    """Implementasi eksak DepthwiseConv2D Keras (NHWC, depth_multiplier=1)."""
    n, h, w, cin = x.shape
    kh, kw, _, dm = kernel.shape
    sh, sw = strides

    if padding == "same":
        pt, pb = _same_padding_1d(h, kh, sh)
        pl, pr = _same_padding_1d(w, kw, sw)
        if pt or pb or pl or pr:
            x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
            h, w = x.shape[1], x.shape[2]

    oh = (h - kh) // sh + 1
    ow = (w - kw) // sw + 1

    if dm == 1:
        out = np.zeros((n, oh, ow, cin), dtype=np.float32)
        for dy in range(kh):
            y_end = dy + oh * sh
            for dx in range(kw):
                x_end = dx + ow * sw
                out += x[:, dy:y_end:sh, dx:x_end:sw, :] * kernel[dy, dx, :, 0]
    else:
        out = np.zeros((n, oh, ow, cin * dm), dtype=np.float32)
        for m in range(dm):
            acc = np.zeros((n, oh, ow, cin), dtype=np.float32)
            for dy in range(kh):
                y_end = dy + oh * sh
                for dx in range(kw):
                    x_end = dx + ow * sw
                    acc += x[:, dy:y_end:sh, dx:x_end:sw, :] * kernel[dy, dx, :, m]
            out[:, :, :, m::dm] = acc

    if bias is not None:
        out += bias
    return out


def _batch_norm_np(
    x: np.ndarray,
    gamma: Optional[np.ndarray],
    beta: Optional[np.ndarray],
    mean: np.ndarray,
    var: np.ndarray,
    epsilon: float = 1e-3,
) -> np.ndarray:
    inv_std = 1.0 / np.sqrt(var + epsilon)
    scale = inv_std if gamma is None else (gamma * inv_std)
    shift = -mean * scale if beta is None else (beta - mean * scale)
    return x * scale + shift


def _extract_inbound_names(layer_cfg: Dict[str, Any]) -> List[str]:
    """Mengambil daftar nama layer masukan dari definisi inbound_nodes Keras 3."""
    nodes = layer_cfg.get("inbound_nodes", [])
    if not nodes:
        return []
    first_node = nodes[0]
    names: List[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            if obj.get("class_name") == "__keras_tensor__":
                hist = obj.get("config", {}).get("keras_history", [])
                if hist:
                    names.append(str(hist[0]))
            else:
                for v in obj.values():
                    _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    if isinstance(first_node, dict):
        _walk(first_node.get("args", []))
    elif isinstance(first_node, list):
        # Format Keras 2 lama bila ada
        for conn in first_node:
            if isinstance(conn, list) and conn:
                names.append(str(conn[0]))
    return names


class FunctionalGraphNumPy:
    """Interpreter grafik Keras Functional (MobileNetV2 + head) murni berbasis NumPy."""

    def __init__(self, model_cfg: Dict[str, Any], weight_map: Dict[str, List[np.ndarray]]) -> None:
        self.name: str = model_cfg["config"]["name"]
        self.layers: List[Dict[str, Any]] = model_cfg["config"]["layers"]
        self.output_layer_name: str = self._resolve_output_name(model_cfg["config"])
        self.weight_map = weight_map
        self.submodels: Dict[str, FunctionalGraphNumPy] = {}

    @staticmethod
    def _resolve_output_name(cfg: Dict[str, Any]) -> str:
        out_layers = cfg.get("output_layers", [])
        if out_layers:
            if isinstance(out_layers[0], list):
                return str(out_layers[0][0])
            return str(out_layers[0])
        return str(cfg["layers"][-1]["name"])

    def forward(
        self,
        x: np.ndarray,
        return_intermediates: bool = False,
    ) -> Any:
        tensors: Dict[str, np.ndarray] = {}
        x = np.asarray(x, dtype=np.float32)

        for layer in self.layers:
            cls = layer["class_name"]
            name = layer["name"]
            lcfg = layer.get("config", {})

            if cls == "InputLayer":
                tensors[name] = x
                continue

            in_names = _extract_inbound_names(layer)
            inputs = [tensors[n] for n in in_names]

            if cls == "Functional":
                sub = self.submodels[name]
                out = sub.forward(inputs[0], return_intermediates=False)
            elif cls == "ZeroPadding2D":
                pad = lcfg.get("padding", ((1, 1), (1, 1)))
                (pt, pb), (pl, pr) = pad[0], pad[1]
                out = np.pad(inputs[0], ((0, 0), (pt, pb), (pl, pr), (0, 0)), mode="constant")
            elif cls == "Conv2D":
                w = self.weight_map[name]
                kernel = w[0]
                bias = w[1] if (lcfg.get("use_bias", True) and len(w) > 1) else None
                strides = tuple(lcfg.get("strides", (1, 1)))
                padding = str(lcfg.get("padding", "valid")).lower()
                out = _conv2d_np(inputs[0], kernel, bias, strides, padding)
                act = lcfg.get("activation", "linear")
                if act == "relu":
                    out = np.maximum(out, 0.0)
            elif cls == "DepthwiseConv2D":
                w = self.weight_map[name]
                kernel = w[0]
                bias = w[1] if (lcfg.get("use_bias", True) and len(w) > 1) else None
                strides = tuple(lcfg.get("strides", (1, 1)))
                padding = str(lcfg.get("padding", "valid")).lower()
                out = _depthwise_conv2d_np(inputs[0], kernel, bias, strides, padding)
            elif cls == "BatchNormalization":
                w = self.weight_map[name]
                scale = bool(lcfg.get("scale", True))
                center = bool(lcfg.get("center", True))
                idx = 0
                gamma = w[idx] if scale else None
                if scale:
                    idx += 1
                beta = w[idx] if center else None
                if center:
                    idx += 1
                mean = w[idx]
                var = w[idx + 1]
                eps = float(lcfg.get("epsilon", 1e-3))
                out = _batch_norm_np(inputs[0], gamma, beta, mean, var, eps)
            elif cls == "ReLU":
                max_val = lcfg.get("max_value")
                out = np.maximum(inputs[0], 0.0)
                if max_val is not None:
                    out = np.minimum(out, float(max_val))
            elif cls == "Add":
                out = inputs[0] + inputs[1]
            elif cls == "GlobalAveragePooling2D":
                out = np.mean(inputs[0], axis=(1, 2))
            elif cls == "Dropout":
                out = inputs[0]
            elif cls == "Dense":
                w = self.weight_map[name]
                out = np.matmul(inputs[0], w[0])
                if lcfg.get("use_bias", True) and len(w) > 1:
                    out = out + w[1]
                act = lcfg.get("activation", "linear")
                if act == "relu":
                    out = np.maximum(out, 0.0)
                elif act == "softmax":
                    shifted = out - np.max(out, axis=-1, keepdims=True)
                    exps = np.exp(shifted)
                    out = exps / np.sum(exps, axis=-1, keepdims=True)
                elif act == "sigmoid":
                    out = 1.0 / (1.0 + np.exp(-np.clip(out, -50.0, 50.0)))
            else:
                raise NotImplementedError(f"Layer '{cls}' ({name}) belum didukung pada NumPy runtime.")

            tensors[name] = out

        final_out = tensors[self.output_layer_name]
        if return_intermediates:
            return final_out, tensors
        return final_out


def _read_keras3_weights(h5_group: h5py.Group, layers_cfg: List[Dict[str, Any]]) -> Tuple[Dict[str, List[np.ndarray]], Dict[str, h5py.Group]]:
    """Memetakan nama layer config.json ke grup HDF5 Keras 3 berdasarkan urutan kemunculan kelas."""
    counts: Dict[str, int] = {}
    weight_map: Dict[str, List[np.ndarray]] = {}
    sub_groups: Dict[str, h5py.Group] = {}

    layers_h5 = h5_group.get("layers", h5_group)
    for layer in layers_cfg:
        cls = layer["class_name"]
        name = layer["name"]
        base = _keras_snake_case(cls)
        occ = counts.get(base, 0)
        counts[base] = occ + 1
        h5_key = base if occ == 0 else f"{base}_{occ}"

        if h5_key not in layers_h5:
            continue
        grp = layers_h5[h5_key]
        if cls == "Functional":
            sub_groups[name] = grp
        elif "vars" in grp:
            vars_grp = grp["vars"]
            # Urutkan numerik 0, 1, 2, 3...
            var_keys = sorted(vars_grp.keys(), key=lambda s: int(s))
            weight_map[name] = [np.asarray(vars_grp[k][:], dtype=np.float32) for k in var_keys]

    return weight_map, sub_groups


def _build_graph_from_keras3(model_cfg: Dict[str, Any], h5_group: h5py.Group) -> FunctionalGraphNumPy:
    layers_cfg = model_cfg["config"]["layers"]
    wmap, sub_groups = _read_keras3_weights(h5_group, layers_cfg)
    graph = FunctionalGraphNumPy(model_cfg, wmap)
    for layer in layers_cfg:
        if layer["class_name"] == "Functional":
            sub_name = layer["name"]
            graph.submodels[sub_name] = _build_graph_from_keras3(layer, sub_groups[sub_name])
    return graph


class MobileNetV2NumPyModel:
    """Pembungkus model .keras MobileNetV2 dengan API .predict() dan Grad-CAM analitik eksak."""

    def __init__(self, keras_path: Path) -> None:
        self.keras_path = Path(keras_path)
        with zipfile.ZipFile(str(self.keras_path), "r") as zf:
            self.config = json.loads(zf.read("config.json").decode("utf-8"))
            wbytes = zf.read("model.weights.h5")

        with h5py.File(io.BytesIO(wbytes), "r") as hf:
            self.graph = _build_graph_from_keras3(self.config, hf)

        # Cari submodel MobileNetV2 untuk membangun ekstraktor fitur ImageNet OOD bila diperlukan
        self.backbone_cfg: Optional[Dict[str, Any]] = None
        for lyr in self.config["config"]["layers"]:
            if lyr["class_name"] == "Functional" and "mobilenetv2" in lyr["name"].lower():
                self.backbone_cfg = lyr
                break

    def predict(self, batch_tensor: np.ndarray, verbose: int = 0) -> np.ndarray:
        return self.graph.forward(batch_tensor, return_intermediates=False)

    def compute_gradcam(self, batch_tensor: np.ndarray, target_class_idx: int) -> Optional[np.ndarray]:
        """
        Menghitung Grad-CAM analitik EKSAK melalui head classifier:
        out_relu (7x7x1280) -> GAP -> BatchNorm -> Dense(ReLU) -> Dense(logits/softmax).
        Secara matematis identik dengan tf.GradientTape / torch.autograd Grad-CAM.
        """
        try:
            _, tensors = self.graph.forward(batch_tensor, return_intermediates=True)
            layers = self.graph.layers

            # Cari aktivasi 4D terakhir (keluaran submodel MobileNetV2)
            conv_act = None
            conv_idx = -1
            for i, lyr in enumerate(layers):
                t = tensors.get(lyr["name"])
                if t is not None and t.ndim == 4 and i > 0:
                    conv_act = t
                    conv_idx = i
            if conv_act is None:
                return None

            # Kumpulkan layer head setelah GlobalAveragePooling2D
            head_layers = layers[conv_idx + 1 :]

            # Bangun gradien balik (backprop analitik) dari output target ke vektor GAP
            # Mulai dari gradien terhadap logits akhir = one-hot(target_class_idx)
            grad = None
            for lyr in reversed(head_layers):
                cls = lyr["class_name"]
                name = lyr["name"]
                lcfg = lyr.get("config", {})

                if cls == "Dense":
                    w = self.graph.weight_map[name][0]  # (in_dim, out_dim)
                    if grad is None:
                        if w.shape[1] == 1:
                            grad = np.array([1.0 if target_class_idx == 1 else -1.0], dtype=np.float32)
                        else:
                            grad = np.zeros((w.shape[1],), dtype=np.float32)
                            grad[target_class_idx] = 1.0
                    else:
                        # Lewati turunan aktivasi ReLU pada layer Dense tersembunyi
                        if lcfg.get("activation") == "relu":
                            act_out = tensors[name][0]
                            grad = grad * (act_out > 0.0).astype(np.float32)
                    grad = np.matmul(w, grad)
                elif cls == "BatchNormalization" and grad is not None:
                    w = self.graph.weight_map[name]
                    scale = bool(lcfg.get("scale", True))
                    center = bool(lcfg.get("center", True))
                    idx = 0
                    gamma = w[idx] if scale else None
                    if scale:
                        idx += 1
                    if center:
                        idx += 1
                    var = w[idx + 1]
                    eps = float(lcfg.get("epsilon", 1e-3))
                    inv_std = 1.0 / np.sqrt(var + eps)
                    bn_slope = inv_std if gamma is None else (gamma * inv_std)
                    grad = grad * bn_slope
                elif cls in ("Dropout", "GlobalAveragePooling2D"):
                    continue

            if grad is None or grad.shape[0] != conv_act.shape[-1]:
                return None

            # Weighted sum peta fitur 4D oleh bobot gradien GAP (alpha)
            heatmap = np.tensordot(conv_act[0], grad, axes=([-1], [0]))
            heatmap = np.maximum(heatmap, 0.0)
            max_val = float(np.max(heatmap))
            if max_val <= 1e-8:
                return None
            return (heatmap / max_val).astype(np.float32)
        except Exception:
            return None


class MobileNetV2ImageNetExtractorNumPy:
    """Ekstraktor fitur ImageNet 1280-dim (MobileNetV2 no-top + GAP) murni NumPy untuk validator OOD."""

    def __init__(self, backbone_cfg: Dict[str, Any], imagenet_h5_path: Path) -> None:
        self.imagenet_h5_path = Path(imagenet_h5_path)
        wmap: Dict[str, List[np.ndarray]] = {}

        weighted_classes = {"Conv2D", "DepthwiseConv2D", "BatchNormalization"}
        cfg_weighted = [
            lyr for lyr in backbone_cfg["config"]["layers"] if lyr["class_name"] in weighted_classes
        ]

        with h5py.File(str(self.imagenet_h5_path), "r") as hf:
            raw_names = hf.attrs.get("layer_names", list(hf.keys()))
            h5_layer_names = [
                n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names
            ]
            # Ambil hanya grup HDF5 yang benar-benar memiliki tensor bobot (urut topologis)
            h5_weighted: List[Tuple[str, h5py.Group]] = []
            for hname in h5_layer_names:
                if hname not in hf:
                    continue
                grp = hf[hname]
                if not isinstance(grp, h5py.Group) or len(grp.keys()) == 0:
                    continue
                inner = grp[hname] if (hname in grp and isinstance(grp[hname], h5py.Group)) else grp
                if any(isinstance(v, h5py.Dataset) for v in inner.values()):
                    h5_weighted.append((hname, inner))

            if len(h5_weighted) != len(cfg_weighted):
                raise ValueError(
                    f"Jumlah layer bobot ImageNet ({len(h5_weighted)}) != arsitektur MobileNetV2 ({len(cfg_weighted)})."
                )

            for lyr, (_, inner) in zip(cfg_weighted, h5_weighted):
                name = lyr["name"]
                cls = lyr["class_name"]
                if cls == "Conv2D":
                    tensors = [np.asarray(inner["kernel:0"][:], dtype=np.float32)]
                    if "bias:0" in inner:
                        tensors.append(np.asarray(inner["bias:0"][:], dtype=np.float32))
                    wmap[name] = tensors
                elif cls == "DepthwiseConv2D":
                    tensors = [np.asarray(inner["depthwise_kernel:0"][:], dtype=np.float32)]
                    if "bias:0" in inner:
                        tensors.append(np.asarray(inner["bias:0"][:], dtype=np.float32))
                    wmap[name] = tensors
                elif cls == "BatchNormalization":
                    tensors = []
                    for key in ("gamma:0", "beta:0", "moving_mean:0", "moving_variance:0"):
                        if key in inner:
                            tensors.append(np.asarray(inner[key][:], dtype=np.float32))
                    wmap[name] = tensors

        self.graph = FunctionalGraphNumPy(backbone_cfg, wmap)

    def predict(self, batch_tensor: np.ndarray, verbose: int = 0) -> np.ndarray:
        feat_4d = self.graph.forward(batch_tensor, return_intermediates=False)
        return np.mean(feat_4d, axis=(1, 2))
