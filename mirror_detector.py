import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional,Any,Dict
import cv2
import numpy as np
import logging
from pprint import pprint

from utils import load_config


logging.basicConfig(
    level=logging.INFO,
    filename="logs/app.log",   # 这里改成你想要的路径
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

LOGGER = logging.getLogger(__name__)

@dataclass()
class SystemConfig:
    """集中管理所有处理参数与路径的配置对象。"""
    path: Dict[str, Any]
    template: Dict[str, Any]
    rotation: Dict[str, Any]
    band: Dict[str, Any]
    reference: Dict[str, Any]
    residual: Dict[str, Any]
    area: Dict[str, Any]



# SCRATCH_COLOR_MAP: dict[str, tuple[int, int, int]] = {
#         "h1": (0, 140, 255),  # 橙色
#         "h2": (0, 140, 255),
#         "h3": (0, 140, 255),
#         "default": (0, 140, 255),
#     }

# PIT_COLOR_MAP: dict[str, tuple[int, int, int]] = {
#     "m1": (0, 200, 0),  # 绿色
#     "m2": (0, 200, 0),
#     "m3": (0, 200, 0),
#     "default": (0, 200, 0),
# }

# EDGE_SHORT_COLOR: tuple[int, int, int] = (255, 0, 255)  # 紫色，用于贴边短缺陷

# # 可通过修改该集合控制最终展示的缺陷类型；置为 None 表示全部展示。
# DISPLAY_DEFECT_TYPES: Optional[set[str]] = None

# @dataclass()
# class DefectComponent:
#     """记录单个缺陷的连通域信息。"""

#     label: int
#     area: int
#     bbox: tuple[int, int, int, int]


# @dataclass(frozen=True)
# class ImageKey:
#     """归一化镜面名称，便于查找文件与 rect.json 中的记录。"""

#     original: str
#     resolved_name: str
#     base_name: str
#     normalized_tag: str

#     @property
#     def stem(self) -> str:
#         return Path(self.resolved_name).stem

#     @classmethod
#     def from_input(cls, img_tag: str) -> "ImageKey":
#         if not img_tag:
#             raise ValueError("镜面名称不能为空。")
#         tag_path = Path(img_tag)
#         resolved_name = tag_path.name
#         if Path(resolved_name).suffix == "":
#             resolved_name = f"{resolved_name}.png"
#         stem = Path(resolved_name).stem
#         normalized_stem = stem.upper()
#         if "_" not in normalized_stem:
#             raise ValueError(f"镜面名称格式错误，缺少下划线: {img_tag}")
#         base_name = normalized_stem.split("_", 1)[0]
#         ext = Path(resolved_name).suffix.lower() or ".png"
#         normalized_tag = f"{normalized_stem}{ext}".lower()
#         return cls(
#             original=img_tag,
#             resolved_name=resolved_name,
#             base_name=base_name,
#             normalized_tag=normalized_tag,
#         )


# @dataclass
# class DetectionResult:
#     """封装最终输出，便于主流程与调用者使用。"""

#     components: list[DefectComponent]
#     component_tags: dict[int, list[str]]
#     black_result: np.ndarray
#     color_result: np.ndarray
#     rotated: bool


class MirrorDetector:
    """镜面缺陷检测器类，封装了所有检测逻辑。"""
    def __init__(self, config_path):
        self.config_path = config_path
        self.config = self._load_config()

    def _load_config(self) -> SystemConfig:
        """加载配置文件"""
        try:
            LOGGER.debug(f"self.config_path 类型: {type(self.config_path)}")
            config = SystemConfig(**load_config(self.config_path))
            # 初始化输出目录
            # self._create_dir(config.output["log_path"])
            # self._create_dir(config.output["save_root"])
            LOGGER.info(f"配置文件加载成功: {self.config_path}")
            return config
        except Exception as e:
            LOGGER.error(f"配置文件加载失败: {e}")
            raise RuntimeError("配置初始化失败") from e


    # def _create_dir(self, dir_path: str) -> bool:
    #     """创建目录（容错处理）"""
    #     try:
    #         os.makedirs(dir_path, exist_ok=True)
    #         LOGGER.info(f"目录已创建/存在: {dir_path}")
    #         return True
    #     except Exception as e:
    #         LOGGER.error(f"目录创建失败: {dir_path} - {e}")
    #         return False
    # def classify_defect_component(self, component: DefectComponent) -> str:
    #     """
    #     根据缺陷连通域的外接矩形尺寸对缺陷进行分类。

    #     规则：
    #       1. 长宽比 >= 4:1 视为划痕 (h*)；否则视为麻点 (m*)。
    #       2. 划痕细分：
    #          - h1: 长度 > 200 且宽度 > 20
    #          - h2: 50 < 长度 <= 200 且 5 < 宽度 <= 20
    #          - h3: 长度 <= 20 且 宽度 <= 5
    #       3. 麻点细分（以长边为长度）：
    #          - m1: 长度 >= 20
    #          - m2: 5 < 长度 < 20
    #          - m3: 长度 <= 5
    #     """
    #     _, _, width, height = component.bbox
    #     length_px = max(width, height)
    #     thickness_px = min(width, height)
    #     aspect_ratio = length_px / max(thickness_px, 1)

    #     length_um = length_px * self.config.pixel_size_um
    #     thickness_um = thickness_px * self.config.pixel_size_um

    #     if aspect_ratio >= 4.0:
    #         if length_um > 200 and thickness_um > 20:
    #             return "h1"
    #         if 50 < length_um <= 200 and 5 < thickness_um <= 20:
    #             return "h2"
    #         if length_um <= 20 and thickness_um <= 5:
    #             return "h3"
    #         return "h_other"

    #     if length_um >= 20:
    #         return "m1"
    #     if 5 < length_um < 20:
    #         return "m2"
    #     if length_um <= 5:
    #         return "m3"
    #     return "m_other"

    # def get_defect_draw_color(self, defect_type: str) -> tuple[int, int, int]:
    #     """根据缺陷类型获取绘制颜色。"""
    #     if defect_type.startswith("h"):
    #         return self.SCRATCH_COLOR_MAP.get(defect_type, self.SCRATCH_COLOR_MAP["default"])
    #     if defect_type.startswith("m"):
    #         return self.PIT_COLOR_MAP.get(defect_type, self.PIT_COLOR_MAP["default"])
    #     return (0, 200, 200)

    # def get_component_tags(self, component: DefectComponent, image_shape: tuple[int, int, int]) -> list[str]:
    #     """
    #     为缺陷组件生成标签列表。

    #     默认包含基础类型（划痕 / 麻点），若满足贴边条件则附加 e_s / e_l。
    #     """
    #     base_type = self.classify_defect_component(component)
    #     tags: list[str] = [base_type]

    #     h_img, w_img = image_shape[:2]
    #     x, y, w, h = component.bbox

    #     margin_left = x
    #     margin_top = y
    #     margin_right = w_img - (x + w)
    #     margin_bottom = h_img - (y + h)
    #     min_margin = min(margin_left, margin_top, margin_right, margin_bottom)

    #     if min_margin < self.config.edge_exclusion_distance:
    #         length_pixels = max(w, h)
    #         length_um = length_pixels * self.config.pixel_size_um
    #         edge_tag = "e_s" if length_um < self.config.edge_length_threshold_um else "e_l"
    #         tags.append(edge_tag)

    #     return tags

    # def filter_defects_by_types(
    #         self,
    #         mask: np.ndarray,
    #         components: list[DefectComponent],
    #         labels: np.ndarray,
    #         image_shape: tuple[int, int, int],
    # ) -> tuple[np.ndarray, list[DefectComponent], dict[int, list[str]]]:
    #     """
    #     根据配置筛选缺陷，并为每个缺陷附加标签。

    #     当 DISPLAY_DEFECT_TYPES 或 config.display_defect_types 指定时，仅保留匹配类型的缺陷。
    #     """
    #     enabled_types: Optional[set[str]] = None
    #     if self.DISPLAY_DEFECT_TYPES is not None:
    #         enabled_types = self.DISPLAY_DEFECT_TYPES
    #     elif self.config.display_defect_types is not None:
    #         enabled_types = set(self.config.display_defect_types)

    #     filtered_mask = mask.copy()
    #     filtered_components: list[DefectComponent] = []
    #     component_tags: dict[int, list[str]] = {}

    #     for component in components:
    #         tags = self.get_component_tags(component, image_shape)

    #         keep = True
    #         if enabled_types is not None:
    #             allow_hit = any(tag in enabled_types for tag in tags)
    #             forbidden_hit = any(tag not in enabled_types for tag in tags if tag.startswith("e_"))
    #             if not allow_hit or forbidden_hit:
    #                 keep = False

    #         if keep:
    #             filtered_components.append(component)
    #             component_tags[component.label] = tags
    #         else:
    #             filtered_mask[labels == component.label] = 0

    #     return filtered_mask, filtered_components, component_tags

    # def show_window(self, name: str, image: np.ndarray, scale: float | None = None) -> None:
    #     """
    #     按照配置的缩放比例显示图像，便于在高分辨率图像上查看细节。
    #     """
    #     if image is None:
    #         return
    #     scale = self.config.display_scale if scale is None else scale
    #     if scale <= 0:
    #         raise ValueError("显示缩放比例必须大于 0。")
    #     display = image
    #     if scale != 1.0:
    #         display = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    #     cv2.imshow(name, display)

    # def get_reflector_img(self, image_key: ImageKey) -> tuple[np.ndarray, np.ndarray]:
    #     """根据 rect.json 中的坐标，裁剪对应镜面的彩色与黑白图像。"""
    #     rect_json_path = self.config.rect_json
    #     if rect_json_path is None or not rect_json_path.exists():
    #         raise FileNotFoundError(f"未找到镜面坐标文件: {rect_json_path}")

    #     with rect_json_path.open("r", encoding="utf-8") as f:
    #         rect_data = json.load(f)

    #     entries = rect_data.get(image_key.base_name)
    #     if not entries:
    #         raise KeyError(f"rect.json 中未找到 {image_key.base_name} 的记录。")

    #     entry = next(
    #         (item for item in entries if item.get("img_name", "").lower() == image_key.normalized_tag),
    #         None,
    #     )
    #     if entry is None:
    #         available = ", ".join(item.get("img_name", "?") for item in entries)
    #         raise KeyError(f"未找到 {image_key.original} 对应坐标，可用镜面: {available}")

    #     bbox = entry.get("bbox")
    #     if not bbox or len(bbox) != 4:
    #         raise ValueError(f"{image_key.original} 的 bbox 数据异常: {bbox}")

    #     data_dir = self.config.data_dir
    #     if data_dir is None:
    #         raise ValueError("数据目录未设置")

    #     color_paths = [
    #         data_dir / f"{image_key.base_name}.png",
    #         data_dir / f"{image_key.base_name}.PNG",
    #     ]
    #     black_paths = [
    #         data_dir / f"{image_key.base_name}.tiff",
    #         data_dir / f"{image_key.base_name}.tif",
    #         data_dir / f"{image_key.base_name}.TIFF",
    #         data_dir / f"{image_key.base_name}.TIF",
    #     ]

    #     color_image = next((cv2.imread(str(path), cv2.IMREAD_COLOR) for path in color_paths if path.exists()), None)
    #     black_image = next((cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in black_paths if path.exists()), None)

    #     if color_image is None or black_image is None:
    #         missing = []
    #         if color_image is None:
    #             missing.append("彩色图")
    #         if black_image is None:
    #             missing.append("黑白图")
    #         raise FileNotFoundError(f"无法读取 {image_key.base_name} 对应的 {'、'.join(missing)}。")

    #     if black_image.dtype != np.uint8:
    #         black_norm = np.zeros_like(black_image)
    #         cv2.normalize(black_image, black_norm, 0, 255, cv2.NORM_MINMAX)
    #         black_image = black_norm.astype(np.uint8)

    #     if black_image.ndim == 2:
    #         black_image = cv2.cvtColor(black_image, cv2.COLOR_GRAY2BGR)
    #     elif black_image.ndim == 3 and black_image.shape[2] == 1:
    #         black_image = cv2.cvtColor(black_image, cv2.COLOR_GRAY2BGR)

    #     h, w = color_image.shape[:2]
    #     x1, y1, x2, y2 = [int(v) for v in bbox]
    #     x1 = max(0, min(x1, w - 1))
    #     y1 = max(0, min(y1, h - 1))
    #     x2 = max(0, min(x2, w))
    #     y2 = max(0, min(y2, h))
    #     if x2 <= x1 or y2 <= y1:
    #         raise ValueError(f"bbox 越界或无效: {(x1, y1, x2, y2)}")

    #     color_crop = color_image[y1:y2, x1:x2].copy()
    #     black_crop = black_image[y1:y2, x1:x2].copy()
    #     if color_crop.size == 0 or black_crop.size == 0:
    #         raise ValueError("裁剪结果为空，请检查坐标。")

    #     return color_crop, black_crop

    # def rotate_if_white_line_at_bottom(self, image: np.ndarray) -> tuple[np.ndarray, bool]:
    #     """
    #     检测图像底部是否有一条明显的白色水平线，如果有则将图像旋转180度。

    #     在一些图像中，可能存在一条白色的水平线位于图像底部，这可能会影响后续的分析过程。
    #     该函数通过检测图像下半部分的白色像素比例来判断是否存在这样的线段，
    #     如果存在且比上半部分更明显，则将图像旋转180度。

    #     Args:
    #         image: 输入的BGR彩色图像

    #     Returns:
    #         tuple[np.ndarray, bool]: 返回一个元组，包含(可能旋转后的图像, 是否进行了旋转的标志)

    #     Raises:
    #         ValueError: 当输入图像为None或模糊核大小为偶数时抛出异常
    #     """
    #     if image is None:
    #         raise ValueError("Input image is None.")

    #     if self.config.rotation_blur_kernel % 2 == 0:
    #         raise ValueError("blur_kernel must be odd to satisfy GaussianBlur requirements.")

    #     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    #     blurred = cv2.GaussianBlur(gray, (self.config.rotation_blur_kernel, self.config.rotation_blur_kernel), 0)
    #     _, binary = cv2.threshold(blurred, self.config.rotation_threshold, 255, cv2.THRESH_BINARY)

    #     white_counts = np.count_nonzero(binary == 255, axis=1)
    #     height, width = binary.shape
    #     half = height // 2

    #     bottom_max = np.max(white_counts[half:]) if half < height else 0
    #     top_max = np.max(white_counts[:half]) if half > 0 else 0
    #     bottom_ratio = bottom_max / max(width, 1)

    #     if bottom_ratio >= self.config.rotation_min_line_ratio and bottom_max > top_max:
    #         return cv2.rotate(image, cv2.ROTATE_180), True

    #     return image, False

    # def suppress_border_ring(self, binary: np.ndarray, clearance: int | tuple[int, int, int, int]) -> np.ndarray:
    #     """移除触碰边界的环状亮结构，支持为上下左右提供独立的边缘容差。"""
    #     if binary is None or binary.ndim != 2:
    #         raise ValueError("suppress_border_ring expects a 2D binary image.")

    #     if isinstance(clearance, int):
    #         top_clearance = bottom_clearance = left_clearance = right_clearance = clearance
    #     else:
    #         if len(clearance) != 4:
    #             raise ValueError(
    #                 "suppress_border_ring expects clearance as an int or a four-element tuple "
    #                 "ordered as (top, bottom, left, right)."
    #             )
    #         top_clearance, bottom_clearance, left_clearance, right_clearance = (int(v) for v in clearance)

    #     cleaned = binary.copy()
    #     h, w = cleaned.shape
    #     contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    #     for cnt in contours:
    #         x, y, cw, ch = cv2.boundingRect(cnt)
    #         touches_left = x <= left_clearance
    #         touches_top = y <= top_clearance
    #         touches_right = x + cw >= w - right_clearance
    #         touches_bottom = y + ch >= h - bottom_clearance

    #         if touches_left or touches_top or touches_right or touches_bottom:
    #             # 如果触碰到边界，则填充为0，即代表黑色
    #             cv2.drawContours(cleaned, [cnt], -1, 0, thickness=cv2.FILLED)

    #     return cleaned

    # def _extract_reference_band_from_binary(self, binary: np.ndarray) -> np.ndarray:
    #     """从参考样本中提取固定白带区域。"""
    #     h, w = binary.shape
    #     row_counts = np.count_nonzero(binary == 255, axis=1)
    #     row_ratios = row_counts / max(w, 1)

    #     if self.config.ref_smooth_window > 1:
    #         kernel = np.ones(self.config.ref_smooth_window, dtype=np.float32) / self.config.ref_smooth_window
    #         row_ratios = np.convolve(row_ratios, kernel, mode="same")

    #     search_limit = min(int(h * self.config.ref_top_ratio), h)
    #     candidate_rows = row_ratios[:search_limit] >= self.config.ref_row_ratio_threshold

    #     mask = np.zeros_like(binary, dtype=np.uint8)
    #     start = None
    #     for i in range(search_limit):
    #         if candidate_rows[i]:
    #             if start is None:
    #                 start = i
    #         elif start is not None:
    #             end = i
    #             height = end - start
    #             if self.config.ref_min_band_height <= height <= self.config.ref_max_band_height:
    #                 mask[start:end, :] = 255
    #             start = None
    #     if start is not None:
    #         end = search_limit
    #         height = end - start
    #         if self.config.ref_min_band_height <= height <= self.config.ref_max_band_height:
    #             mask[start:end, :] = 255

    #     if not np.any(mask):
    #         return mask

    #     dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.config.ref_mask_dilate_size)
    #     mask = cv2.dilate(mask, dilate_kernel, iterations=1)
    #     return mask

    # def compute_reference_band_mask(self) -> Optional[np.ndarray]:
    #     """利用无脏污样本生成固定白带的掩模。"""
    #     accumulated_mask = None
    #     used_images = 0
    #     for path in self.config.reference_paths():
    #         img = cv2.imread(path)
    #         if img is None:
    #             print(f"[WARN] 无法加载参考图片: {path}")
    #             continue

    #         img, _ = self.rotate_if_white_line_at_bottom(img)
    #         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #         _, binary = cv2.threshold(gray, self.config.binary_threshold, 255, cv2.THRESH_BINARY)
    #         binary_no_ring = self.suppress_border_ring(binary, self.config.border_clearance)

    #         candidate_mask = self._extract_reference_band_from_binary(binary_no_ring)
    #         if not np.any(candidate_mask):
    #             continue

    #         if accumulated_mask is None:
    #             accumulated_mask = candidate_mask
    #         else:
    #             accumulated_mask = cv2.bitwise_or(accumulated_mask, candidate_mask)
    #         used_images += 1
    #         print(f"[INFO] 参考图片 {path} 贡献了固定白带掩模。")

    #     if accumulated_mask is not None:
    #         print(f"[INFO] 成功生成参考白带掩模，使用 {used_images} 张参考图片。")
    #     else:
    #         print("[WARN] 未能生成参考白带掩模，将仅使用动态白带检测。")
    #     return accumulated_mask

    # def apply_reference_band_mask(self, binary: np.ndarray, mask: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    #     """利用参考白带掩模剔除固定位置的区域。"""
    #     if mask is None:
    #         return binary.copy(), np.zeros_like(binary)

    #     ref_mask = mask
    #     if ref_mask.shape != binary.shape:
    #         ref_mask = cv2.resize(ref_mask, (binary.shape[1], binary.shape[0]), interpolation=cv2.INTER_NEAREST)

    #     ref_mask = ref_mask.astype(np.uint8)
    #     removed = cv2.bitwise_and(binary, ref_mask)
    #     remaining = cv2.bitwise_and(binary, cv2.bitwise_not(ref_mask))
    #     return remaining, removed

    # def suppress_residual_horizontal_rows(self, binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    #     """补充剔除仍残留的薄型横向白带。
    #        对动态抑制后仍残留的薄型横向结构再做行比例判定，生成补充掩模，进一步压制假阳性。
    #     """
    #     if binary is None or binary.ndim != 2:
    #         raise ValueError("suppress_residual_horizontal_rows expects a 2D binary image.")

    #     h, w = binary.shape
    #     search_limit = min(int(h * self.config.residual_search_ratio), h)
    #     row_counts = np.count_nonzero(binary[:search_limit] == 255, axis=1)
    #     row_ratios = row_counts / max(w, 1)

    #     if self.config.residual_smooth_window > 1:
    #         kernel = np.ones(self.config.residual_smooth_window, dtype=np.float32) / self.config.residual_smooth_window
    #         row_ratios = np.convolve(row_ratios, kernel, mode="same")

    #     candidate_rows = row_ratios >= self.config.residual_row_ratio_threshold

    #     mask = np.zeros_like(binary, dtype=np.uint8)
    #     segments: list[tuple[int, int]] = []
    #     start = None
    #     for i in range(search_limit):
    #         if candidate_rows[i]:
    #             if start is None:
    #                 start = i
    #         elif start is not None:
    #             end = i
    #             height = end - start
    #             if height <= self.config.residual_max_band_height:
    #                 segments.append((start, end))
    #             start = None
    #     if start is not None:
    #         end = search_limit
    #         height = end - start
    #         if height <= self.config.residual_max_band_height:
    #             segments.append((start, end))

    #     for start, end in segments:
    #         if end <= start:
    #             continue
    #         segment = binary[start:end, :]
    #         width_cover = np.count_nonzero(np.any(segment == 255, axis=0)) / max(w, 1)
    #         if width_cover < self.config.residual_min_global_coverage:
    #             continue
    #         mask[start:end, :] = 255

    #     if not np.any(mask):
    #         return binary.copy(), mask

    #     dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, self.config.residual_dilate_height))
    #     mask = cv2.dilate(mask, dilate_kernel, iterations=1)

    #     cleaned = cv2.bitwise_and(binary, cv2.bitwise_not(mask))
    #     removed = cv2.bitwise_and(binary, mask)
    #     return cleaned, removed

    # def suppress_horizontal_band(self, binary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    #     """
    #     根据水平线条特征抑制宽而长的白色带状结构。

    #     通过横向闭运算连接线条并填补空洞，再对连通域按长度、厚度、填充率与宽度覆盖率
    #     做几何筛选，最后以原图为参照恢复原始厚度并予以剔除。返回抑制后的图像以及被移除
    #     的线条掩模。
    #     """
    #     if binary is None or binary.ndim != 2:
    #         raise ValueError("suppress_horizontal_band expects a 2D binary image.")

    #     gap_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.config.band_gap_close_size)
    #     closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, gap_close_kernel, iterations=2)

    #     num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    #     cleaned = binary.copy()
    #     removed_mask = np.zeros_like(binary)
    #     expansion_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, self.config.band_restore_dilate_height))

    #     for label in range(1, num_labels):
    #         area = stats[label, cv2.CC_STAT_AREA]
    #         width = stats[label, cv2.CC_STAT_WIDTH]
    #         height = stats[label, cv2.CC_STAT_HEIGHT]
    #         if height == 0:
    #             continue

    #         aspect_ratio = width / max(height, 1)
    #         if (
    #                 width < self.config.band_min_length
    #                 or aspect_ratio < self.config.band_min_aspect_ratio
    #                 or height > self.config.band_max_thickness
    #         ):
    #             continue

    #         fill_ratio = area / max(width * height, 1)
    #         if fill_ratio < self.config.band_min_fill_ratio:
    #             continue

    #         global_coverage = width / max(binary.shape[1], 1)
    #         if global_coverage < self.config.band_min_global_coverage:
    #             continue

    #         component_bool = labels == label
    #         horizontal_coverage = np.count_nonzero(np.any(component_bool, axis=0)) / max(width, 1)
    #         if horizontal_coverage < self.config.band_min_column_coverage:
    #             continue

    #         component = np.zeros_like(binary)
    #         component[component_bool] = 255
    #         expanded = cv2.dilate(component, expansion_kernel, iterations=1)
    #         overlap = cv2.bitwise_and(expanded, binary)

    #         cleaned[overlap > 0] = 0
    #         removed_mask[overlap > 0] = 255

    #     return cleaned, removed_mask

    # def extract_defect_components(self, binary: np.ndarray) -> tuple[np.ndarray, list[DefectComponent], np.ndarray]:
    #     """提取符合尺寸要求的缺陷区域。
    #        按面积/宽高上限下限过滤噪点与异常大块，输出干净的缺陷掩模并展示。
    #     """
    #     min_area = self.config.defect_min_area
    #     max_area = self.config.defect_max_area
    #     min_width = self.config.defect_min_width
    #     max_width = self.config.defect_max_width
    #     min_height = self.config.defect_min_height
    #     max_height = self.config.defect_max_height

    #     connectivity = 8
    #     num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    #     component_mask = np.zeros_like(binary)
    #     components: list[DefectComponent] = []

    #     for label in range(1, num_labels):
    #         area = stats[label, cv2.CC_STAT_AREA]
    #         width = stats[label, cv2.CC_STAT_WIDTH]
    #         height = stats[label, cv2.CC_STAT_HEIGHT]
    #         if (
    #                 min_area <= area <= max_area
    #                 and min_width <= width <= max_width
    #                 and min_height <= height <= max_height
    #         ):
    #             component_mask[labels == label] = 255
    #             components.append(
    #                 DefectComponent(
    #                     label=label,
    #                     area=int(area),
    #                     bbox=(
    #                         int(stats[label, cv2.CC_STAT_LEFT]),
    #                         int(stats[label, cv2.CC_STAT_TOP]),
    #                         int(width),
    #                         int(height),
    #                     )
    #                 )
    #             )

    #     return component_mask, components, labels

    # def get_reference_band_mask(self) -> Optional[np.ndarray]:
    #     """
    #     根据正常图片统计并生成参考白带掩模
    #     Returns:
    #         参考白带掩模的二值数组（1表示白带区域，0表示非白带区域），
    #         若缓存未初始化且计算失败则返回None
    #     """
    #     if not self.config.enable_reference_band_removal:
    #         return None

    #     if self._reference_band_mask is None:
    #         self._reference_band_mask = self.compute_reference_band_mask()
    #     return self._reference_band_mask

    # def show_mask(self, img_tag: str = "G02_2") -> None:
    #     """逐一查看参考图片生成的白带掩模效果，同时展示合并后的总掩模。"""
    #     if not self.config.enable_reference_band_removal:
    #         print("[INFO] 已禁用固定白带剔除，跳过参考掩模预览。")
    #         return

    #     reference_paths = self.config.reference_paths()
    #     if not reference_paths:
    #         print("[WARN] 未配置参考图片路径。")
    #         return

    #     combined_mask: Optional[np.ndarray] = None
    #     for idx, ref_path in enumerate(reference_paths, start=1):
    #         image = cv2.imread(ref_path)
    #         if image is None:
    #             print(f"[WARN] 无法加载参考图片: {ref_path}")
    #             continue

    #         image, rotated = self.rotate_if_white_line_at_bottom(image)
    #         if rotated:
    #             print(f"[INFO] 参考图片 {Path(ref_path).name} 自动旋转 180° 以保持一致性。")

    #         gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    #         _, binary = cv2.threshold(gray, self.config.binary_threshold, 255, cv2.THRESH_BINARY)
    #         binary_no_ring = self.suppress_border_ring(binary, self.config.border_clearance)
    #         mask = self._extract_reference_band_from_binary(binary_no_ring)

    #         if not np.any(mask):
    #             print(f"[INFO] 参考图片 {Path(ref_path).name} 未检测到明显白带。")
    #             continue

    #         combined_mask = mask if combined_mask is None else cv2.bitwise_or(combined_mask, mask)

    #         overlay = image.copy()
    #         overlay[mask > 0] = (0, 0, 255)

    #         self.show_window(f"ref[{idx}] gray - {Path(ref_path).name}", gray)
    #         self.show_window(f"ref[{idx}] mask - {Path(ref_path).name}", mask)
    #         self.show_window(f"ref[{idx}] overlay - {Path(ref_path).name}", overlay)

    #     if combined_mask is not None:
    #         self.show_window("ref[all] mask combined", combined_mask)
    #     else:
    #         print("[WARN] 所有参考图片均未生成白带掩模。")

    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()

    # def process_image(self, image_key: ImageKey) -> DetectionResult:
    #     """执行整套检测流程并返回结果图与缺陷信息。"""
    #     color_img, black_img = self.get_reflector_img(image_key)

    #     # 检查并纠正镜面方向
    #     black_img, rotated = self.rotate_if_white_line_at_bottom(black_img)
    #     if rotated:
    #         print("Image rotated 180 degrees because a white line was detected in the lower half.")
    #         color_img = cv2.rotate(color_img, cv2.ROTATE_180)

    #     # 灰度化
    #     gray = cv2.cvtColor(black_img, cv2.COLOR_BGR2GRAY)
    #     self.show_window("0.gray", gray)

    #     # 二值化
    #     blurred = gray  # 当前未使用额外平滑，保留接口以便日后扩展
    #     _, binary = cv2.threshold(blurred, self.config.binary_threshold, 255, cv2.THRESH_BINARY)
    #     self.show_window("2.1.binary", binary)

    #     # 图片边缘白圈抑制
    #     binary_no_ring = self.suppress_border_ring(binary, self.config.border_clearance)
    #     self.show_window("2.2.no_ring", binary_no_ring)

    #     # ①固定白带剔除
    #     reference_mask = self.get_reference_band_mask()
    #     if self.config.enable_reference_band_removal:
    #         binary_without_reference, reference_band_mask = self.apply_reference_band_mask(binary_no_ring, reference_mask)
    #     else:
    #         binary_without_reference = binary_no_ring.copy()
    #         reference_band_mask = np.zeros_like(binary_no_ring)
    #     self.show_window("2.3.1 refer_mask", reference_band_mask)

    #     # ②动态白带抑制
    #     dynamic_cleaned, dynamic_band_mask = self.suppress_horizontal_band(binary_without_reference)
    #     self.show_window("2.3.2 line_mask", dynamic_band_mask)

    #     # ③残缺细带补充：
    #     binary_no_band, residual_band_mask = self.suppress_residual_horizontal_rows(dynamic_cleaned)
    #     self.show_window("2.3.3 residual_mask", residual_band_mask)

    #     # 合并固定、动态、残缺白带
    #     suppressed_band_mask = cv2.bitwise_or(reference_band_mask, dynamic_band_mask)
    #     suppressed_band_mask = cv2.bitwise_or(suppressed_band_mask, residual_band_mask)

    #     # 将合并后的白带区域在结果图中标红显示
    #     binary_no_band_rgb = cv2.cvtColor(binary_no_band, cv2.COLOR_GRAY2BGR)
    #     binary_no_band_rgb[suppressed_band_mask > 0] = (0, 0, 255)
    #     self.show_window("2 no_band", binary_no_band_rgb)

    #     # 复制去除白带后的图像作为候选缺陷掩模
    #     candidate_mask = binary_no_band.copy()
    #     self.show_window("3.1.candidate", candidate_mask)

    #     # 连通域筛选 (面积/宽高限制)
    #     cleaned_mask, components, labels = self.extract_defect_components(candidate_mask)
    #     components = sorted(components, key=lambda c: c.area, reverse=True)
    #     min_area = self.config.min_component_area
    #     qualified_count = sum(1 for c in components if c.area >= min_area)
    #     print(f"[INFO] 共检测到 {len(components)} 个缺陷，其中满足面积阈值 (≥{min_area}) 的有 {qualified_count} 个。")

    #     cleaned_mask, components, component_tags = self.filter_defects_by_types(
    #         cleaned_mask,
    #         components,
    #         labels,
    #         black_img.shape,
    #     )
    #     if self.config.display_defect_types or self.DISPLAY_DEFECT_TYPES is not None:
    #         print(f"[INFO] 过滤后剩余 {len(components)} 个缺陷，应用的类型过滤: "
    #               f"{self.DISPLAY_DEFECT_TYPES or self.config.display_defect_types}")

    #     self.show_window("3.cleaned", cleaned_mask)

    #     contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    #     black_result = black_img.copy()
    #     color_result = color_img.copy()
    #     cv2.drawContours(black_result, contours, -1, (0, 0, 255), 2)
    #     cv2.drawContours(color_result, contours, -1, (0, 0, 255), 2)

    #     for idx, component in enumerate(components):
    #         x, y, w, h = component.bbox
    #         area = component.area
    #         if area < self.config.min_component_area:
    #             break
    #         tags = component_tags.get(component.label, [])
    #         base_type = tags[0] if tags else self.classify_defect_component(component)
    #         box_color = self.EDGE_SHORT_COLOR if "e_s" in tags else self.get_defect_draw_color(base_type)
    #         cv2.rectangle(black_result, (x, y), (x + w, y + h), box_color, 1)
    #         cv2.rectangle(color_result, (x, y), (x + w, y + h), box_color, 1)
    #         label_pos = (x, max(y - 5, 10))
    #         type_text = "|".join(tags) if tags else base_type
    #         size_text = f"{type_text} {area}:{w}*{h}"
    #         cv2.putText(black_result, size_text, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1, cv2.LINE_AA, )
    #         cv2.putText(color_result, size_text, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1, cv2.LINE_AA, )

    #     return DetectionResult(
    #         components=components,
    #         component_tags=component_tags,
    #         black_result=black_result,
    #         color_result=color_result,
    #         rotated=rotated,
    #     )

    # def save_results(self, image_key: ImageKey, result: DetectionResult) -> Path:
    #     if self.config.results_dir is None:
    #         raise ValueError("结果目录未设置")
    #     os.makedirs(self.config.results_dir, exist_ok=True)
    #     result_path = self.config.results_dir / f"{image_key.stem}_defects_color.png"
    #     cv2.imwrite(str(result_path), result.color_result)
    #     print(f"[INFO] 检测结果已保存至 {result_path}")
    #     return result_path

    def detect(self, img_tag: str = None) -> None:
        image_key = ImageKey.from_input(img_tag)  # 校验镜面名称
        result = self.process_image(image_key)

        if self.config.enable_reference_band_removal:
            self.show_mask(img_tag)

        for idx, component in enumerate(result.components, start=1):
            if component.area < self.config.min_component_area:
                print("[INFO] 其余缺陷被视为噪点，已被过滤。")
                break
            x, y, w, h = component.bbox
            tags = result.component_tags.get(component.label, [self.classify_defect_component(component)])
            type_text = "|".join(tags)
            print(
                f"缺陷 {idx}: 类型={type_text}, 面积={component.area}, "
                f"宽度={w:>2}, 高度={h:>2}, 坐标=({x}, {y})"
            )

        self.save_results(image_key, result)
        self.show_window("4.1.Dirt Segmentation (Black)", result.black_result)
        self.show_window("4.2.Dirt Segmentation (Color)", result.color_result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def print_config(self):
        pprint(self.config)

def main():
    LOGGER.info("开始执行程序...")

    config_path = "./config/config.yaml" 
    detector = MirrorDetector(config_path)
    # detector.print_config()

    detector.detect("G02_2")

    LOGGER.info("运行结束\n")

if __name__ == "__main__":
    main()
    
    # 示例2: 创建自定义配置并运行
    # custom_config = DetectionConfig(
    #     display_scale=0.5,
    #     binary_threshold=100,
    #     enable_reference_band_removal=True
    # )
    # print("使用自定义配置运行检测器...")
    # main("G02_1", custom_config)
    # 
    # 示例3: 直接使用MirrorDetector类
    # detector = MirrorDetector()
    # detector.detect("G02_2")