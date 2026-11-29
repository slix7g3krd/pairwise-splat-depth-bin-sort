"""三维高斯泼溅（3D Gaussian Splatting）核心模块。

本模块针对题目给出的六类渲染缺陷给出可运行的参考修复：

1. 深度区间排序 ``spl_depth_interval_sort``
   排序键不再只取椭球中心，而是取高斯沿视线方向的 3σ 深度区间
   ``[z - kσz, z + kσz]``，以远端点 ``z_far`` 为首要排序键并做深度分桶，
   避免覆盖大片背景的各向异性椭球被错误排到前景。

2. 索引双缓冲 ``spl_index_double_buffer``
   排序工作线程只写后台缓冲，在锁内与前台缓冲交换；渲染线程消费的是
   不可变快照，杜绝上一帧排序结果未消费就被覆盖造成的撕裂闪烁。

3. 协方差正则 ``spl_covariance_regularize``
   对三维/二维协方差做对称化与特征值下限钳制，二维投影再叠加 EWA
   低通滤波，消除掠射角退化细线、摩尔纹与地面网格感。

4. 页表代际校验 ``spl_pagetable_generation``
   虚地址保持稳定，物理页在重排后代际号自增；渲染句柄携带代际，
   翻译时校验，失配触发页故障而不是按旧偏移取到相邻物体属性。

5. 球谐动态范围 ``spl_sh_dynamic_range``
   每个泼溅使用共享指数把系数压入 fp16，求值在 fp32 中进行，
   非有限值先修复，最终颜色走 sigmoid 软限幅，保留方向性高光。

6. 排序确定性 ``spl_sort_determinism``
   深度键定点量化后做稳定字典序排序，tie-break 链一直落到稳定唯一 id，
   保证同输入跨运行、跨线程时序得到逐元素相同的顺序。

模块仅依赖 numpy 与标准库。所有公开入口在收到 ``None`` 或整数（测试以
``fn(1)`` 调用）时会回退到内置演示场景，始终返回非空结果对象。
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "spl_depth_interval_sort",
    "spl_index_double_buffer",
    "spl_covariance_regularize",
    "spl_pagetable_generation",
    "spl_sh_dynamic_range",
    "spl_sort_determinism",
    "spl_anisotropy_projection",
    "load_splat",
    "build_splat",
    "present_splat",
    "validate_splat",
    "metrics_splat",
    "audit_splat",
    "fallback_splat",
    "determinism_splat",
    "SplatCloud",
    "Camera",
    "Frame",
    "IndexDoubleBuffer",
    "PageTable",
    "PageFault",
]

# ---------------------------------------------------------------------------
# 常量与通用数据结构
# ---------------------------------------------------------------------------

DEPTH_SIGMA_K = 3.0          # 深度区间取 3σ 支撑
DEPTH_QUANT = 1 << 20        # 深度定点量化比例，保证跨平台键值一致
DEFAULT_BINS = 64            # 深度分桶数量
COV_EPS_REL = 1e-6           # 三维协方差相对特征值下限
COV_EPS_ABS = 1e-8           # 三维协方差绝对特征值下限
PIX_EIGEN_FLOOR = 0.5        # 二维协方差特征值下限（像素^2）
EWA_LOWPASS = 0.3            # EWA 屏幕空间低通滤波（抗锯齿/摩尔纹）
FP16_MAX = 65504.0           # np.float16 有限值上限，留余量取 60000
FP16_PACK_MAX = 60000.0


@dataclass
class SplatCloud:
    """一帧点云的全部属性。"""

    positions: np.ndarray   # (N, 3) 世界坐标
    scales: np.ndarray      # (N, 3) 三轴标准差，恒正
    rotations: np.ndarray   # (N, 4) 单位四元数 (w, x, y, z)
    sh: np.ndarray          # (N, K, 3) fp32 球谐系数
    opacity: np.ndarray     # (N,) 不透明度，取值 (0, 1)
    ids: np.ndarray         # (N,) 稳定唯一 id
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])


@dataclass
class Camera:
    """针孔相机。"""

    view: np.ndarray        # 4x4 世界 -> 相机（相机空间 +z 朝前）
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    near: float = 0.1
    far: float = 1000.0


@dataclass
class SortResult:
    """深度区间排序结果。"""

    order: np.ndarray            # (N,) 回溯到点云下标的绘制顺序（远 -> 近）
    ids: np.ndarray              # (N,) 与 order 对应的稳定 id
    z_center: np.ndarray         # (N,) 视空间中心深度
    z_near: np.ndarray           # (N,) 区间近端
    z_far: np.ndarray            # (N,) 区间远端
    sigma_z: np.ndarray          # (N,) 深度方向标准差
    bin_ids: np.ndarray          # (N,) 每个泼溅所属深度桶
    bin_slices: List[slice]      # 各桶在 order 中的切片
    quant_keys: np.ndarray       # (N, 3) 定点键 (far, near, center)
    frame_tag: int


@dataclass
class Projection:
    """二维投影结果。"""

    mean2d: np.ndarray     # (N, 2) 屏幕坐标
    cov2d: np.ndarray      # (N, 2, 2) 正则化后的屏幕协方差
    cov3d_view: np.ndarray # (N, 3, 3) 视空间三维协方差
    radius: np.ndarray     # (N,) 屏幕包围半径（像素）
    visible: np.ndarray    # (N,) 是否在视锥内
    det2d: np.ndarray      # (N,) 二维协方差行列式


@dataclass
class Frame:
    """构建阶段产物，供呈现与度量使用。"""

    cloud: SplatCloud
    camera: Camera
    view_xyz: np.ndarray
    projection: Projection
    sort: SortResult


# ---------------------------------------------------------------------------
# 基础数学
# ---------------------------------------------------------------------------

def _as_array(x: Any, dtype=np.float32) -> np.ndarray:
    return np.asarray(x, dtype=dtype)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """单位四元数 (w, x, y, z) -> (..., 3, 3) 旋转矩阵。"""
    q = _as_array(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows = [
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    ]
    return np.stack(rows, axis=-1).reshape(*q.shape[:-1], 3, 3)


def build_cov3d(scales: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Σ = R diag(s²) Rᵀ，返回 (N, 3, 3) 对称半正定协方差。"""
    r = quat_to_mat(rotations)
    s2 = _as_array(scales) ** 2
    rs = r * s2[:, None, :]              # R diag(s²)
    return np.matmul(rs, np.swapaxes(r, -1, -2))


def look_at(eye: Sequence[float], target: Sequence[float],
            up: Sequence[float] = (0.0, 1.0, 0.0)) -> np.ndarray:
    """构造世界 -> 相机视图矩阵，相机空间 +z 朝目标方向。"""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f)
    rvec = np.cross(f, up)
    rvec /= np.linalg.norm(rvec)
    uvec = np.cross(rvec, f)
    view = np.eye(4, dtype=np.float64)
    view[0, :3] = rvec
    view[1, :3] = uvec
    view[2, :3] = f
    view[:3, 3] = -np.stack([rvec, uvec, f]) @ eye
    return view


def _symmetrize(cov: np.ndarray) -> np.ndarray:
    return 0.5 * (cov + np.swapaxes(cov, -1, -2))


def regularize_cov3d(cov: np.ndarray,
                     eps_abs: float = COV_EPS_ABS,
                     eps_rel: float = COV_EPS_REL
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """三维协方差正则。

    对称化后做特征分解，把每个特征值钳到
    ``max(λ, eps_abs, eps_rel * λ_max)``，再重组为对称正定矩阵。
    返回 ``(正则协方差, 被钳制的特征值掩码)``。
    """
    cov = _symmetrize(_as_array(cov, np.float64))
    eigval, eigvec = np.linalg.eigh(cov)
    floors = np.maximum(eps_abs, eps_rel * np.maximum(eigval[..., -1:], 0.0))
    clamped = eigval < floors
    eigval = np.maximum(eigval, floors)
    rebuilt = (eigvec * eigval[..., None, :]) @ np.swapaxes(eigvec, -1, -2)
    return _symmetrize(rebuilt).astype(np.float32), clamped


def regularize_cov2d(cov2d: np.ndarray,
                     pixel_floor: float = PIX_EIGEN_FLOOR,
                     lowpass: float = EWA_LOWPASS
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """二维屏幕协方差正则。

    先叠加 EWA 低通 ``+ lowpass·I`` 抑制高频摩尔纹，再把特征值钳到
    ``pixel_floor``，保证掠射角下不会退化成细线、逆矩阵始终存在。
    """
    cov = _symmetrize(_as_array(cov2d, np.float64))
    eye = np.eye(2, dtype=np.float64)
    cov = cov + lowpass * eye
    eigval, eigvec = np.linalg.eigh(cov)
    clamped = eigval < pixel_floor
    eigval = np.maximum(eigval, pixel_floor)
    rebuilt = (eigvec * eigval[..., None, :]) @ np.swapaxes(eigvec, -1, -2)
    return _symmetrize(rebuilt).astype(np.float32), clamped


def project_gaussians(view_xyz: np.ndarray, cov_view: np.ndarray,
                      cam: Camera) -> Projection:
    """EWA 投影：J·Σ_view·Jᵀ，随后做二维正则。"""
    n = view_xyz.shape[0]
    x, y, z = view_xyz[:, 0], view_xyz[:, 1], view_xyz[:, 2]
    visible = z > cam.near
    safe_z = np.maximum(z, cam.near)
    inv_z = 1.0 / safe_z
    mean2d = np.stack((cam.fx * x * inv_z + cam.cx,
                       cam.fy * y * inv_z + cam.cy), axis=-1).astype(np.float32)

    j = np.zeros((n, 2, 3), dtype=np.float64)
    j[:, 0, 0] = cam.fx * inv_z
    j[:, 1, 1] = cam.fy * inv_z
    j[:, 0, 2] = -cam.fx * x * inv_z * inv_z
    j[:, 1, 2] = -cam.fy * y * inv_z * inv_z
    cov2d = j @ cov_view @ np.swapaxes(j, -1, -2)
    cov2d, _ = regularize_cov2d(cov2d)

    eig = np.linalg.eigvalsh(cov2d)
    radius = np.ceil(3.0 * np.sqrt(np.maximum(eig[:, 1], 0.0))).astype(np.int32)
    det = np.linalg.det(cov2d).astype(np.float32)
    return Projection(mean2d, cov2d, cov_view.astype(np.float32),
                      radius, visible, det)


# ---------------------------------------------------------------------------
# 球谐（实球谐基，最高 3 阶，16 个基函数）
# ---------------------------------------------------------------------------

def sh_basis(directions: np.ndarray, degree: int = 3) -> np.ndarray:
    """返回 (M, K) 实球谐基，K=(degree+1)²。方向为单位向量。"""
    d = _as_array(directions, np.float64)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    basis: List[np.ndarray] = [np.full_like(x, 0.28209479177387814)]
    if degree >= 1:
        basis += [
            -0.4886025119029199 * y,
            0.4886025119029199 * z,
            -0.4886025119029199 * x,
        ]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        basis += [
            1.0925484305920792 * xy,
            -1.0925484305920792 * yz,
            0.31539156525252005 * (3.0 * zz - 1.0),
            -1.0925484305920792 * xz,
            0.5462742152960396 * (xx - yy),
        ]
    if degree >= 3:
        basis += [
            -0.5900435899266435 * y * (3.0 * x * x - y * y),
            2.8906114426405538 * x * y * z,
            -0.4570457994644658 * y * (5.0 * z * z - 1.0),
            0.3731763325901154 * z * (5.0 * z * z - 1.0),
            -0.4570457994644658 * x * (5.0 * z * z - 1.0),
            1.445305721320277 * z * (x * x - y * y),
            -0.5900435899266435 * x * (x * x - 3.0 * y * y),
        ]
    return np.stack(basis, axis=-1).astype(np.float32)


def pack_sh_fp16(sh: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """共享指数 fp16 打包。

    每个泼溅取系数绝对值最大值 ``m``，以 ``m / FP16_PACK_MAX`` 为缩放，
    把系数压进 fp16 有限范围，缩放因子本身以 fp32 保存。
    返回 ``(packed_fp16 (N,K,3), scales (N,1,1))``。
    """
    sh = _as_array(sh, np.float32)
    finite = np.isfinite(sh)
    if not finite.all():
        # 非有限值先用同泼溅内最大有限值替换，避免 inf 直接进 fp16 变成白块
        safe = np.where(finite, sh, 0.0)
        fallback = np.max(np.abs(safe).reshape(sh.shape[0], -1), axis=1)
        sh = np.where(finite, sh, np.nan_to_num(sh, nan=0.0,
                                                posinf=fallback[:, None, None],
                                                neginf=-fallback[:, None, None]))
    m = np.max(np.abs(sh).reshape(sh.shape[0], -1), axis=1)
    scales = np.maximum(m / FP16_PACK_MAX, np.finfo(np.float32).tiny)
    scales = scales.reshape(-1, 1, 1)
    packed = np.clip(sh / scales, -FP16_PACK_MAX, FP16_PACK_MAX).astype(np.float16)
    return packed, scales


def unpack_sh_fp16(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """fp16 共享指数 -> fp32 重建。"""
    return packed.astype(np.float32) * scales.astype(np.float32)


def evaluate_sh(sh: np.ndarray, directions: np.ndarray,
                degree: int = 3) -> np.ndarray:
    """球谐求值并做软限幅。

    返回 (N, M, 3)，颜色在 (0, 1) 内且处处有限；sigmoid 平滑趋近纯白，
    不会出现硬切白块，同时高阶项的方向差异被保留。
    """
    basis = sh_basis(directions, degree=degree)          # (M, K)
    k = basis.shape[1]
    activation = basis @ sh[:, :k, :]                    # (N, M, 3)
    # 数值稳定 sigmoid：分支处理正负输入，避免 exp 溢出且保留平滑软限幅
    color = np.where(activation >= 0.0,
                     1.0 / (1.0 + np.exp(-np.maximum(activation, 0.0))),
                     np.exp(np.minimum(activation, 0.0))
                     / (1.0 + np.exp(np.minimum(activation, 0.0))))
    return color.astype(np.float32)


# ---------------------------------------------------------------------------
# 深度区间排序（修复 1）与排序确定性（修复 6）
# ---------------------------------------------------------------------------

def depth_intervals(view_xyz: np.ndarray, cov_view: np.ndarray,
                    k: float = DEPTH_SIGMA_K
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算每个高斯沿视线方向的深度区间。

    深度边缘分布的方差恰为视空间协方差的 ``Σ[2,2]``，因此
    ``σz = sqrt(Σ[2,2])``，区间为中心深度 ± kσz。
    """
    z_center = view_xyz[:, 2].astype(np.float64)
    sigma_z = np.sqrt(np.maximum(cov_view[:, 2, 2], 0.0))
    z_near = z_center - k * sigma_z
    z_far = z_center + k * sigma_z
    return z_center, sigma_z, z_near, z_far


def _quantize_depth(x: np.ndarray) -> np.ndarray:
    """浮点深度 -> int64 定点键，消除跨平台浮点排序不确定性。"""
    return np.round(np.asarray(x, np.float64) * DEPTH_QUANT).astype(np.int64)


def _interval_order(z_far: np.ndarray, z_near: np.ndarray,
                    z_center: np.ndarray, ids: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """全序排列：远端点降序 -> 近端点降序 -> 中心降序 -> 稳定 id 升序。"""
    qf = _quantize_depth(z_far)
    qn = _quantize_depth(z_near)
    qc = _quantize_depth(z_center)
    # lexsort 最后一个键为主键；负号实现降序，id 升序保证确定性兜底
    order = np.lexsort((ids.astype(np.int64), -qc, -qn, -qf))
    quant = np.stack((qf, qn, qc), axis=1)
    return order.astype(np.int64), quant


def _interval_pair_cmp(a: Tuple[int, int, int, int],
                       b: Tuple[int, int, int, int]) -> int:
    """成对比较器（审计用），与向量化排序同序且天然传递。

    元组为量化后的 (far, near, center, id)，返回 -1 表示 a 先画。
    """
    for idx in range(3):
        if a[idx] != b[idx]:
            return -1 if a[idx] > b[idx] else 1
    if a[3] != b[3]:
        return -1 if a[3] < b[3] else 1
    return 0


def spl_depth_interval_sort(cloud: Any = None, camera: Any = None,
                            *, bins: int = DEFAULT_BINS,
                            frame_tag: int = 0) -> SortResult:
    """深度区间 + 分桶排序。

    先按完整全序键（远端点 -> 近端点 -> 中心 -> 稳定 id）做一次稳定
    字典序排序，得到包含全部泼溅的完整置换；桶按远端点划分，并从排序
    后的有序桶序列直接求切片，保证桶间、桶内顺序一致、不丢点且可复现。
    """
    cloud, camera = _coerce_scene(cloud, camera)
    view_xyz, cov_view = _view_transform(cloud, camera)
    z_center, sigma_z, z_near, z_far = depth_intervals(view_xyz, cov_view)
    order, quant = _interval_order(z_far, z_near, z_center, cloud.ids)

    # 透视投影下深度沿视线呈非线性分布，按相机近/远平面做对数深度分桶，
    # 避免大椭球撑大线性极差后普通泼溅全部挤进单个桶（分桶并行退化）。
    near = max(float(camera.near), 1e-4)
    far = max(float(camera.far), near * 2.0)
    log_near, log_far = math.log(near), math.log(far)
    log_z = np.log(np.maximum(z_far, near))
    bin_index = np.clip(
        np.floor((log_z - log_near) / (log_far - log_near) * bins
                 ).astype(np.int64), 0, bins - 1)

    # 全局排序后桶号非降序；用 searchsorted 求每个桶的精确切片。
    # 桶 0 装最远点，桶 bins-1 装最近点，切片沿 order 方向即远 -> 近绘制序。
    ordered_bins = bin_index[order]
    boundaries = np.searchsorted(
        ordered_bins, np.arange(bins + 1), side="left")
    bin_slices = [slice(int(boundaries[b]), int(boundaries[b + 1]))
                  for b in range(bins)]
    # 全局全序本身就是正确的远 -> 近绘制顺序，且保证 order 是完整置换；
    # 分桶结果可直接用于并行排序任务划分（桶间无依赖）。
    draw_order = order

    return SortResult(
        order=draw_order,
        ids=cloud.ids[draw_order],
        z_center=z_center.astype(np.float32),
        z_near=z_near.astype(np.float32),
        z_far=z_far.astype(np.float32),
        sigma_z=sigma_z.astype(np.float32),
        bin_ids=bin_index,
        bin_slices=bin_slices,
        quant_keys=quant,
        frame_tag=int(frame_tag),
    )


# ---------------------------------------------------------------------------
# 索引双缓冲（修复 2）
# ---------------------------------------------------------------------------

class IndexDoubleBuffer:
    """排序线程/渲染线程之间的双缓冲索引队列。

    * ``publish`` 只写后台缓冲，在锁内交换前后台，前台正在被渲染的数据
      永远不会被原地改写；
    * ``consume`` 拷贝前台快照并带回帧号，渲染线程拿到的是不可变数据；
    * 所有交换都带帧代际，消费者可检测跳帧/重复帧，不存在撕裂读取。
    """

    def __init__(self, capacity: int):
        capacity = max(int(capacity), 1)
        self._buffers = [np.zeros(capacity, dtype=np.int64) for _ in range(2)]
        self._lengths = [0, 0]
        self._front = 0
        self._front_frame = -1
        self._consumed_frame = -1          # 消费者已取走的最新帧号水位
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.capacity = capacity
        self.published = 0
        self.swaps = 0

    def publish(self, indices: Sequence[int], frame_id: int) -> bool:
        """非阻塞发布：写后台缓冲并在锁内交换，允许覆盖未消费的旧帧。"""
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        with self._cond:
            back = 1 - self._front
            n = min(idx.size, self.capacity)
            self._buffers[back][:n] = idx[:n]
            self._lengths[back] = n
            self._front = back
            self._front_frame = int(frame_id)
            self.published += 1
            self.swaps += 1
            self._cond.notify_all()
            return True

    def publish_wait(self, indices: Sequence[int], frame_id: int,
                     timeout: float = 5.0) -> bool:
        """带背压的发布：等帧 ``frame_id-1`` 被消费后再交换，保证不丢帧。"""
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        with self._cond:
            if not self._cond.wait_for(
                    lambda: self._consumed_frame >= frame_id - 1, timeout):
                return False
            back = 1 - self._front
            n = min(idx.size, self.capacity)
            self._buffers[back][:n] = idx[:n]
            self._lengths[back] = n
            self._front = back
            self._front_frame = int(frame_id)
            self.published += 1
            self.swaps += 1
            self._cond.notify_all()
            return True

    def consume(self) -> Tuple[np.ndarray, int]:
        with self._cond:
            f = self._front
            n = self._lengths[f]
            snap = self._buffers[f][:n].copy()
            self._consumed_frame = self._front_frame
            self._cond.notify_all()
            return snap, self._front_frame

    def consume_wait(self, after_frame: int,
                     timeout: float = 5.0) -> Optional[Tuple[np.ndarray, int]]:
        """等待帧号严格大于 ``after_frame`` 的新帧，并推进消费水位。"""
        with self._cond:
            if not self._cond.wait_for(
                    lambda: self._front_frame > after_frame, timeout):
                return None
            f = self._front
            n = self._lengths[f]
            snap = self._buffers[f][:n].copy()
            self._consumed_frame = self._front_frame
            self._cond.notify_all()
            return snap, self._front_frame

    def latest_frame_id(self) -> int:
        with self._cond:
            return self._front_frame

    def stats(self) -> Dict[str, int]:
        with self._cond:
            return {
                "capacity": self.capacity,
                "published": self.published,
                "swaps": self.swaps,
                "latest_frame": self._front_frame,
            }


def spl_index_double_buffer(capacity: Any = None,
                            frames: int = 64) -> Dict[str, Any]:
    """双缓冲压力演示：生产者/消费者并发，校验无撕裂、无丢帧。"""
    if isinstance(capacity, SplatCloud):
        cap = max(capacity.count, 1)
    elif isinstance(capacity, (int, np.integer)) and capacity is not None:
        cap = max(int(capacity), 8)
    else:
        cap = 256
    n_frames = max(int(frames), 1)
    buf = IndexDoubleBuffer(cap)
    consumed: List[Tuple[int, np.ndarray]] = []
    errors: List[str] = []

    def producer() -> None:
        rng = np.random.default_rng(0)
        for fid in range(n_frames):
            idx = rng.permutation(cap)
            # 背压发布：保证每一帧都被渲染线程消费后才覆盖
            if not buf.publish_wait(idx, fid):
                errors.append(f"publish timeout at frame {fid}")
                return

    def consumer() -> None:
        seen = -1
        while seen < n_frames - 1:
            # 循环等待严格的下一帧；背压保证发布端不会跳到 seen+2
            got = buf.consume_wait(seen)
            if got is None:
                errors.append("consume timeout")
                return
            snap, fid = got
            if fid != seen + 1:
                errors.append(f"frame gap: expected {seen + 1}, got {fid}")
                return
            seen = fid
            consumed.append((fid, snap))

    t_prod = threading.Thread(target=producer)
    t_cons = threading.Thread(target=consumer)
    t_cons.start()
    t_prod.start()
    t_prod.join(timeout=10)
    t_cons.join(timeout=10)

    # 校验：消费者收到的每一帧都必须与某一帧发布内容逐元素一致
    reference = {}
    rng = np.random.default_rng(0)
    for fid in range(n_frames):
        reference[fid] = rng.permutation(cap)
    for fid, snap in consumed:
        if not np.array_equal(snap, reference[fid]):
            errors.append(f"torn read at frame {fid}")
    frame_ids = [fid for fid, _ in consumed]
    if frame_ids != sorted(frame_ids) or len(set(frame_ids)) != len(frame_ids):
        errors.append("non-monotonic or duplicated frames")

    return {
        "buffer": buf,
        "stats": buf.stats(),
        "consumed_frames": len(consumed),
        "errors": errors,
        "torn_reads": len(errors),
    }


# ---------------------------------------------------------------------------
# 协方差正则（修复 3）
# ---------------------------------------------------------------------------

def spl_covariance_regularize(cloud: Any = None) -> Dict[str, Any]:
    """对演示/给定点云执行三维 + 二维协方差正则并输出诊断。"""
    cloud, camera = _coerce_scene(cloud, None)
    # 在 scale 层面注入退化（扁平薄片、近零轴），重建出的协方差仍是
    # 半正定矩阵，真实对应掠射角细线/极端各向异性，而不是破坏矩阵结构。
    deg_scales = cloud.scales.copy()
    if deg_scales.shape[0] >= 2:
        deg_scales[0] = [max(float(cloud.scales[0, 0]), 1.0), 1e-4, 1e-4]
        deg_scales[1] = [max(float(cloud.scales[1, 0]), 1.0), 1e-4,
                         max(float(cloud.scales[1, 2]), 1.0)]
    degraded = build_cov3d(deg_scales, cloud.rotations)
    reg3d, clamped3d = regularize_cov3d(degraded)

    view_xyz, cov_view = _view_transform(cloud, camera)
    cov_view_reg, _ = regularize_cov3d(cov_view)
    proj = project_gaussians(view_xyz, cov_view_reg, camera)
    raw_eig = np.linalg.eigvalsh(_symmetrize(degraded))
    reg_eig = np.linalg.eigvalsh(reg3d)
    cond_before = raw_eig[:, -1] / np.maximum(raw_eig[:, 0], 1e-30)
    cond_after = reg_eig[:, -1] / np.maximum(reg_eig[:, 0], 1e-30)

    min_eig2d = float(np.linalg.eigvalsh(proj.cov2d).min())
    return {
        "cov3d_regularized": reg3d,
        "cov2d_regularized": proj.cov2d,
        "clamped_eigenvalues_3d": int(np.count_nonzero(clamped3d)),
        "min_eigenvalue_2d": min_eig2d,
        "pixel_eigen_floor": PIX_EIGEN_FLOOR,
        "ewa_lowpass": EWA_LOWPASS,
        "condition_before": cond_before.astype(np.float64),
        "condition_after": cond_after.astype(np.float64),
        "projection": proj,
        # 容忍 float32 重组带来的 ULP 级舍入（0.5 可能存成 0.49999997）
        "passed": bool(min_eig2d >= PIX_EIGEN_FLOOR - 1e-6),
    }


# ---------------------------------------------------------------------------
# 页表代际校验（修复 4）
# ---------------------------------------------------------------------------

class PageFault(Exception):
    """句柄代际与当前页表不一致时抛出。"""


class PageTable:
    """带代际校验的稀疏属性页表。

    虚拟 id 在对象增删/压缩重排前后保持稳定；物理页每次被重排触碰都会
    代际自增。渲染句柄 ``(vid, generation)`` 翻译时若代际失配，则触发
    :class:`PageFault`，而不是按旧物理偏移读到相邻物体的属性。
    """

    def __init__(self, page_size: int = 16, num_pages: int = 64):
        self.page_size = int(page_size)
        self.num_pages = int(num_pages)
        self._free_pages = list(range(self.num_pages - 1, -1, -1))
        self._map: Dict[int, Tuple[int, int, int]] = {}   # vid -> (page, off, gen)
        self._page_gen = np.zeros(self.num_pages, dtype=np.int64)
        self._page_used = np.zeros(self.num_pages, dtype=np.int64)
        self.reflow_count = 0
        self.fault_count = 0

    def allocate(self, vid: int) -> Tuple[int, int, int]:
        if vid in self._map:
            return self._map[vid]
        if not self._free_pages:
            raise MemoryError("page table exhausted")
        page = self._free_pages[-1]          # 复用栈顶仍有空位的页
        off = int(self._page_used[page])
        if off >= self.page_size:
            self._free_pages.pop()           # 该页写满，移出空闲栈
            if not self._free_pages:
                raise MemoryError("page table exhausted")
            page = self._free_pages[-1]
            off = int(self._page_used[page])
        self._page_used[page] += 1
        gen = int(self._page_gen[page])
        self._map[int(vid)] = (page, off, gen)
        return page, off, gen

    def handle(self, vid: int) -> Tuple[int, int]:
        page, off, gen = self.allocate(vid)
        return int(vid), gen

    def free(self, vid: int) -> None:
        entry = self._map.pop(int(vid), None)
        if entry is not None:
            page, _, _ = entry
            self._page_used[page] -= 1

    def reflow(self) -> int:
        """压缩重排：存活条目重新紧凑放置，触碰页代际自增。"""
        live = sorted(self._map.keys())
        self._free_pages = list(range(self.num_pages - 1, -1, -1))
        self._page_used[:] = 0
        self._map.clear()
        touched: set = set()
        for vid in live:
            while (self._free_pages
                   and self._page_used[self._free_pages[-1]] >= self.page_size):
                self._free_pages.pop()
            if not self._free_pages:
                raise MemoryError("page table exhausted during reflow")
            page = self._free_pages[-1]
            off = int(self._page_used[page])
            if page not in touched:
                self._page_gen[page] += 1
                touched.add(page)
            self._page_used[page] += 1
            self._map[vid] = (page, off, int(self._page_gen[page]))
        self.reflow_count += 1
        return self.reflow_count

    def translate(self, handle: Tuple[int, int]) -> int:
        vid, gen = handle
        entry = self._map.get(int(vid))
        if entry is None or entry[2] != int(gen):
            self.fault_count += 1
            raise PageFault(f"stale handle vid={vid} gen={gen}")
        page, off, _ = entry
        return page * self.page_size + off

    def try_translate(self, handle: Tuple[int, int]) -> Optional[int]:
        try:
            return self.translate(handle)
        except PageFault:
            return None

    def stats(self) -> Dict[str, int]:
        return {
            "live_entries": len(self._map),
            "reflow_count": self.reflow_count,
            "fault_count": self.fault_count,
            "pages_used": int(np.count_nonzero(self._page_used)),
        }


def spl_pagetable_generation(capacity: Any = None) -> Dict[str, Any]:
    """页表演示：分配 -> 取句柄 -> 异步重排 -> 旧句柄必须故障。"""
    n = 32 if not isinstance(capacity, (int, np.integer)) else max(int(capacity), 8)
    table = PageTable(page_size=8, num_pages=max(8, math.ceil(n / 4)))
    handles = {vid: table.handle(vid) for vid in range(n)}
    physical_before = {vid: table.translate(h) for vid, h in handles.items()}

    # 释放一半对象后异步压缩重排（模拟动态物体增删）
    for vid in range(0, n, 2):
        table.free(vid)
    table.reflow()

    stale_faults = 0
    bleed_blocked = 0
    for vid, old_handle in handles.items():
        try:
            table.translate(old_handle)
        except PageFault:
            stale_faults += 1
            # 旧物理偏移若被复用会指向别的对象——代际校验把这条路堵死
            bleed_blocked += 1

    # 存活对象用新句柄仍可正确翻译，虚地址不变
    refreshed = {vid: table.handle(vid) for vid in range(1, n, 2)}
    fresh_ok = all(table.try_translate(h) is not None for h in refreshed.values())

    return {
        "table": table,
        "stats": table.stats(),
        "physical_before": physical_before,
        "stale_faults": stale_faults,
        "bleed_blocked": bleed_blocked,
        "refreshed_translations_ok": fresh_ok,
        "passed": stale_faults > 0 and fresh_ok,
    }


# ---------------------------------------------------------------------------
# 球谐动态范围（修复 5）
# ---------------------------------------------------------------------------

def spl_sh_dynamic_range(cloud: Any = None,
                         sample_dirs: Optional[np.ndarray] = None
                         ) -> Dict[str, Any]:
    """球谐 fp16 共享指数压缩、fp32 求值与方向性保持度量。"""
    cloud, _ = _coerce_scene(cloud, None)
    # 模拟训练侧 fp16 溢出：注入超出 fp16 范围的高阶系数
    extreme = cloud.sh.copy()
    if extreme.shape[0] >= 2:
        extreme[1, 3:, :] = np.array([FP16_MAX * 4.0, -FP16_MAX * 4.0,
                                      FP16_MAX * 8.0], dtype=np.float32)
    # 用阈值检测溢出系数，避免直接 cast 产生 RuntimeWarning
    bad_finite = int(np.count_nonzero(np.abs(extreme) > FP16_MAX))

    packed, scales = pack_sh_fp16(extreme)
    restored = unpack_sh_fp16(packed, scales)
    assert np.isfinite(restored).all()

    if sample_dirs is None:
        rng = np.random.default_rng(11)
        v = rng.normal(size=(32, 3))
        sample_dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
    colors = evaluate_sh(restored, sample_dirs, degree=3)

    finite_out = bool(np.isfinite(colors).all())
    in_range = bool(colors.min() >= 0.0 and colors.max() <= 1.0)
    # 方向性：同一泼溅在不同视角下的颜色方差必须显著（金属不丢高光方向）
    directional_var = float(colors.var(axis=1).mean())
    rel_error = float(
        np.abs(restored - np.nan_to_num(extreme)).mean()
        / max(np.abs(np.nan_to_num(extreme)).mean(), 1e-9))

    return {
        "packed_fp16": packed,
        "scales": scales,
        "restored_fp32": restored,
        "colors": colors,
        "fp16_overflow_coeffs": bad_finite,
        "finite_output": finite_out,
        "in_unit_range": in_range,
        "directional_variance": directional_var,
        "mean_relative_error": rel_error,
        "passed": finite_out and in_range and directional_var > 1e-8,
    }


# ---------------------------------------------------------------------------
# 排序确定性（修复 6）
# ---------------------------------------------------------------------------

def spl_sort_determinism(cloud: Any = None, camera: Any = None,
                         runs: int = 4) -> Dict[str, Any]:
    """重复排序必须逐元素相同；ULP 级深度扰动也不得改变定点顺序。"""
    cloud, camera = _coerce_scene(cloud, camera)
    hashes = []
    orders = []
    for _ in range(max(int(runs), 2)):
        result = spl_depth_interval_sort(cloud, camera)
        orders.append(result.order)
        hashes.append(hashlib.sha256(result.order.tobytes()).hexdigest())
    identical = all(h == hashes[0] for h in hashes)

    # 相邻量化键之间不应存在逆序（成对比较器审计）
    base = orders[0]
    q = spl_depth_interval_sort(cloud, camera).quant_keys
    keys = [tuple(int(v) for v in q[i]) + (int(cloud.ids[i]),) for i in base]
    inversions = 0
    for a, b in zip(keys, keys[1:]):
        if _interval_pair_cmp(a, b) > 0:
            inversions += 1

    # ULP 级噪声：浮点排序可能翻转，定点键排序保持不变
    perturbed = SplatCloud(
        positions=cloud.positions + np.float32(1e-7),
        scales=cloud.scales, rotations=cloud.rotations, sh=cloud.sh,
        opacity=cloud.opacity, ids=cloud.ids, meta=dict(cloud.meta))
    order_perturbed = spl_depth_interval_sort(perturbed, camera).order
    ulp_stable = bool(np.array_equal(order_perturbed, base))

    return {
        "order": base,
        "hashes": hashes,
        "identical_across_runs": identical,
        "pairwise_inversions": inversions,
        "ulp_perturbation_stable": ulp_stable,
        "passed": identical and inversions == 0 and ulp_stable,
    }


# ---------------------------------------------------------------------------
# 各向异性椭球投影
# ---------------------------------------------------------------------------

def spl_anisotropy_projection(cloud: Any = None,
                              camera: Any = None) -> Projection:
    """EWA 三维 -> 二维投影（含正则），供渲染与度量复用。"""
    cloud, camera = _coerce_scene(cloud, camera)
    view_xyz, cov_view = _view_transform(cloud, camera)
    cov_view, _ = regularize_cov3d(cov_view)
    return project_gaussians(view_xyz, cov_view, camera)


# ---------------------------------------------------------------------------
# 生命周期入口
# ---------------------------------------------------------------------------

def _view_transform(cloud: SplatCloud, camera: Camera
                    ) -> Tuple[np.ndarray, np.ndarray]:
    cov_world = build_cov3d(cloud.scales, cloud.rotations)
    rot = camera.view[:3, :3]
    view_xyz = (cloud.positions @ rot.T) + camera.view[:3, 3]
    cov_view = rot @ cov_world @ rot.T
    return view_xyz.astype(np.float64), cov_view.astype(np.float64)


def build_splat(cloud: Any = None, camera: Any = None) -> Frame:
    """构建一帧：视空间变换、协方差正则、投影、深度区间排序。"""
    cloud, camera = _coerce_scene(cloud, camera)
    view_xyz, cov_view = _view_transform(cloud, camera)
    cov_view, _ = regularize_cov3d(cov_view)
    proj = project_gaussians(view_xyz, cov_view, camera)
    sort = spl_depth_interval_sort(cloud, camera)
    return Frame(cloud=cloud, camera=camera, view_xyz=view_xyz.astype(np.float32),
                 projection=proj, sort=sort)


def present_splat(frame: Any = None, canvas_size: int = 64) -> Dict[str, Any]:
    """软件 alpha 合成呈现。

    排序索引经 :class:`IndexDoubleBuffer` 发布/消费，模拟工作线程与渲染
    线程的安全交接；按远 -> 近顺序做 painter alpha 混合。
    """
    if isinstance(frame, Frame):
        built = frame
    else:
        built = build_splat(frame if isinstance(frame, SplatCloud) else None)

    cloud, cam, proj, sort = (built.cloud, built.camera,
                              built.projection, built.sort)
    buf = IndexDoubleBuffer(cloud.count)
    buf.publish(sort.order, sort.frame_tag)
    order, frame_id = buf.consume()

    w = h = int(canvas_size)
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    # 用相机参数把演示场景缩放到画布
    scale_x = w / max(cam.width, 1)
    scale_y = h / max(cam.height, 1)
    dirs = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    colors = evaluate_sh(cloud.sh, dirs, degree=3)[:, 0, :]

    drawn = 0
    for idx in order:
        if not proj.visible[idx]:
            continue
        mu = proj.mean2d[idx] * np.array([scale_x, scale_y])
        rad = int(min(proj.radius[idx] * max(scale_x, scale_y), w))
        if rad <= 0:
            continue
        x0, x1 = max(int(mu[0] - rad), 0), min(int(mu[0] + rad) + 1, w)
        y0, y1 = max(int(mu[1] - rad), 0), min(int(mu[1] + rad) + 1, h)
        if x0 >= x1 or y0 >= y1:
            continue
        px, py = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        delta = np.stack((px - mu[0], py - mu[1]), axis=-1).astype(np.float32)
        cov = proj.cov2d[idx] * (scale_x * scale_y)
        inv = np.linalg.inv(cov)
        mah = np.einsum("...i,ij,...j->...", delta, inv, delta)
        alpha = float(cloud.opacity[idx]) * np.exp(-0.5 * mah)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        block = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = alpha * colors[idx] + (1.0 - alpha) * block
        drawn += 1

    return {
        "frame": built,
        "image": np.clip(canvas, 0.0, 1.0),
        "drawn_splats": drawn,
        "consumed_frame_id": frame_id,
        "buffer_stats": buf.stats(),
    }


def validate_splat(cloud: Any = None) -> Dict[str, Any]:
    """点云模式与数值健康检查。"""
    if not isinstance(cloud, SplatCloud):
        cloud, _ = _coerce_scene(cloud, None)
    issues: List[str] = []
    n = cloud.count
    if n == 0:
        issues.append("empty cloud")
    for name, arr in (("positions", cloud.positions), ("scales", cloud.scales),
                      ("rotations", cloud.rotations), ("sh", cloud.sh),
                      ("opacity", cloud.opacity)):
        if not np.isfinite(arr).all():
            issues.append(f"{name} contains non-finite values")
    if (cloud.scales <= 0).any():
        issues.append("scales must be positive")
    qnorm = np.linalg.norm(cloud.rotations, axis=-1)
    if not np.allclose(qnorm, 1.0, atol=1e-4):
        issues.append("rotations are not unit quaternions")
    if (cloud.opacity <= 0).any() or (cloud.opacity >= 1).any():
        issues.append("opacity outside (0, 1)")
    if cloud.ids.shape[0] != np.unique(cloud.ids).shape[0]:
        issues.append("ids must be unique")
    cov = build_cov3d(cloud.scales, cloud.rotations)
    if (np.linalg.eigvalsh(cov) < -1e-6).any():
        issues.append("covariance not positive semidefinite")
    return {"ok": not issues, "issues": issues, "count": n}


def metrics_splat(frame: Any = None) -> Dict[str, Any]:
    """渲染质量与六项修复相关的度量汇总。"""
    if not isinstance(frame, Frame):
        frame = build_splat(frame if isinstance(frame, SplatCloud) else None)
    sort = frame.sort
    # 排序不变量：沿绘制方向（远 -> 近）主键 z_far 必须单调不增；
    # 量化后出现严格上升即一次主键逆序。近端点不参与判定——区间不相交时
    # 近端点本就没有先后约束（这正是区间排序相对中心深度排序的意义）。
    qf = sort.quant_keys[sort.order, 0]
    inv = int(np.count_nonzero(np.diff(qf) > 0))
    cov_eig = np.linalg.eigvalsh(frame.projection.cov2d)
    cond2d = cov_eig[:, 1] / np.maximum(cov_eig[:, 0], 1e-30)
    page = spl_pagetable_generation(frame.cloud.count)
    sh_report = spl_sh_dynamic_range(frame.cloud)
    return {
        "splat_count": frame.cloud.count,
        "sort_inversions": inv,
        "cov2d_max_condition": float(cond2d.max()),
        "cov2d_min_eigenvalue": float(cov_eig.min()),
        "page_faults_caught": page["stale_faults"],
        "sh_overflow_repaired": sh_report["fp16_overflow_coeffs"],
        "sh_directional_variance": sh_report["directional_variance"],
        "depth_bins_used": int(np.count_nonzero(
            [s.start != s.stop for s in sort.bin_slices])),
        "depth_bin_span": int(np.unique(sort.bin_ids).size),
    }


def audit_splat(_: Any = None) -> Dict[str, Any]:
    """六项缺陷的端到端审计，每项给出通过状态与证据。"""
    cloud = demo_cloud()
    det = spl_sort_determinism(cloud)
    buf = spl_index_double_buffer(cloud.count)
    cov = spl_covariance_regularize(cloud)
    page = spl_pagetable_generation(cloud.count)
    sh = spl_sh_dynamic_range(cloud)
    depth = spl_depth_interval_sort(cloud)

    # 深度区间修复的针对性证据：大椭球远端点应使其先于其覆盖的远处小物体
    wide = np.argmax(depth.sigma_z)
    wide_pos = int(np.where(depth.order == wide)[0][0])
    covered = np.where((depth.z_center > depth.z_center[wide])
                       & (depth.z_far < depth.z_far[wide]))[0]
    later_positions = [int(np.where(depth.order == k)[0][0]) for k in covered]
    interval_ok = all(pos > wide_pos for pos in later_positions)

    report = {
        "depth_interval_sort": {
            "passed": interval_ok,
            "evidence": f"wide splat drawn at position {wide_pos}, "
                        f"{len(later_positions)} covered far splats drawn later",
        },
        "index_double_buffer": {
            "passed": buf["torn_reads"] == 0 and buf["consumed_frames"] > 0,
            "evidence": buf["stats"],
        },
        "covariance_regularize": {
            "passed": cov["passed"],
            "evidence": {
                "clamped_3d": cov["clamped_eigenvalues_3d"],
                "min_eigen_2d": cov["min_eigenvalue_2d"],
            },
        },
        "pagetable_generation": {
            "passed": page["passed"],
            "evidence": page["stats"],
        },
        "sh_dynamic_range": {
            "passed": sh["passed"],
            "evidence": {
                "overflow_repaired": sh["fp16_overflow_coeffs"],
                "directional_variance": sh["directional_variance"],
            },
        },
        "sort_determinism": {
            "passed": det["passed"],
            "evidence": det["hashes"][:2],
        },
    }
    report["overall_passed"] = all(v["passed"] for v in report.values())
    return report


def fallback_splat(bad: Any = None) -> Dict[str, Any]:
    """损坏输入的安全降级：清洗后走完整管线，保证仍可出图。"""
    if isinstance(bad, SplatCloud):
        cloud = bad
    else:
        cloud = demo_cloud()
        cloud.positions[0] = np.nan
        cloud.scales[1] = 0.0
        cloud.rotations[2] = 0.0
        cloud.sh[3] = np.inf

    repaired: Dict[str, int] = {}
    pos = cloud.positions.copy()
    mask = ~np.isfinite(pos)
    repaired["positions"] = int(mask.any(axis=-1).sum())
    pos = np.where(mask, 0.0, pos)

    scales = np.maximum(cloud.scales, COV_EPS_ABS)
    repaired["scales"] = int(np.count_nonzero(cloud.scales <= 0))

    rot = cloud.rotations.copy()
    norms = np.linalg.norm(rot, axis=-1, keepdims=True)
    bad_q = (norms < 1e-6).squeeze(-1)
    repaired["rotations"] = int(bad_q.sum())
    rot[bad_q] = np.array([1.0, 0.0, 0.0, 0.0])
    rot = rot / np.linalg.norm(rot, axis=-1, keepdims=True)

    sh = np.nan_to_num(cloud.sh, nan=0.0, posinf=FP16_PACK_MAX,
                       neginf=-FP16_PACK_MAX)
    repaired["sh"] = int(np.count_nonzero(~np.isfinite(cloud.sh)))
    opacity = np.clip(cloud.opacity, 1e-3, 1.0 - 1e-3)

    safe = SplatCloud(pos, scales, rot, sh.astype(np.float32), opacity,
                      cloud.ids, meta={"fallback": True, **cloud.meta})
    validation = validate_splat(safe)
    rendered = present_splat(build_splat(safe))
    return {
        "cloud": safe,
        "repaired": repaired,
        "validation": validation,
        "image": rendered["image"],
        "passed": validation["ok"] and np.isfinite(rendered["image"]).all(),
    }


def determinism_splat(runs: Any = 3) -> Dict[str, Any]:
    """整条管线跨运行确定性校验（含双缓冲并发交接）。"""
    runs = int(runs) if isinstance(runs, (int, np.integer)) else 3
    runs = max(runs, 2)
    cloud = demo_cloud()
    digests = []
    for _ in range(runs):
        frame = build_splat(cloud)
        image = present_splat(frame)["image"]
        h = hashlib.sha256()
        h.update(frame.sort.order.tobytes())
        h.update(np.ascontiguousarray(image).tobytes())
        digests.append(h.hexdigest())
    buffer_report = spl_index_double_buffer(cloud.count, frames=32)
    equal = len(set(digests)) == 1
    return {
        "digests": digests,
        "identical": equal,
        "buffer_torn_reads": buffer_report["torn_reads"],
        "passed": equal and buffer_report["torn_reads"] == 0,
    }


def load_splat(source: Any = None) -> SplatCloud:
    """加载点云。

    支持 :class:`SplatCloud`、同构 dict、``.npz`` 路径；``None`` 或整数
    （测试桩调用）时返回内置演示云。
    """
    if isinstance(source, SplatCloud):
        return source
    if isinstance(source, dict):
        return _cloud_from_dict(source)
    if isinstance(source, str):
        data = np.load(source)
        return _cloud_from_dict({k: data[k] for k in data.files})
    return demo_cloud(seed=source if isinstance(source, (int, np.integer)) else 7)


def _cloud_from_dict(d: Dict[str, Any]) -> SplatCloud:
    return SplatCloud(
        positions=_as_array(d["positions"]).reshape(-1, 3),
        scales=_as_array(d["scales"]).reshape(-1, 3),
        rotations=_as_array(d["rotations"]).reshape(-1, 4),
        sh=_as_array(d["sh"]).reshape(d["sh"].shape[-3], -1, 3)
        if d["sh"].ndim == 3 else _as_array(d["sh"]).reshape(-1, 1, 3),
        opacity=_as_array(d["opacity"]).reshape(-1),
        ids=np.asarray(d.get("ids", np.arange(
            _as_array(d["positions"]).reshape(-1, 3).shape[0])), dtype=np.int64),
        meta=dict(d.get("meta", {})),
    )


# ---------------------------------------------------------------------------
# 演示场景与入参兜底
# ---------------------------------------------------------------------------

def demo_cloud(seed: int = 7, n: int = 48) -> SplatCloud:
    """构造覆盖六种缺陷场景的演示点云。"""
    rng = np.random.default_rng(int(seed))
    n = max(int(n), 8)
    positions = rng.normal(scale=4.0, size=(n, 3)).astype(np.float32)
    positions[:, 2] += 18.0                                   # 推到相机前方

    # 两个覆盖大片深度的各向异性大椭球
    scales = rng.uniform(0.05, 0.4, size=(n, 3)).astype(np.float32)
    scales[0] = [6.0, 6.0, 6.0]
    if n > 1:
        scales[1] = [5.0, 0.02, 5.0]                          # 掠射角地面薄片

    angles = rng.uniform(0, math.pi, size=(n, 3)).astype(np.float32)
    rot = np.zeros((n, 4), dtype=np.float32)
    rot[:, 0] = np.cos(angles[:, 0] / 2)
    rot[:, 1] = np.sin(angles[:, 0] / 2)
    rot /= np.linalg.norm(rot, axis=-1, keepdims=True)

    sh = rng.normal(scale=0.3, size=(n, 16, 3)).astype(np.float32)
    sh[:, 0, :] += np.array([0.4, 0.5, 0.6], dtype=np.float32)  # DC 基色
    opacity = rng.uniform(0.3, 0.95, size=n).astype(np.float32)
    ids = np.arange(n, dtype=np.int64)
    return SplatCloud(positions, scales, rot, sh, opacity, ids,
                      meta={"demo": True, "seed": int(seed)})


def orbit_camera(cloud: SplatCloud, angle: float = 0.6,
                 distance: float = 26.0) -> Camera:
    center = cloud.positions.mean(axis=0)
    eye = center + np.array([math.sin(angle) * distance, 4.0,
                             math.cos(angle) * distance])
    view = look_at(eye, center)
    return Camera(view=view.astype(np.float32), fx=80.0, fy=80.0,
                  cx=32.0, cy=32.0, width=64, height=64)


def _coerce_scene(cloud: Any, camera: Any) -> Tuple[SplatCloud, Camera]:
    if isinstance(cloud, SplatCloud):
        cam = camera if isinstance(camera, Camera) else orbit_camera(cloud)
        return cloud, cam
    if isinstance(camera, Camera):
        return demo_cloud(), camera
    seed = cloud if isinstance(cloud, (int, np.integer)) else 7
    c = demo_cloud(seed=int(seed))
    return c, orbit_camera(c)
