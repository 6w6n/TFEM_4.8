import numpy as np
from scipy.signal import get_window
import scipy.signal as sig
from scipy.signal.windows import dpss


def get_window_and_correction(N, window_type='rect', window_params=None):
    """
    生成窗函数并计算能量补偿系数。
    """
    window_type = window_type.lower()

    # 1. 矩形窗 (全透光)
    if window_type in ['rect', 'boxcar']:
        w = np.ones(N)

    # 2. 图基窗 Tukey
    elif window_type == 'tukey':
        alpha = float(window_params) if window_params is not None else 0.5
        w = sig.windows.tukey(N, alpha=alpha)
        print(f"  [底层引擎] 已生成 Tukey 窗，当前 alpha = {alpha}")

    # 3. 高斯窗 Gaussian
    elif window_type == 'gaussian':
        std = float(window_params) if window_params is not None else 2.5
        w = sig.windows.gaussian(N, std=std)

    # ========================================================
    # 🌟 新增：4. 自定义广义余弦窗 (Custom Generalized Cosine)
    # ========================================================
    elif window_type == 'custom_cosine':
        # 如果用户没传参数，默认给一组汉宁窗的系数
        coeffs = window_params if window_params is not None else [0.5, 0.5]

        n = np.arange(N)
        w = np.zeros(N)

        # 按照公式 w(n) = sum( (-1)^k * a_k * cos(2*pi*k*n / (N-1)) ) 累加
        for k, a_k in enumerate(coeffs):
            term = ((-1) ** k) * a_k * np.cos(2 * np.pi * k * n / (N - 1))
            w += term

        print(f"  [底层引擎] 已生成自定义广义余弦窗，当前系数 a_k = {coeffs}")

    # 5. 其他普通窗函数 (Hann, Hamming, Blackman, Flattop 等)
    else:
        try:
            w = sig.get_window(window_type, N)
        except ValueError:
            print(f"  [警告] 未知窗函数 '{window_type}'，自动回退使用矩形窗 (Rect)。")
            w = np.ones(N)

    # 计算能量补偿系数 (相干增益的倒数)
    mean_w = np.mean(w)
    correction = 1.0 / mean_w if mean_w > 0 else 1.0

    return w, correction


# =====================================================================
# 修改 1: fft_no_stack (用于功能 2 的单周期 FFT)
# =====================================================================
def fft_no_stack(timeseries, sample_rate, window_type='hann', window_params=None):
    n_sam = timeseries.shape[-1]

    # 【核心临界点 1】：去直流偏置！把波形强行拉回 0 轴线
    timeseries_clean = timeseries - np.mean(timeseries, axis=-1, keepdims=True)

    w, corr = get_window_and_correction(n_sam, window_type, window_params)

    # 用去完直流的纯净交流波形来加窗
    windowed_ts = timeseries_clean * w
    yf_raw = np.fft.fft(windowed_ts, axis=-1)
    xf = np.fft.fftfreq(n_sam, 1.0 / sample_rate)

    yf = yf_raw * (2.0 / n_sam) * corr
    return xf, yf


# =====================================================================
# 2. 时域叠加 (支持将全长数据等分成多段，分别叠加)
# =====================================================================
def time_domain_stacking_segments(time_series, cyc_len, cyc_num, num_segments=1):
    chunk_cyc = cyc_num // num_segments
    stacked_waves = []

    for i in range(num_segments):
        start_idx = i * chunk_cyc * cyc_len
        end_idx = (i + 1) * chunk_cyc * cyc_len
        valid_data = time_series[start_idx:end_idx]
        matrix = valid_data.reshape((chunk_cyc, cyc_len))

        # 沿着列方向求平均，得到单周期波形
        stacked_wave = np.mean(matrix, axis=0)

        # 【新增修复】：在送去画图之前，先把这个单周期波形的直流偏置抽干！
        stacked_wave_clean = stacked_wave - np.mean(stacked_wave)

        stacked_waves.append(stacked_wave_clean)

    return stacked_waves, chunk_cyc


# =====================================================================
# 短序列 FFT (功能 2 用)
# =====================================================================
def fft_short(timeseries, sample_rate, window_type='rect', window_params=None):
    """
    对时域叠加后的单周期短序列进行 FFT。
    参数链已彻底打通，支持所有的自定义窗函数与参数。
    """
    # 【关键修复】：接收 window_params，并把它继续向下传给 fft_no_stack
    xf, yf = fft_no_stack(timeseries, sample_rate, window_type, window_params)
    return xf, np.abs(yf)


# =====================================================================
# 修改 2: fft_freq_stacking_segments (功能 3 的频域叠加)
# =====================================================================
def fft_freq_stacking_segments(time_series, sample_rate, cyc_len, cyc_num, window_type='rect', window_params=None,
                               num_segments=1):
    chunk_cyc = cyc_num // num_segments
    yf_stacked_list = []

    xf = np.fft.fftfreq(cyc_len, 1.0 / sample_rate)
    w, corr = get_window_and_correction(cyc_len, window_type, window_params)

    for i in range(num_segments):
        start_idx = i * chunk_cyc * cyc_len
        end_idx = (i + 1) * chunk_cyc * cyc_len
        valid_data = time_series[start_idx:end_idx]
        matrix = valid_data.reshape((chunk_cyc, cyc_len))

        # 【核心临界点 1】：矩阵每一行独立去直流
        matrix_clean = matrix - np.mean(matrix, axis=-1, keepdims=True)

        windowed_ts = matrix_clean * w
        yf_all_cycles = np.fft.fft(windowed_ts, axis=-1)
        yf_stacked_raw = np.mean(yf_all_cycles, axis=0)
        yf_stacked_list.append(yf_stacked_raw * (2.0 / cyc_len) * corr)

    return xf, yf_stacked_list, chunk_cyc


# =====================================================================
# 4. 加窗全长 FFT
# =====================================================================
def long_fft_with_window(time_series, sample_rate, window_type='hann', window_params=None):
    # 【关键修复】函数的括号里要加上 window_params=None
    # 并在调用 fft_no_stack 时继续把它传递下去
    freqs, yf_complex = fft_no_stack(time_series, sample_rate, window_type, window_params)
    return freqs, np.abs(yf_complex)


# =====================================================================
# 新增功能 [7]: 滑动窗口频域叠加 (Welch 法思想)
# =====================================================================
def sliding_window_fft_stacking(time_series, sample_rate, window_size, overlap_ratio=0.5, window_type='hann',
                                window_params=None):
    """
    通过滑动窗口切割长序列，分别加窗做FFT，最后在频域对幅值进行叠加平均。
    参数:
      - window_size: 滑动窗口的大小 (采样点数)
      - overlap_ratio: 重叠率 (0.0 到 0.99)
    """
    #计算时间序列总长度
    n_total = len(time_series)
    # 计算每次滑动的步长，如果算出来是 0，强制最低为 1
    step_size = max(1, int(window_size * (1 - overlap_ratio)))

    # 获取窗函数和补偿系数
    w, corr = get_window_and_correction(window_size, window_type, window_params)
    xf = np.fft.fftfreq(window_size, 1.0 / sample_rate)

    yf_stacked_abs = np.zeros(window_size)
    valid_chunks = 0

    # 滑动窗口循环
    for start_idx in range(0, n_total - window_size + 1, step_size):
        end_idx = start_idx + window_size
        segment = time_series[start_idx:end_idx]

        # 核心环节：去直流 -> 加窗 -> FFT
        segment_clean = segment - np.mean(segment)
        windowed_ts = segment_clean * w
        yf = np.fft.fft(windowed_ts)

        # 注意：滑动窗口在时域并没有完美对齐相位，所以不能直接叠加复数，必须叠加幅值或功率！
        yf_stacked_abs += np.abs(yf) * (2.0 / window_size) * corr
        valid_chunks += 1

    print(
        f"  [底层引擎] 滑动窗口完成: 窗长={window_size}, 重叠率={overlap_ratio * 100}%, 共切分并叠加了 {valid_chunks} 段数据。")

    if valid_chunks > 0:
        yf_stacked_abs /= valid_chunks

    return xf, yf_stacked_abs


# =====================================================================
# 新增功能 [8]: 多窗口处理单条数据 (Multitaper / 多窗谱分析)
# =====================================================================
def multitaper_fft_single_segment(time_series, sample_rate, NW=3.0):
    """
    对同一条数据片段，同时应用多个相互正交的 DPSS 窗，并在频域叠加。
    参数:
      - NW: 时间-半带宽乘积 (通常取 2, 2.5, 3, 4)。NW 越大，独立窗越多，方差越小，但主瓣变宽。
    """
    N = len(time_series)
    # 根据 NW 计算可用的正交窗数量 K
    K = int(2 * NW - 1)

    # 生成 K 个 DPSS 正交窗 (返回形状为 K 行 N 列)
    try:
        windows, _ = dpss(N, NW, K, return_ratios=True)
    except Exception as e:
        print(f"  [警告] DPSS 窗生成失败 ({e})，返回全零阵。")
        return np.fft.fftfreq(N, 1.0 / sample_rate), np.zeros(N)

    xf = np.fft.fftfreq(N, 1.0 / sample_rate)
    yf_stacked_abs = np.zeros(N)

    segment_clean = time_series - np.mean(time_series)

    for i in range(K):
        w = windows[i]

        # DPSS 窗的均值可能接近0（正负交替），这里做一种近似的能量补偿以保持幅值量级可视
        mean_w_abs = np.mean(np.abs(w))
        corr = 1.0 / mean_w_abs if mean_w_abs > 0 else 1.0

        windowed_ts = segment_clean * w
        yf = np.fft.fft(windowed_ts)

        # 在频域叠加幅值
        yf_stacked_abs += np.abs(yf) * (2.0 / N) * corr

    print(f"  [底层引擎] 多窗法(Multitaper)完成: NW={NW}, 自动生成了 {K} 个正交窗进行同步处理。")

    yf_stacked_abs /= K
    return xf, yf_stacked_abs


import numpy as np
from scipy.signal import get_window


def overlapped_coherent_stacking_fft(time_series, fs, f0, win_cycles=5, step_cycles=1, window_type='rect', alpha=0.2):
    """
    高级带重叠频域相干叠加 (Overlapped Coherent Stacking)

    参数:
    win_cycles: 窗口长度包含的基频周期数 (决定频率分辨率)
    step_cycles: 每次滑动的步长包含的周期数 (必须是整数，保证目标信号相干)
    """
    # 1. 物理时间计算
    T0 = 1.0 / f0
    win_duration = win_cycles * T0
    step_duration = step_cycles * T0

    # 窗口的实际采样点数 (四舍五入)
    win_pts = int(np.round(win_duration * fs))

    # 2. 生成窗函数
    if window_type == 'rect':
        w = np.ones(win_pts)
    elif window_type == 'tukey':
        w = get_window(('tukey', alpha), win_pts)
    else:
        w = get_window(window_type, win_pts)

    # 3. 准备频域累加器
    complex_sum = np.zeros(win_pts, dtype=complex)
    num_slices = 0

    # 计算能滑动的最大次数
    max_slices = int((len(time_series) / fs - win_duration) / step_duration) + 1
    xf = np.fft.fftfreq(win_pts, 1 / fs)

    for i in range(max_slices):
        # 理论上完美的截取起点时间
        ideal_start_time = i * step_duration

        # 离散数组中最近的实际采样点索引
        start_idx = int(np.round(ideal_start_time * fs))

        if start_idx + win_pts > len(time_series):
            break

        slice_data = time_series[start_idx: start_idx + win_pts]

        # 【核心黑科技：亚采样点相位纠正】
        # 计算实际切片时间与理论完美时间的时间差
        actual_start_time = start_idx / fs
        time_error = actual_start_time - ideal_start_time

        # 执行 FFT
        yf = np.fft.fft(slice_data * w)

        # 利用时移公式 e^(j*2*pi*f*dt) 在频域把这零点几个点的误差给补回来！
        phase_correction = np.exp(1j * 2 * np.pi * xf * time_error)
        yf_corrected = yf * phase_correction

        # 累加复数频谱 (目标信号同相相加，噪声乱相抵消)
        complex_sum += yf_corrected
        num_slices += 1

    if num_slices == 0:
        raise ValueError("数据长度不足以进行一次完整的窗口截取！")

    # 4. 求复数平均，并计算最终的物理幅值和相位
    yf_avg = complex_sum / num_slices

    # 【核心修正】：严格使用 2.0 / np.sum(w) 进行幅值恢复
    # np.sum(w) 完美包含了窗函数在时域“吃掉”的能量，能将振幅无损还原
    amp_spectrum = np.abs(yf_avg) * (2.0 / np.sum(w))
    # 提取相位 (弧度转角度)
    phase_spectrum = np.degrees(np.angle(yf_avg))

    # 取正半轴
    pos_mask = xf >= 0

    return xf[pos_mask], amp_spectrum[pos_mask], phase_spectrum[pos_mask], num_slices