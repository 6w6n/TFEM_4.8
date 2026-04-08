import sys
import numpy as np
from pathlib import Path

# 导入我们的核心功能模块
import data_io
import signal_processing
import visualization as vis
from signal_processing import overlapped_coherent_stacking_fft

def get_window_selection():
    """
    抽取出的通用窗函数选择菜单。
    支持 7 种窗函数，包括自定义广义余弦窗。
    """
    print("\n👉 请选择要施加的窗函数:")
    print("  [1] Rect (矩形,全透光) [2] Hann (汉宁)      [3] Hamming (汉明)")
    print("  [4] Blackman         [5] Gaussian (高斯)  [6] Tukey (图基)")
    print("  [7] Custom Cosine (自定义广义余弦窗)")
    win_choice = input("请输入编号 [默认2]: ").strip() or '2'
    win_map = {'1': 'rect', '2': 'hann', '3': 'hamming', '4': 'blackman', '5': 'gaussian', '6': 'tukey',
               '7': 'custom_cosine'}
    win_type = win_map.get(win_choice, 'hann')
    win_params = None

    # 解析不同窗的参数
    if win_type == 'gaussian':
        win_params = float(input("  请输入 Gaussian 标准差 (默认 50.0): ").strip() or 50.0)
    elif win_type == 'tukey':
        win_params = float(input("  请输入 Tukey Alpha 比例 (默认 0.25): ").strip() or 0.25)
    elif win_type == 'custom_cosine':
        print("  💡 提示: 汉宁窗(0.5, 0.5) | 汉明窗(0.54, 0.46) | 布莱克(0.42, 0.5, 0.08)")
        coeff_str = input("  请输入 a_k 系数，用逗号分隔 (默认 0.5, 0.5): ").strip()
        if coeff_str:
            win_params = [float(x.strip()) for x in coeff_str.split(',')]
        else:
            win_params = [0.5, 0.5]

    return win_type, win_params


def main():
    # ==========================================
    # 1. 全局配置区
    # ==========================================
    tx_filepath = r"D:\资料包\时频电磁\测试数据\current\07-14\C016ST01.DAT"
    rx_filepath = r"D:\资料包\时频电磁\测试数据\data\0714\C016ST511.dat"

    print("\n🚀 欢迎使用 TFEM 时频电磁数据处理平台 🚀")
    print(f"[*] 默认发射机文件: {tx_filepath}")
    print(f"[*] 默认接收机文件: {rx_filepath}")

    # ==========================================
    # 2. 交互式控制主循环
    # ==========================================
    while True:
        print("\n" + "=" * 48)
        print("                📊 主 要 功 能 菜 单                ")
        print("=" * 48)
        print("  1. 时频数据导出 (长序列直接FFT)")
        print("  2. 叠加傅里叶变换-时域 (先时域波形平均 -> 后1次FFT)")
        print("  3. 叠加傅里叶变换-频域 (先全员FFT -> 后复数平均压制噪声)")
        print("  4. [交互] 查看时域波形")
        print("  5. [交互] 查看全频段频谱 (自然数坐标)")
        print("  6. [测试] 不叠加，直接加窗长序列 FFT")
        print("  7. [测试] 滑动窗口叠加 FFT (Welch法, 评估底噪地貌)")
        print("  8. [测试] 多窗口同步处理 (Multitaper法, 榨取短数据)")
        print("  9. [可视化] 观察时域波形加窗前后的真实对比 (含防泄露机制)")
        print(" 10. [测试] 截取长序列指定时段做 FFT (局部精细分析)  <-- [新增]")
        print(" 11. [测试] 周期倍数滑动窗  <-- [新增]")
        print("  0. 退出系统")
        print("=" * 48)

        choice = input("👉 请输入操作对应的数字 [0-11]: ").strip()

        # ---------------------------------------------------------
        if choice == '1':
            print("\n>>> 正在执行: [1] 时频数据导出并进行单周期FFT...")
            data_io.process_and_export_all_data(tx_filepath, rx_filepath)

        # ---------------------------------------------------------
        elif choice == '2':
            print("\n>>> 正在执行: [2] 叠加傅里叶变换 - 时域...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            cyc_num = int(rx_header['Isw'][60 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len

            user_f0 = input(f"👉 请输入发射基频 (直接回车使用 {theory_f0:.4f} Hz): ").strip()
            f0 = theory_f0 if not user_f0 else float(user_f0)

            print("\n👉 请选择数据切分叠加的方式: [1]不切分(1段)  [2]切分为2段  [4]切分为4段  [10]切分为10段")
            seg_choice = input("请输入段数编号 [默认1]: ").strip() or '1'
            num_segments = int(seg_choice) if seg_choice in ['1', '2', '4', '10'] else 1

            # 调用通用窗函数菜单
            win_type, win_params = get_window_selection()

            stacked_waves_list, chunk_num = signal_processing.time_domain_stacking_segments(
                time_series, cyc_len, cyc_num, num_segments=num_segments
            )

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            labels = [f"段 {i + 1} (包含 {chunk_num} 个循环)" for i in range(num_segments)]

            freqs = None
            spectrum_list = []
            for wave in stacked_waves_list:
                # 传递通用菜单解析好的窗函数参数
                f, s = signal_processing.fft_short(wave, rx_sr, window_type=win_type, window_params=win_params)
                if freqs is None: freqs = f
                spectrum_list.append(s)

            print(f"[√] 已完成 {num_segments} 段时域相干叠加计算 (Win: {win_type})！正在出图...")

            vis.plot_multi_waveform(
                stacked_waves_list,
                title=f"Time-Domain Coherent Stacking - Ch {ch_idx + 1} ({ch_name})",
                labels=labels,
                ylim=[-1000, 5000]
            )

            vis.plot_multi_analyzed_spectrum(
                freqs_fft=freqs, yf_list=spectrum_list, fundamental_freq=f0, num_harmonics=15,
                title=f"Spectrum (Time-Domain Stack | Win: {win_type.capitalize()}) - Ch {ch_idx + 1}",
                labels=labels
            )

        # ---------------------------------------------------------
        elif choice == '3':
            print("\n>>> 正在执行: [3] 叠加傅里叶变换 - 频域...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            cyc_num = int(rx_header['Isw'][60 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len

            user_f0 = input(f"👉 请输入发射基频 (直接回车使用 {theory_f0:.4f} Hz): ").strip()
            f0 = theory_f0 if not user_f0 else float(user_f0)

            print("\n👉 请选择数据切分叠加的方式: [1]不切分(1段)  [2]切分为2段  [4]切分为4段  [10]切分为10段")
            seg_choice = input("请输入段数编号 [默认1]: ").strip() or '1'
            num_segments = int(seg_choice) if seg_choice in ['1', '2', '4', '10'] else 1

            # 调用通用窗函数菜单
            win_type, win_params = get_window_selection()

            # 传递通用菜单解析好的窗函数参数
            freqs_stacked, spectrum_list, chunk_num = signal_processing.fft_freq_stacking_segments(
                time_series, rx_sr, cyc_len, cyc_num, window_type=win_type, window_params=win_params,
                num_segments=num_segments
            )

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            labels = [f"段 {i + 1} (包含 {chunk_num} 个循环)" for i in range(num_segments)]

            print(f"[√] 已完成 {num_segments} 段频域相干复数叠加 (Win: {win_type})！正在出图...")

            vis.plot_multi_analyzed_spectrum(
                freqs_fft=freqs_stacked, yf_list=spectrum_list, fundamental_freq=f0, num_harmonics=15,
                title=f"Spectrum (Freq-Domain Stack | Win: {win_type.capitalize()}) - Ch {ch_idx + 1}",
                labels=labels
            )

        # ---------------------------------------------------------
        elif choice == '4':
            print("\n>>> 开启交互式时域查看器...")
            inp = input("👉 要查看哪一端的时域数据 [T/R]: ").strip().upper()
            if inp == 'T':
                stem = Path(tx_filepath).stem
                ts_dir = Path(tx_filepath).parent / f"{stem}_Timeseries"
                vis.interactive_time_viewer(ts_dir, stem)
            elif inp == 'R':
                stem = Path(rx_filepath).stem
                ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"
                vis.interactive_time_viewer(ts_dir, stem)
            else:
                print("❌ 输入无效！")

        # ---------------------------------------------------------
        elif choice == '5':
            print("\n>>> 开启交互式频域查看器...")
            inp = input("👉 要查看哪一端的频谱数据 [T/R]: ").strip().upper()
            if inp == 'T':
                stem = Path(tx_filepath).stem
                fs_dir = Path(tx_filepath).parent / f"{stem}_FreqSeries"
                vis.interactive_freq_viewer(fs_dir, stem)
            elif inp == 'R':
                stem = Path(rx_filepath).stem
                fs_dir = Path(rx_filepath).parent / f"{stem}_FreqSeries"
                vis.interactive_freq_viewer(fs_dir, stem)
            else:
                print("❌ 输入无效！")

        # ---------------------------------------------------------
        elif choice == '6':
            print("\n>>> 正在执行: [6] 测试 - 不叠加，直接加窗长序列 FFT...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            # 去直流偏置，防止全长 FFT 零频泄漏
            time_series = time_series - np.mean(time_series)

            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len

            user_f0 = input(f"👉 请输入发射基频 (直接回车使用 {theory_f0:.4f} Hz): ").strip()
            f0 = theory_f0 if not user_f0 else float(user_f0)

            # 调用通用窗函数菜单
            win_type, win_params = get_window_selection()

            print(f"  [>] 原始序列总点数: {len(time_series)} 点")
            param_str = f", 参数={win_params}" if win_params else ""
            print(f"  [>] 正在应用 {win_type.capitalize()} 窗{param_str} 并执行全长 FFT...")

            # 调用底层引擎
            freqs, amplitude = signal_processing.long_fft_with_window(
                time_series, rx_sr, window_type=win_type, window_params=win_params
            )

            print("[√] 计算完成！正在出图...")

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            title_text = f"Unstacked Long-Sequence FFT (Win: {win_type.capitalize()}) - Ch {ch_idx + 1} ({ch_name})"

            vis.plot_analyzed_spectrum(
                freqs_fft=freqs, yf_fft=amplitude, fundamental_freq=f0,
                num_harmonics=15, title=title_text
            )

        # ---------------------------------------------------------
        elif choice == '7':
            print("\n>>> 正在执行: [7] 滑动窗口叠加 FFT (Welch法) 测试...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len

            print(f"\n[ℹ] 当前周期单循环长度(cyc_len)为: {cyc_len} 点, 总数据长度: {len(time_series)} 点")
            w_size_input = input(f"👉 请输入滑动窗口大小 (采样点数，回车默认使用单循环长度 {cyc_len}): ").strip()
            window_size = int(w_size_input) if w_size_input else cyc_len

            overlap_input = input("👉 请输入重叠率 (0.0 到 0.99 之间，例如 0.5 代表 50%，回车默认 0.5): ").strip()
            overlap_ratio = float(overlap_input) if overlap_input else 0.5

            # 调用通用窗函数菜单
            win_type, win_params = get_window_selection()

            print("\n[>] 正在启动底层滑动窗口计算引擎...")
            freqs, amplitude = signal_processing.sliding_window_fft_stacking(
                time_series, rx_sr, window_size=window_size, overlap_ratio=overlap_ratio,
                window_type=win_type, window_params=win_params
            )

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            title_text = f"Sliding Window Stacking (Win={window_size}, Overlap={overlap_ratio:.2f}) - Ch {ch_idx + 1}"

            vis.plot_analyzed_spectrum(
                freqs_fft=freqs, yf_fft=amplitude, fundamental_freq=theory_f0,
                num_harmonics=15, title=title_text
            )

        # ---------------------------------------------------------
        elif choice == '8':
            print("\n>>> 正在执行: [8] 多窗口同步处理 (Multitaper法) 测试...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len

            # 截取前 4 个循环作为短数据测试
            test_length = min(len(time_series), cyc_len * 4)
            segment_for_test = time_series[:test_length]

            print(f"\n[ℹ] 已截取数据前 {test_length} 点 (约 4 个基频周期) 作为单段短数据输入。")

            nw_input = input("👉 请输入 NW 参数 (时间-半带宽乘积, 推荐 2.5, 3.0, 4.0, 回车默认 3.0): ").strip()
            NW = float(nw_input) if nw_input else 3.0

            print(f"\n[>] 正在启动多窗法 (Multitaper) 计算引擎, 预设 NW={NW}...")
            freqs, amplitude = signal_processing.multitaper_fft_single_segment(
                segment_for_test, rx_sr, NW=NW
            )

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            title_text = f"Multitaper Spectrum (NW={NW}, Segment={test_length} pts) - Ch {ch_idx + 1}"

            vis.plot_analyzed_spectrum(
                freqs_fft=freqs, yf_fft=amplitude, fundamental_freq=theory_f0,
                num_harmonics=15, title=title_text
            )

        # ---------------------------------------------------------
        elif choice == '9':
            print("\n>>> 正在执行: [9] 可视化 - 观察时域波形加窗前后的真实对比...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])

            print(f"\n[ℹ] 当前周期单循环长度(cyc_len)为: {cyc_len} 点")
            test_len_input = input(f"👉 请输入要截取观察的点数 (直接回车默认使用 {cyc_len}): ").strip()
            test_len = int(test_len_input) if test_len_input else cyc_len

            segment = time_series[:test_len]

            # 去除直流偏置
            segment_clean = segment - np.mean(segment)

            # 调用通用窗函数菜单
            win_type, win_params = get_window_selection()

            # 【核心步骤】：调用底层引擎单独获取窗函数数组
            window, _ = signal_processing.get_window_and_correction(test_len, window_type=win_type,
                                                                    window_params=win_params)

            # 逐元素相乘，生成加窗后的信号
            windowed_segment = segment_clean * window

            # 视觉优化：将窗函数的最大值缩放到与原始波形对齐，作为蓝色包络线
            max_amp = np.max(np.abs(segment_clean))
            window_scaled = window * max_amp

            print(f"[√] 加窗处理完成！正在出图对比...")

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            vis.plot_multi_waveform(
                [segment_clean, windowed_segment, window_scaled],
                title=f"Time-Domain Windowing Effect ({win_type.capitalize()}) - Ch {ch_idx + 1} ({ch_name})",
                labels=[
                    "1. Original Clean Signal (灰色: 原始去直流波形)",
                    "2. Windowed Signal (红色: 实际送入FFT的加窗波形)",
                    f"3. {win_type.capitalize()} Window Shape (蓝色: 窗函数外壳边界)"
                ],
                line_colors=['#cccccc', '#FF0000', '#0000FF']
            )
        # ---------------------------------------------------------
        elif choice == '10':
            print("\n>>> 正在执行: [10] 测试 - 截取长序列指定时段做 FFT...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"

            try:
                p_idx = int(input("👉 请输入要测试的周期号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue

            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue

            # 读取数据
            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]

            # 获取头文件信息和采样率
            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len

            # ================= 新增：交互式截取时间段 =================
            total_time = len(time_series) / rx_sr
            print(f"\n[ℹ] 当前数据总长度: {len(time_series)} 点 (折合时长约 {total_time:.3f} 秒)")
            print(f"    采样率: {rx_sr} Hz, 单周期理论长度: {cyc_len} 点")

            try:
                t_start_input = input(f"👉 请输入截取【起点】时间 (秒) [回车默认 0.0]: ").strip()
                t_start = float(t_start_input) if t_start_input else 0.0

                t_end_input = input(f"👉 请输入截取【终点】时间 (秒) [回车默认 {total_time:.3f}]: ").strip()
                t_end = float(t_end_input) if t_end_input else total_time
            except ValueError:
                print("❌ 时间输入无效，请输入数字！")
                continue

            # 将时间转换为数组索引
            start_idx = max(0, int(t_start * rx_sr))
            end_idx = min(len(time_series), int(t_end * rx_sr))

            if start_idx >= end_idx:
                print("❌ 错误：截取起点必须小于终点！")
                continue

            # 切片提取指定数据段
            segment = time_series[start_idx:end_idx]
            actual_time_len = len(segment) / rx_sr
            print(f"  [>] 成功截取 {t_start:.3f}s 到 {t_end:.3f}s 的数据！")
            print(f"      共计 {len(segment)} 点 (实际时长 {actual_time_len:.3f} 秒)。")

            # 去除直流偏置，防止全长 FFT 零频泄漏淹没低频信号
            segment = segment - np.mean(segment)

            # 询问发射基频 (用于画图打点)
            user_f0 = input(f"👉 请输入发射基频 (直接回车使用理论值 {theory_f0:.4f} Hz): ").strip()
            f0 = theory_f0 if not user_f0 else float(user_f0)

            # ================= 调用已有底层引擎 =================
            # 调用你之前整合好的通用窗函数菜单
            win_type, win_params = get_window_selection()

            param_str = f", 参数={win_params}" if win_params else ""
            print(f"\n  [>] 正在应用 {win_type.capitalize()} 窗{param_str} 并执行局部序列 FFT...")

            # 复用功能 6 的底层长序列 FFT 函数
            freqs, amplitude = signal_processing.long_fft_with_window(
                segment, rx_sr, window_type=win_type, window_params=win_params
            )

            print("[√] 计算完成！正在出图...")

            ch_name = "Ex" if ch_idx == 0 else "Hz"
            title_text = f"Segmented FFT ({t_start:.2f}s - {t_end:.2f}s | Win: {win_type.capitalize()}) - Ch {ch_idx + 1} ({ch_name})"

            # 调用可视化模块
            vis.plot_analyzed_spectrum(
                freqs_fft=freqs, yf_fft=amplitude, fundamental_freq=f0,
                num_harmonics=15, title=title_text
            )

        # ---------------------------------------------------------
        elif choice == '11':
            print("\n>>> 正在执行: [11] 高级重叠相干叠加 FFT...")
            stem = Path(rx_filepath).stem
            ts_dir = Path(rx_filepath).parent / f"{stem}_Timeseries"
            # 1. 交互获取并读取目标数据文件
            try:
                p_idx = int(input("👉 请输入要测试的周期号/频点号 (例如 1): ").strip())
                ch_idx = int(input("👉 请输入要处理的通道号 (例如 0 或 1): ").strip())
            except ValueError:
                print("❌ 输入无效，请输入整数！")
                continue
            target_file = ts_dir / f"{stem}_#Period={p_idx:02d}_Timeseries.txt"
            if not target_file.exists():
                print(f"❌ 找不到文件: {target_file}")
                continue
            # 读取时序数据并去除直流偏置
            data = np.loadtxt(target_file, skiprows=2)
            time_series = data[:, ch_idx]
            time_series = time_series - np.mean(time_series)
            # 2. 获取头文件信息、采样率和理论基频
            rx_header, _, _, rx_sr, _ = data_io.read_age_binary(rx_filepath)
            cyc_len = int(rx_header['Isw'][30 + (p_idx - 1)])
            theory_f0 = rx_sr / cyc_len
            # 询问发射基频 (默认使用理论值)
            user_f0 = input(f"👉 请输入发射基频 (直接回车使用理论值 {theory_f0:.4f} Hz): ").strip()
            f0 = theory_f0 if not user_f0 else float(user_f0)
            # 3. 选择窗函数
            win_type, win_params = get_window_selection()
            # 4. 交互获取高级叠加参数
            win_c_str = input(f"👉 窗口包含几个基频周期? (建议 5-10 换取高分辨率) [默认 5]: ").strip()
            win_c = int(win_c_str) if win_c_str else 5
            step_c_str = input(f"👉 每次滑动几个周期? (强烈建议 1，保持最大重叠率) [默认 1]: ").strip()
            step_c = int(step_c_str) if step_c_str else 1
            print(f"\n[>] 正在执行高级重叠相干叠加 (Win={win_c}T, Step={step_c}T | 窗函数: {win_type})...")
            # 5. 调用核心引擎 (假设函数存放在 signal_processing 模块中)
            try:
                freqs, amplitude, phase, slices = signal_processing.overlapped_coherent_stacking_fft(
                    time_series, rx_sr, f0,
                    win_cycles=win_c, step_cycles=step_c,
                    window_type=win_type, alpha=0.2
                )
                print(f"[√] 计算完成！共融合了 {slices} 个数据切片。正在出图...")
                # 6. 调用可视化出图
                ch_name = "Ex" if ch_idx == 0 else "Hz"
                title_text = f"Overlapped Coherent Stack (Win={win_c}T, Step={step_c}T | {win_type.capitalize()}) - Ch {ch_idx + 1} ({ch_name})"
                vis.plot_analyzed_spectrum(
                    freqs_fft=freqs, yf_fft=amplitude, fundamental_freq=f0,
                    num_harmonics=15, title=title_text
                )
            except Exception as e:
                print(f"❌ 计算过程中发生错误: {e}")
        # ---------------------------------------------------------
        elif choice == '0':
            print("\n👋 感谢使用，系统已退出！")
            sys.exit(0)

        else:
            print("\n❌ 错误: 无效的输入，请输入 0 到 9 之间的数字！")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 强制中断，系统已退出！")
        sys.exit(0)