import numpy as np
from scipy.fft import fft, ifft, fftshift, ifftshift
import matplotlib.pyplot as plt
from matplotlib import rcParams
import csv
import os
from datetime import datetime

rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False


def gaussian_pulse(t, t0, N):
    amplitude = N / t0
    return amplitude * np.exp(-(t / t0) ** 2)


def sech_pulse(t, t0, N):
    return N / t0 * 1.0 / np.cosh(t / t0)


def potential_none(t):
    return np.zeros_like(t)


def potential_harmonic(t, omega=1.0, V0=1.0):
    return V0 * (omega * t) ** 2


def potential_double_well(t, V0=1.0, a=2.0):
    return V0 * ((t / a) ** 2 - 1) ** 2


def potential_periodic(t, V0=0.5, k=2 * np.pi):
    return V0 * np.sin(k * t) ** 2


def potential_gaussian(t, V0=1.0, sigma=2.0):
    return -V0 * np.exp(-(t / sigma) ** 2)


def potential_barrier(t, V0=2.0, width=1.0):
    return V0 * np.exp(-((t) / (width / 2)) ** 20)


def potential_step(t, V0=1.0, t0=0.0):
    return np.where(t > t0, V0, 0.0)


def potential_custom(t):
    print("\n" + "=" * 60)
    print("自定义势阱函数 V(t)")
    print("=" * 60)
    print("支持的函数格式: sin, cos, exp, tanh, abs, sqrt, power")
    print("示例:")
    print("  V(t) = V0 * sin(omega * t)**2")
    print("  V(t) = V0 * exp(-(t/sigma)**2)")
    print("  V(t) = V0 * abs(t)")
    print("=" * 60)
    print("请输入势阱函数表达式 (使用变量 t):")
    print("  示例1: 2.0 * np.sin(3.0 * t)**2")
    print("  示例2: -1.0 * np.exp(-(t/1.5)**2)")
    print("  示例3: 0.5 * t**2 + 0.1 * t**4")
    print("=" * 60)

    while True:
        try:
            expr = input("V(t) = ").strip()
            if not expr:
                print("使用零势能")
                return np.zeros_like(t)

            V = eval(expr, {"__builtins__": {}},
                       {"np": np, "t": t, "sin": np.sin, "cos": np.cos,
                        "exp": np.exp, "tanh": np.tanh, "abs": np.abs,
                        "sqrt": np.sqrt, "pi": np.pi})
            V = np.asarray(V, dtype=float)
            if V.shape != t.shape:
                V = np.broadcast_to(V, t.shape).copy()
            print(f"势能范围: [{V.min():.4f}, {V.max():.4f}]")
            return V
        except Exception as e:
            print(f"表达式错误: {e}")
            print("请重新输入，或直接回车使用零势能")


POTENTIAL_PRESETS = {
    1: {"name": "零势能 (自由空间)", "func": potential_none, "kwargs": {}},
    2: {"name": "简谐势阱 V(t)=V₀(ωt)²", "func": potential_harmonic,
        "kwargs": {"omega": 1.0, "V0": 1.0}},
    3: {"name": "双势阱 V(t)=V₀((t/a)²-1)²", "func": potential_double_well,
        "kwargs": {"V0": 1.0, "a": 2.0}},
    4: {"name": "周期势 V(t)=V₀sin²(kt)", "func": potential_periodic,
        "kwargs": {"V0": 0.5, "k": 2 * np.pi}},
    5: {"name": "高斯势阱 V(t)=-V₀exp(-(t/σ)²)", "func": potential_gaussian,
        "kwargs": {"V0": 1.0, "sigma": 2.0}},
    6: {"name": "势垒 V(t)=V₀exp(-(2t/w)²⁰)", "func": potential_barrier,
        "kwargs": {"V0": 2.0, "width": 1.0}},
    7: {"name": "阶跃势 V(t)=V₀θ(t-t₀)", "func": potential_step,
        "kwargs": {"V0": 1.0, "t0": 0.0}},
    8: {"name": "自定义输入", "func": None, "kwargs": {}},
}


def select_potential(t):
    print("\n" + "=" * 60)
    print("选择势阱类型:")
    print("=" * 60)
    for key, val in POTENTIAL_PRESETS.items():
        print(f"  {key}. {val['name']}")
    print("=" * 60)

    while True:
        try:
            choice = int(input("请输入选项 (1-8): ").strip())
            if choice == 8:
                return potential_custom(t), "custom"
            elif choice in POTENTIAL_PRESETS:
                preset = POTENTIAL_PRESETS[choice]
                V = preset["func"](t, **preset["kwargs"])
                return V, preset["name"]
            else:
                print("无效选项，请重新输入")
        except ValueError:
            print("请输入数字")


def compute_energy(u, dt):
    return np.sum(np.abs(u) ** 2) * dt


def adaptive_step_size(u, dz, beta2, gamma, V, t, tolerance=1e-6):
    dt = t[1] - t[0]
    peak_intensity = np.max(np.abs(u) ** 2)
    V_max = np.max(np.abs(V)) if V is not None else 0.0

    dz_dispersion = np.pi / (2.0 * np.abs(beta2) *
                             np.max(np.abs(np.fft.fftfreq(len(t), d=dt))) ** 2)
    dz_nonlinear = 1.0 / (gamma * peak_intensity + V_max) if (peak_intensity > 0 or V_max > 0) else dz

    dz_optimal = min(dz_dispersion, dz_nonlinear) * 0.5

    if dz_optimal < dz * tolerance:
        dz_optimal = dz * tolerance

    return min(dz, dz_optimal)


def split_step_fourier(u0, t, z_max, dz, beta2, gamma, V=None, alpha=0.0,
                       use_adaptive=False, safety_factor=0.5,
                       max_step_ratio=10.0, min_step=1e-10):
    omega = 2 * np.pi * np.fft.fftfreq(len(t), d=(t[1] - t[0]))
    dt = t[1] - t[0]

    if V is None:
        V = np.zeros_like(t)

    u = u0.copy()
    z = 0.0
    z_list = [0.0]
    u_list = [u.copy()]
    dz_list = [dz]

    initial_energy = compute_energy(u, dt)
    energy_tolerance = 1e-3

    while z < z_max:
        if use_adaptive:
            dz_current = adaptive_step_size(u, dz, beta2, gamma, V, t)
            dz_current = max(min_step, min(dz_current, dz * max_step_ratio))
            dz_current = min(dz_current, z_max - z)
        else:
            dz_current = min(dz, z_max - z)

        linear_operator = np.exp(-0.5j * beta2 * omega ** 2 * dz_current)
        if alpha > 0:
            linear_operator *= np.exp(-alpha * dz_current / 2.0)

        u_half = ifft(linear_operator * fft(u))
        u_half = u_half * np.exp(1j * (gamma * np.abs(u_half) ** 2 + V) * dz_current)
        u_new = ifft(linear_operator * fft(u_half))

        if np.any(np.isnan(u_new)) or np.any(np.isinf(u_new)):
            print(f"警告: 在 z = {z:.6f} 处检测到 NaN 或 Inf，尝试减小步长...")
            if use_adaptive:
                dz_new = dz_current * 0.1
                if dz_new < min_step:
                    print(f"错误: 步长已达最小值 {min_step}，计算终止。")
                    break
                dz = dz_new
                continue
            else:
                print("建议启用自适应步长 (use_adaptive=True)")
                break

        current_energy = compute_energy(u_new, dt)
        energy_ratio = current_energy / initial_energy if initial_energy > 0 else 1.0

        if abs(energy_ratio - 1.0) > energy_tolerance:
            if use_adaptive:
                dz_current *= 0.5
                if dz_current < min_step:
                    print(f"警告: 能量守恒不满足 ({energy_ratio:.6f})，步长已达最小值。")
                    break
                continue
            else:
                print(f"警告: 能量守恒不满足，当前能量比 = {energy_ratio:.6f}")

        u = u_new
        z += dz_current
        z_list.append(z)
        u_list.append(u.copy())
        dz_list.append(dz_current)

    z_axis = np.array(z_list)
    u_all = np.array(u_list)

    return u_all, z_axis, np.array(dz_list)


def save_results_to_csv(t, z_axis, u_all, potential_name, filename=None):
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = potential_name.replace(" ", "_").replace("(", "").replace(")", "")
        filename = f"nlse_result_{safe_name}_{timestamp}.csv"

    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)

    intensity = np.abs(u_all) ** 2
    phase = np.unwrap(np.angle(u_all), axis=1)

    n_z = len(z_axis)
    n_t = len(t)

    with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        writer.writerow(["一维非线性薛定谔方程 (NLSE) 计算结果"])
        writer.writerow([f"势阱类型: {potential_name}"])
        writer.writerow([f"传播距离: z_max = {z_axis[-1]:.4f}"])
        writer.writerow([f"时间步数: {n_t}, 距离步数: {n_z}"])
        writer.writerow([])

        n_sample_z = min(50, n_z)
        z_indices = np.linspace(0, n_z - 1, n_sample_z, dtype=int)

        header = ["t"]
        for idx in z_indices:
            header.append(f"|u(z={z_axis[idx]:.3f},t)|²")
        writer.writerow(header)

        for i in range(n_t):
            row = [f"{t[i]:.6f}"]
            for idx in z_indices:
                row.append(f"{intensity[idx, i]:.8f}")
            writer.writerow(row)

        writer.writerow([])
        writer.writerow([])

        header_phase = ["t"]
        for idx in z_indices:
            header_phase.append(f"φ(z={z_axis[idx]:.3f},t)")
        writer.writerow(header_phase)

        for i in range(n_t):
            row = [f"{t[i]:.6f}"]
            for idx in z_indices:
                row.append(f"{phase[idx, i]:.8f}")
            writer.writerow(row)

    print(f"\n结果已保存到: {filepath}")
    return filepath


def save_comparison_csv(t, z_axis, results_dict, filename=None):
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"nlse_comparison_{timestamp}.csv"

    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)

    with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        writer.writerow(["NLSE 不同势阱对比结果"])
        writer.writerow([])

        header = ["t"]
        for name in results_dict:
            header.append(f"|u|² ({name})")
        writer.writerow(header)

        u_all_first = list(results_dict.values())[0][0]
        n_t = len(t)

        for i in range(n_t):
            row = [f"{t[i]:.6f}"]
            for name, (u_all, _, _) in results_dict.items():
                intensity = np.abs(u_all[-1]) ** 2
                row.append(f"{intensity[i]:.8f}")
            writer.writerow(row)

        writer.writerow([])
        writer.writerow(["峰值强度对比"])
        writer.writerow(["势阱类型", "初始峰值", "最终峰值", "变化率(%)"])
        for name, (u_all, _, _) in results_dict.items():
            peak_initial = np.max(np.abs(u_all[0]) ** 2)
            peak_final = np.max(np.abs(u_all[-1]) ** 2)
            change = 100 * (peak_final - peak_initial) / peak_initial if peak_initial > 0 else 0
            writer.writerow([name, f"{peak_initial:.6f}", f"{peak_final:.6f}", f"{change:.2f}"])

    print(f"对比结果已保存到: {filepath}")
    return filepath


def main():
    t_max = 50.0
    n_points = 2048
    t = np.linspace(-t_max, t_max, n_points, endpoint=False)

    t0 = 1.0
    beta2 = -1.0
    gamma = 1.0
    z_max = 50.0
    dz = 0.01
    N = 1.0

    pulse_type = 'sech'
    if pulse_type == 'gaussian':
        u0 = gaussian_pulse(t, t0, N)
    else:
        u0 = sech_pulse(t, t0, N)

    window = np.exp(-(t / (0.95 * t_max)) ** 20)
    u0 = u0 * window

    print(f"NLSE 参数:")
    print(f"  初始脉冲: {pulse_type}")
    print(f"  t0 = {t0}, beta2 = {beta2}, gamma = {gamma}")
    print(f"  孤子阶数 N = {N}")
    print(f"  传播距离 z_max = {z_max}, 初始步长 dz = {dz}")
    print(f"  时间窗口: [-{t_max}, {t_max}], 采样点: {n_points}")
    print(f"  自适应步长: 启用")

    print("\n是否对比多种势阱? (y/n):")
    compare = input().strip().lower()

    if compare == 'y':
        print("\n选择要对比的势阱 (用逗号分隔，如 1,2,3,5):")
        print("或输入 'all' 对比所有预设势阱")
        selection = input().strip().lower()

        if selection == 'all':
            selected_keys = [1, 2, 3, 4, 5, 6, 7]
        else:
            try:
                selected_keys = [int(x.strip()) for x in selection.split(",")]
            except ValueError:
                print("输入无效，默认对比零势能和简谐势阱")
                selected_keys = [1, 2]

        results_dict = {}

        for key in selected_keys:
            if key in POTENTIAL_PRESETS:
                preset = POTENTIAL_PRESETS[key]
                V = preset["func"](t, **preset["kwargs"])
                name = preset["name"]

                print(f"\n计算势阱: {name}")
                print(f"  势能范围: [{V.min():.4f}, {V.max():.4f}]")

                u_all, z_axis, dz_used = split_step_fourier(
                    u0, t, z_max, dz, beta2, gamma, V=V,
                    use_adaptive=True
                )

                results_dict[name] = (u_all, z_axis, dz_used)

                peak_initial = np.max(np.abs(u_all[0]) ** 2)
                peak_final = np.max(np.abs(u_all[-1]) ** 2)
                print(f"  初始峰值: {peak_initial:.6f}, 最终峰值: {peak_final:.6f}")

                save_results_to_csv(t, z_axis, u_all, name)

        save_comparison_csv(t, z_axis, results_dict)

        fig, axes = plt.subplots(len(selected_keys), 1,
                                 figsize=(12, 4 * len(selected_keys)),
                                 sharex=True)
        if len(selected_keys) == 1:
            axes = [axes]

        for ax, (name, (u_all, z_axis, _)) in zip(axes, results_dict.items()):
            im = ax.pcolormesh(t, z_axis, np.abs(u_all) ** 2,
                               shading='auto', cmap='viridis')
            ax.set_ylabel('z')
            ax.set_title(f'{name}')
            fig.colorbar(im, ax=ax)

        axes[-1].set_xlabel('t')
        plt.tight_layout()
        plt.savefig('nlse_comparison_evolution.png', dpi=150, bbox_inches='tight')
        plt.show()

        fig2, ax = plt.subplots(figsize=(10, 6))
        for name, (u_all, _, _) in results_dict.items():
            ax.plot(t, np.abs(u_all[-1]) ** 2, label=name)
        ax.plot(t, np.abs(u0) ** 2, 'k--', label='初始脉冲', alpha=0.5)
        ax.set_xlabel('t')
        ax.set_ylabel('|u|²')
        ax.set_title(f'z = {z_max} 处脉冲形状对比')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('nlse_comparison_final.png', dpi=150, bbox_inches='tight')
        plt.show()

    else:
        V, potential_name = select_potential(t)

        print(f"\n计算势阱: {potential_name}")
        print(f"  势能范围: [{V.min():.4f}, {V.max():.4f}]")

        u_all, z_axis, dz_used = split_step_fourier(
            u0, t, z_max, dz, beta2, gamma, V=V,
            use_adaptive=True
        )

        print(f"\n计算完成！")
        print(f"实际传播距离: {z_axis[-1]:.4f}")
        print(f"总步数: {len(z_axis) - 1}")
        print(f"平均步长: {np.mean(dz_used):.6f}")
        print(f"初始峰值强度: {np.max(np.abs(u_all[0]) ** 2):.6f}")
        print(f"最终峰值强度: {np.max(np.abs(u_all[-1]) ** 2):.6f}")

        dt = t[1] - t[0]
        initial_energy = compute_energy(u_all[0], dt)
        final_energy = compute_energy(u_all[-1], dt)
        print(f"能量守恒误差: {100 * abs(final_energy - initial_energy) / initial_energy:.4f}%")

        save_results_to_csv(t, z_axis, u_all, potential_name)

        fig, axes = plt.subplots(3, 2, figsize=(14, 15))

        ax1 = axes[0, 0]
        im1 = ax1.pcolormesh(t, z_axis, np.abs(u_all) ** 2,
                             shading='auto', cmap='viridis')
        ax1.set_xlabel('时间 t')
        ax1.set_ylabel('传播距离 z')
        ax1.set_title(f'脉冲强度演化 |u(z, t)|²\n{potential_name}')
        fig.colorbar(im1, ax=ax1)

        ax2 = axes[0, 1]
        im2 = ax2.pcolormesh(t, z_axis, np.unwrap(np.angle(u_all), axis=1),
                             shading='auto', cmap='RdBu_r')
        ax2.set_xlabel('时间 t')
        ax2.set_ylabel('传播距离 z')
        ax2.set_title('相位演化 φ(z, t)')
        fig.colorbar(im2, ax=ax2)

        ax3 = axes[1, 0]
        n_plot = min(6, len(z_axis))
        indices = np.linspace(0, len(z_axis) - 1, n_plot, dtype=int)
        for idx in indices:
            ax3.plot(t, np.abs(u_all[idx]) ** 2,
                     label=f'z = {z_axis[idx]:.2f}')
        ax3.set_xlabel('时间 t')
        ax3.set_ylabel('强度 |u|^2')
        ax3.set_title('不同传播距离的脉冲形状')
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.3)

        ax4 = axes[1, 1]
        ax4_twin = ax4.twinx()
        ax4_twin.plot(t, V, 'r--', alpha=0.5, label='V(t)')
        ax4_twin.set_ylabel('势能 V(t)', color='r')
        peak_intensity = np.max(np.abs(u_all) ** 2, axis=1)
        ax4.plot(z_axis, peak_intensity, 'b-', linewidth=1.5)
        ax4.set_xlabel('传播距离 z')
        ax4.set_ylabel('峰值强度 max(|u|^2)')
        ax4.set_title('峰值强度随传播距离的变化')
        ax4.grid(True, alpha=0.3)

        ax5 = axes[2, 0]
        ax5.plot(z_axis[1:], dz_used[1:], 'r.-', markersize=3)
        ax5.set_xlabel('传播距离 z')
        ax5.set_ylabel('步长 dz')
        ax5.set_title('自适应步长变化')
        ax5.grid(True, alpha=0.3)

        ax6 = axes[2, 1]
        energy = np.array([compute_energy(u, dt) for u in u_all])
        ax6.plot(z_axis, energy / initial_energy, 'g-', linewidth=1.5)
        ax6.set_xlabel('传播距离 z')
        ax6.set_ylabel('相对能量 E/E₀')
        ax6.set_title('能量守恒检查')
        ax6.set_ylim(0.9, 1.1)
        ax6.axhline(y=1.0, color='k', linestyle='--', alpha=0.5)
        ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('nlse_soliton_evolution.png', dpi=150, bbox_inches='tight')
        plt.show()

        fig2, ax_spectrum = plt.subplots(figsize=(10, 5))
        omega = 2 * np.pi * np.fft.fftfreq(len(t), d=(t[1] - t[0]))
        omega_shifted = np.fft.fftshift(omega)
        u_omega0 = fftshift(fft(u_all[0]))
        u_omega_end = fftshift(fft(u_all[-1]))
        ax_spectrum.semilogy(omega_shifted, np.abs(u_omega0) ** 2, 'b--',
                             label='z=0 初始谱', alpha=0.7)
        ax_spectrum.semilogy(omega_shifted, np.abs(u_omega_end) ** 2, 'r-',
                             label=f'z={z_axis[-1]:.1f} 最终谱', alpha=0.7)
        ax_spectrum.set_xlabel('角频率 ω')
        ax_spectrum.set_ylabel('谱强度 |Ũ(ω)|^2')
        ax_spectrum.set_title('脉冲频谱演化 (对数坐标)')
        ax_spectrum.legend()
        ax_spectrum.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('nlse_spectrum_evolution.png', dpi=150, bbox_inches='tight')
        plt.show()


if __name__ == '__main__':
    main()
