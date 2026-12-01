import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st

st.set_page_config(page_title="Круговая диаграмма АД", layout="wide")
st.title("Построение уточнённой круговой диаграммы асинхронного двигателя")

with st.sidebar:
    st.header("Исходные опытные данные")
    U1n = st.number_input("Фазное напряжение U1н, В", value=220.0, step=1.0, min_value=1.0)
    f1n = st.number_input("Частота сети f1н, Гц", value=50.0, step=1.0, min_value=1.0)
    p = st.number_input("Число пар полюсов p", value=3, step=1, min_value=1)
    r10 = st.number_input("Сопротивление фазы статора r10, Ом", value=9.8, step=0.1, min_value=0.001)
    t0 = st.number_input("Температура при измерении θ0, °C", value=20.0, step=1.0)
    st.divider()
    I0 = st.number_input("Ток холостого хода I0, А", value=0.41, step=0.01, min_value=0.001)
    P0_3ph = st.number_input("Трёхфазная мощность ХХ P0, Вт", value=51.0, step=1.0, min_value=0.1)
    st.divider()
    U1k = st.number_input("Напряжение КЗ U1к, В", value=220.0, step=1.0, min_value=1.0)
    I1k = st.number_input("Ток КЗ I1к, А", value=1.10, step=0.05, min_value=0.001)
    Pk_3ph = st.number_input("Трёхфазная мощность КЗ Pк, Вт", value=400.0, step=5.0, min_value=0.1)
    st.divider()
    auto_scale = st.checkbox("Автоматический подбор масштабов (mI, mP)", value=False)

k_t = 310.0 / (235.0 + t0)
r1_75 = r10 * k_t

Z0 = U1n / I0
r0 = (P0_3ph / 3.0) / (I0 ** 2)
x0 = np.sqrt(max(0.0, Z0 ** 2 - r0 ** 2))
r0_p = r0 * k_t
Z0_p = np.hypot(r0_p, x0)
I0_p = U1n / Z0_p
cos0_p = r0_p / Z0_p
P0_p_3ph = 3.0 * U1n * I0_p * cos0_p

Zk = U1k / I1k
rk = (Pk_3ph / 3.0) / (I1k ** 2)
xk = np.sqrt(max(0.0, Zk ** 2 - rk ** 2))
rk_75 = rk * k_t
Zk_p = np.hypot(rk_75, xk)
I1k_p = U1n / Zk_p
cosk_p = rk_75 / Zk_p
P1k_p_3ph = 3.0 * (I1k_p ** 2) * rk_75

with st.sidebar:
    if auto_scale:
        m_I = float(np.round(I1k_p / 187.0, 5))
        m_P = float(np.round(3.0 * U1n * m_I, 3))
        st.info(f"Автомасштаб:\n\nmI = {m_I} А/мм\n\nmP = {m_P} Вт/мм")
    else:
        m_I = st.number_input("Масштаб тока mI, А/мм", value=0.0055, format="%.4f", step=0.0005, min_value=0.00001)
        m_P = st.number_input("Масштаб мощности mP, Вт/мм", value=3.63, step=0.1, min_value=0.001)

gamma = np.arcsin(min(1.0, (r1_75 * I0_p) / U1n))

x_H = P0_p_3ph / m_P
y_H = np.sqrt(max(1.0, (I0_p / m_I) ** 2 - x_H ** 2))
x_C = P1k_p_3ph / m_P
y_C = np.sqrt(max(1.0, (I1k_p / m_I) ** 2 - x_C ** 2))

dx, dy = x_C - x_H, y_C - y_H
mid_x, mid_y = (x_H + x_C) / 2.0, (y_H + y_C) / 2.0
t_c = ((mid_x - x_H) * dx + (mid_y - y_H) * dy) / (np.cos(2 * gamma) * dx + np.sin(2 * gamma) * dy)
x_O1 = x_H + t_c * np.cos(2 * gamma)
y_O1 = y_H + t_c * np.sin(2 * gamma)
R = abs(t_c)
Dk = 2.0 * R

xm = (m_I * Dk * r1_75) / max(1e-6, (U1n - m_I * Dk * xk))
xpk = xk + (r1_75 ** 2) / xm
psi = np.arctan(r1_75 / xpk)
m_M = m_P / (2.0 * np.pi * f1n / p)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Приведённый ток I'0", f"{I0_p:.3f} А")
col2.metric("Приведённый ток I'1к", f"{I1k_p:.3f} А")
col3.metric("Угол γ / Угол ψ", f"{np.degrees(gamma):.2f}° / {np.degrees(psi):.2f}°")
col4.metric("Диаметр Dк / mM", f"{Dk:.1f} мм / {m_M:.4f}")

x_A, y_A = x_H + Dk * np.cos(2 * gamma), y_H + Dk * np.sin(2 * gamma)
angle_HB = 2 * gamma + psi
x_B = x_H + Dk * np.cos(psi) * np.cos(angle_HB)
y_B = y_H + Dk * np.cos(psi) * np.sin(angle_HB)

ang_H = np.arctan2(y_H - y_O1, x_H - x_O1)
ang_C = np.arctan2(y_C - y_O1, x_C - x_O1)
ang_H = ang_H + 2 * np.pi if ang_H < ang_C else ang_H

angles_1_11 = np.linspace(ang_H, ang_C, 11)
pts_x, pts_y = x_O1 + R * np.cos(angles_1_11), y_O1 + R * np.sin(angles_1_11)
x_D, y_D = float(pts_x.item(4)), float(pts_y.item(4))
x_F, y_F = float(pts_x.item(6)), float(pts_y.item(6))

def intersect(x1, y1, dx1, dy1, x2, y2, dx2, dy2):
    det = dx1 * (-dy2) - dy1 * (-dx2)
    t = ((x2 - x1) * (-dy2) - (y2 - y1) * (-dx2)) / det
    return x1 + t * dx1, y1 + t * dy1

ang_tang = 2 * gamma + np.pi / 2.0
x_G, y_G = x_H + (R * 1.35) * np.cos(ang_tang), y_H + (R * 1.35) * np.sin(ang_tang)
x_Q, y_Q = x_H + (R * 1.15) * np.cos(ang_tang), y_H + (R * 1.15) * np.sin(ang_tang)

dx_HA, dy_HA = np.cos(2 * gamma), np.sin(2 * gamma)
dx_HB, dy_HB = np.cos(angle_HB), np.sin(angle_HB)
len_HC = np.hypot(x_C - x_H, y_C - y_H)
dx_HC, dy_HC = (x_C - x_H) / len_HC, (y_C - y_H) / len_HC
x_R, y_R = intersect(x_Q, y_Q, dx_HB, dy_HB, x_H, y_H, dx_HC, dy_HC)

plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['mathtext.fontset'] = 'stix'

fig = plt.figure(figsize=(14, 10), dpi=200)
ax = fig.add_axes((0.03, 0.05, 0.94, 0.92))

x_max = int(max(x_A, x_B, x_R) + 35)
y_max = int(max(y_Q, y_R, y_O1 + R) + 35)
x_min, y_min = -25, -15

ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_aspect('equal', adjustable='box')
ax.set_autoscale_on(False)

ax.vlines(np.arange(x_min, x_max + 1, 1), y_min, y_max, colors='#E6E6E6', lw=0.22, zorder=0)
ax.hlines(np.arange(y_min, y_max + 1, 1), x_min, x_max, colors='#E6E6E6', lw=0.22, zorder=0)
ax.vlines(np.arange(x_min, x_max + 1, 5), y_min, y_max, colors='#CACACA', lw=0.4, zorder=0)
ax.hlines(np.arange(y_min, y_max + 1, 5), x_min, x_max, colors='#CACACA', lw=0.4, zorder=0)
ax.vlines(np.arange(x_min, x_max + 1, 10), y_min, y_max, colors='#A0A0A0', lw=0.65, zorder=0)
ax.hlines(np.arange(y_min, y_max + 1, 10), x_min, x_max, colors='#A0A0A0', lw=0.65, zorder=0)
ax.vlines(np.arange(0, x_max + 1, 50), y_min, y_max, colors='#7A7A7A', lw=0.95, zorder=0)
ax.hlines(np.arange(0, y_max + 1, 50), x_min, x_max, colors='#7A7A7A', lw=0.95, zorder=0)

ax.annotate('', xy=(0, y_max - 5), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.3, color='black'), zorder=3)
ax.annotate('', xy=(x_max - 8, 0), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.3, color='black'), zorder=3)
ax.text(-8.5, y_max - 11, '+1', fontsize=11, fontweight='bold')
ax.text(x_max - 15, 3.5, '+j', fontsize=11, fontweight='bold')
ax.text(-5.5, -6.5, 'O', fontsize=10, fontweight='bold')

R_cos = min(135.0, y_max * 0.55)
ax.add_patch(patches.Arc((0, 0), 2 * R_cos, 2 * R_cos, theta1=0, theta2=90, color='black', lw=0.9, zorder=3))
ax.plot(0, R_cos, 'ko', markersize=2.2, zorder=4)
ax.text(-5.5, R_cos - 1, 'h', fontsize=10)

ang_A_circ = np.arctan2(y_A - y_O1, x_A - x_O1)
theta_arc = np.linspace(ang_H + 0.14, ang_A_circ - 0.12, 600)
ax.plot(x_O1 + R * np.cos(theta_arc), y_O1 + R * np.sin(theta_arc), 'k-', lw=1.4, zorder=3)

ax.annotate('', xy=(x_H, y_H), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.0, color='black'), zorder=3)
ax.annotate('', xy=(x_D, y_D), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.0, color='black'), zorder=3)
ax.annotate('', xy=(x_C, y_C), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.0, color='black'), zorder=3)
ax.text(x_H * 0.62 - 6.5, y_H * 0.62 + 1, "$I'_0$", fontsize=9.5)
ax.text(x_D * 0.74 - 7.5, y_D * 0.74 + 1, "$I_{1н}$", fontsize=9.5)
ax.text(x_C * 0.56 + 2.5, y_C * 0.56 - 4, "$I'_{1к}$", fontsize=9.5)

ang_OD = np.arctan2(y_D, x_D)
xf, yf = R_cos * np.cos(ang_OD), R_cos * np.sin(ang_OD)
ax.plot((0, xf), (yf, yf), 'k--', lw=0.85, zorder=3)
ax.plot((0, xf), (yf, yf), 'ko', markersize=2.2, zorder=4)
ax.text(-5.5, yf - 2.5, 'k', fontsize=10)
ax.text(xf - 1.5, yf + 2.5, 'f', fontsize=10)

ax.plot((x_H, x_R), (y_H, y_R), 'k-', lw=1.0, zorder=3)
ax.plot((x_H, x_B), (y_H, y_B), 'k-', lw=0.95, zorder=3)
ax.plot((x_H, x_A), (y_H, y_A), 'k-', lw=0.95, zorder=3)
ax.plot((x_D, x_D), (0, y_D), 'k-', lw=0.8, zorder=3)
ax.text(x_D - 1.5, -6, 'E', fontsize=10)

proj_D = (x_D - x_H) * dx_HA + (y_D - y_H) * dy_HA
xa, ya = x_H + proj_D * dx_HA, y_H + proj_D * dy_HA
ax.plot((x_D, xa), (y_D, ya), 'k-', lw=0.8, zorder=3)

ax.plot((x_H, x_G), (y_H, y_G), 'k-', lw=0.9, zorder=3)
ax.plot((x_Q, x_R), (y_Q, y_R), 'k-', lw=1.1, zorder=3)

s_vals = np.array((0.0, 0.25, 0.5, 0.75, 1.0))
sx_arr, sy_arr = x_Q + s_vals * (x_R - x_Q), y_Q + s_vals * (y_R - y_Q)
nx, ny = -dy_HB * 2.8, dx_HB * 2.8
ax.plot(np.vstack((sx_arr, sx_arr + nx)), np.vstack((sy_arr, sy_arr + ny)), 'k-', lw=0.85, zorder=3)
list(map(lambda k: ax.text(sx_arr.item(k) + nx - 2.0, sy_arr.item(k) + ny + 2.2, ('0', '0,25', '0,5', '0,75', '1,0')[k], fontsize=9, rotation=6), range(5)))

ax.plot(pts_x, pts_y, 'ko', markersize=2.3, zorder=4)
tx_arr = pts_x + ((pts_x - x_O1) / R) * 4.5 - 1.2
ty_arr = pts_y + ((pts_y - y_O1) / R) * 4.5 - 1.2
list(map(lambda i: ax.text(float(tx_arr.item(i)), float(ty_arr.item(i)), str(i + 1), fontsize=8.5), range(11)))

ax.text(x_H - 5.5, y_H + 1.2, 'H', fontsize=10, fontweight='bold')
ax.text(x_D - 8.5, y_D + 5.0, 'D', fontsize=10, fontweight='bold')
ax.text(x_F - 6.0, y_F + 6.0, 'F', fontsize=10, fontweight='bold')
ax.text(x_C + 3.5, y_C - 2.0, 'C(s=1)', fontsize=10)
ax.text(x_B + 3.5, y_B - 1.5, 'B(s=±∞)', fontsize=10)
ax.text(x_A + 3.5, y_A - 2.0, 'A', fontsize=10, fontweight='bold')
ax.text(x_O1 + 1.0, y_O1 - 6.5, '$O_1$', fontsize=10)
ax.text(x_Q - 5.5, y_Q - 1.5, 'Q', fontsize=10, fontweight='bold')
ax.text(x_R + 2.5, y_R - 1.5, 'R', fontsize=10, fontweight='bold')

ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
fig.text(0.5, 0.015, 'Уточнённая круговая диаграмма асинхронного двигателя (ГОСТ / миллиметровка А4)', ha='center', fontsize=11, style='italic')

buf = io.BytesIO()
fig.savefig(buf, format='png', dpi=250)
st.pyplot(fig)
plt.close(fig)

st.download_button(
    label="Скачать чертёж в высоком качестве (PNG)",
    data=buf.getvalue(),
    file_name="circular_diagram_A4.png",
    mime="image/png"
)
