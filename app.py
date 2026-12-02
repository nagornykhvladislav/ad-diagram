import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st

st.set_page_config(page_title="Круговая диаграмма АД", layout="wide")
st.title("Расчёт и построение круговой диаграммы асинхронного двигателя")

st.sidebar.header("Исходные опытные данные")
U1n = st.sidebar.number_input("Фазное напряжение U1н, В", value=220.0, step=1.0, min_value=1.0)
f1n = st.sidebar.number_input("Частота сети f1н, Гц", value=50.0, step=1.0, min_value=1.0)
p = st.sidebar.number_input("Число пар полюсов p", value=3, step=1, min_value=1)
r10 = st.sidebar.number_input("Сопротивление фазы статора r10, Ом", value=9.8, step=0.1, min_value=0.001)
t0 = st.sidebar.number_input("Температура при измерении θ0, °C", value=20.0, step=1.0)
st.sidebar.divider()
I0 = st.sidebar.number_input("Ток холостого хода I0, А", value=0.41, step=0.01, min_value=0.001)
P0_3ph = st.sidebar.number_input("Трёхфазная мощность ХХ P0, Вт", value=51.0, step=1.0, min_value=0.1)
st.sidebar.divider()
U1k = st.sidebar.number_input("Напряжение КЗ U1к, В", value=220.0, step=1.0, min_value=1.0)
I1k = st.sidebar.number_input("Ток КЗ I1к, А", value=1.10, step=0.05, min_value=0.001)
Pk_3ph = st.sidebar.number_input("Трёхфазная мощность КЗ Pк, Вт", value=400.0, step=5.0, min_value=0.1)
st.sidebar.divider()
nom_mode = st.sidebar.radio("Задать номинальный режим (точка D):", ("По току I1н (А)", "По мощности P2н (Вт)"))
if nom_mode == "По току I1н (А)":
    I1_nom_in = st.sidebar.number_input("Номинальный ток I1н, А", value=0.67, step=0.05, min_value=0.01)
else:
    P2_nom_in = st.sidebar.number_input("Номинальная мощность P2н, Вт", value=75.0, step=5.0, min_value=1.0)
auto_scale = st.sidebar.checkbox("Автоматический подбор масштабов (mI, mP)", value=True)

S0_max = 3.0 * U1n * I0
Sk_max = 3.0 * U1k * I1k
if P0_3ph >= S0_max * 0.99:
    st.warning(f"Мощность ХХ P0 не может превышать полную мощность S0 = {S0_max:.1f} Вт (cos φ0 ≤ 1). Значение скорректировано.")
    P0_3ph = S0_max * 0.98
if Pk_3ph >= Sk_max * 0.99:
    st.warning(f"Мощность КЗ Pк не может превышать полную мощность Sк = {Sk_max:.1f} Вт (cos φк ≤ 1). Значение скорректировано.")
    Pk_3ph = Sk_max * 0.98

k_t = 310.0 / (235.0 + t0)
k_f = f1n / 50.0
k_p = np.sqrt(p / 3.0)
r1_75 = r10 * k_t

Z0 = U1n / I0
r0 = min(Z0 * 0.99, (P0_3ph / 3.0) / (I0 ** 2))
x0 = np.sqrt(max(1e-6, Z0 ** 2 - r0 ** 2)) * k_f / k_p
r0_p = r1_75 + max(0.0, r0 - r10) * (k_f ** 1.3)
Z0_p = np.hypot(r0_p, x0)
I0_p = U1n / Z0_p
cos0_p = r0_p / Z0_p
P0_p_3ph = 3.0 * U1n * I0_p * cos0_p

Zk = U1k / I1k
rk = min(Zk * 0.99, (Pk_3ph / 3.0) / (I1k ** 2))
xk = np.sqrt(max(1e-6, Zk ** 2 - rk ** 2)) * k_f
rk_75 = rk * k_t
Zk_p = np.hypot(rk_75, xk)
I1k_p = U1n / Zk_p
cosk_p = rk_75 / Zk_p
P1k_p_3ph = 3.0 * (I1k_p ** 2) * rk_75

if auto_scale:
    m_I = float(np.round(I1k_p / 185.0, 5))
    m_P = float(np.round(3.0 * U1n * m_I, 3))
    st.sidebar.info(f"Автомасштаб:\n\nmI = {m_I} А/мм\n\nmP = {m_P} Вт/мм")
else:
    m_I = st.sidebar.number_input("Масштаб тока mI, А/мм", value=0.0055, format="%.4f", step=0.0005, min_value=0.00001)
    m_P = st.sidebar.number_input("Масштаб мощности mP, Вт/мм", value=3.63, step=0.1, min_value=0.001)

gamma = np.arcsin(min(0.99, (r1_75 * I0_p) / U1n))

x_H = P0_p_3ph / m_P
y_H = np.sqrt(max(1.0, (I0_p / m_I) ** 2 - x_H ** 2))
x_C = P1k_p_3ph / m_P
y_C = np.sqrt(max(1.0, (I1k_p / m_I) ** 2 - x_C ** 2))

dx, dy = x_C - x_H, y_C - y_H
mid_x, mid_y = (x_H + x_C) / 2.0, (y_H + y_C) / 2.0
denom = np.cos(2 * gamma) * dx + np.sin(2 * gamma) * dy
t_c = ((mid_x - x_H) * dx + (mid_y - y_H) * dy) / (denom if abs(denom) > 1e-6 else 1e-6)
x_O1 = x_H + t_c * np.cos(2 * gamma)
y_O1 = y_H + t_c * np.sin(2 * gamma)
R = abs(t_c)
Dk = 2.0 * R

xm = (m_I * Dk * r1_75) / max(1e-3, (U1n - m_I * Dk * xk))
xpk = xk + (r1_75 ** 2) / xm
psi = np.arctan(r1_75 / xpk)
n1 = 60.0 * f1n / p
w1 = 2.0 * np.pi * f1n / p
m_M = m_P / w1

x_A, y_A = x_H + Dk * np.cos(2 * gamma), y_H + Dk * np.sin(2 * gamma)
angle_HB = 2 * gamma + psi
x_B = x_H + Dk * np.cos(psi) * np.cos(angle_HB)
y_B = y_H + Dk * np.cos(psi) * np.sin(angle_HB)

ang_H = np.arctan2(y_H - y_O1, x_H - x_O1)
ang_C = np.arctan2(y_C - y_O1, x_C - x_O1)
ang_H = ang_H + 2 * np.pi if ang_H < ang_C else ang_H

ang_tang = 2 * gamma + np.pi / 2.0
x_G, y_G = x_H + (R * 1.32) * np.cos(ang_tang), y_H + (R * 1.32) * np.sin(ang_tang)
x_Q, y_Q = x_H + (R * 1.12) * np.cos(ang_tang), y_H + (R * 1.12) * np.sin(ang_tang)

dx_HA, dy_HA = np.cos(2 * gamma), np.sin(2 * gamma)
dx_HB, dy_HB = np.cos(angle_HB), np.sin(angle_HB)
len_HC = max(1e-6, np.hypot(x_C - x_H, y_C - y_H))
dx_HC, dy_HC = (x_C - x_H) / len_HC, (y_C - y_H) / len_HC

det_r = dx_HB * (-dy_HC) - dy_HB * (-dx_HC)
det_r = det_r if abs(det_r) > 1e-6 else 1e-6
t_r = ((x_H - x_Q) * (-dy_HC) - (y_H - y_Q) * (-dx_HC)) / det_r
t_r = float(np.clip(t_r, 10.0, R * 2.2))
x_R, y_R = x_Q + t_r * dx_HB, y_Q + t_r * dy_HB
QR_len = max(1e-6, np.hypot(x_R - x_Q, y_R - y_Q))

dense_angs = np.linspace(ang_H, ang_C, 400)
dx_arr = x_O1 + R * np.cos(dense_angs)
dy_arr = y_O1 + R * np.sin(dense_angs)

P_const = max(0.0, P0_3ph - 3.0 * (I0 ** 2) * r10)
I1_all = np.hypot(dx_arr, dy_arr) * m_I
P1_all = dx_arr * m_P
cos_all = dx_arr / np.maximum(1e-6, np.hypot(dx_arr, dy_arr))

det_all = (dx_arr - x_H) * (-dy_HB) - (dy_arr - y_H) * (-dx_HB)
det_all = np.where(np.abs(det_all) < 1e-6, 1e-6, det_all)
t_s_all = ((x_Q - x_H) * (-dy_HB) - (y_Q - y_H) * (-dx_HB)) / det_all
xs_all = x_H + t_s_all * (dx_arr - x_H)
ys_all = y_H + t_s_all * (dy_arr - y_H)
s_all = np.clip(np.hypot(xs_all - x_Q, ys_all - y_Q) / QR_len, 0.0, 0.99)
s_all = np.put(s_all, 0, 0.0) or s_all

P_em_all = np.maximum(0.0, P1_all - P_const - 3.0 * (I1_all ** 2) * r1_75)
P2_all = P_em_all * (1.0 - s_all)
M2_all = P_em_all / w1
P2_all = np.put(P2_all, 0, 0.0) or P2_all
M2_all = np.put(M2_all, 0, 0.0) or M2_all
eta_all = np.where(P1_all > 0, P2_all / P1_all, 0.0)
n_all = n1 * (1.0 - s_all)

idx_peak = int(np.argmax(P2_all))
idx_peak = max(10, idx_peak)
P2_max_val = float(P2_all.item(idx_peak))

work_slice = slice(0, idx_peak + 1)
P2_w = P2_all.__getitem__(work_slice)
I1_w = I1_all.__getitem__(work_slice)
P1_w = P1_all.__getitem__(work_slice)
M2_w = M2_all.__getitem__(work_slice)
eta_w = eta_all.__getitem__(work_slice)
cos_w = cos_all.__getitem__(work_slice)
s_w = s_all.__getitem__(work_slice)
n_w = n_all.__getitem__(work_slice)

if nom_mode == "По мощности P2н (Вт)":
    if P2_nom_in > P2_max_val * 0.95:
        st.warning(f"Мощность P2н = {P2_nom_in:.1f} Вт превышает предел P2max = {P2_max_val:.1f} Вт по замерам КЗ. Точка D установлена на 90% от P2max.")
        P2_target = P2_max_val * 0.90
    else:
        P2_target = P2_nom_in
    idx_nom = int(np.argmin(np.abs(P2_w - P2_target)))
else:
    I1_min_w, I1_max_w = float(np.min(I1_w)), float(np.max(I1_w))
    if I1_nom_in < I1_min_w or I1_nom_in > I1_max_w:
        st.warning(f"Ток I1н = {I1_nom_in:.2f} А выходит за пределы рабочей дуги ({I1_min_w:.2f}–{I1_max_w:.2f} А). Точка D установлена в середину рабочего участка.")
        idx_nom = len(I1_w) // 2
    else:
        idx_nom = int(np.argmin(np.abs(I1_w - I1_nom_in)))
    P2_target = float(P2_w.item(idx_nom))

x_D = float(dx_arr.item(idx_nom))
y_D = float(dy_arr.item(idx_nom))

col1, col2, col3, col4 = st.columns(4)
col1.metric("Приведённый ток I'0", f"{I0_p:.3f} А")
col2.metric("Приведённый ток I'1к", f"{I1k_p:.3f} А")
col3.metric("Угол γ / Угол ψ", f"{np.degrees(gamma):.2f}° / {np.degrees(psi):.2f}°")
col4.metric("Макс. мощность P2max", f"{P2_max_val:.1f} Вт")

angles_1_11 = np.linspace(ang_H, ang_C, 11)
pts_x, pts_y = x_O1 + R * np.cos(angles_1_11), y_O1 + R * np.sin(angles_1_11)
x_F, y_F = float(pts_x.item(6)), float(pts_y.item(6))

pt_indices = np.linspace(0, idx_peak, 6).astype(int)
rows_data = list(zip(
    range(1, 7),
    np.round(I1_w.take(pt_indices), 2),
    np.round(P1_w.take(pt_indices), 1),
    np.round(P2_w.take(pt_indices), 1),
    np.round(M2_w.take(pt_indices), 2),
    np.round(eta_w.take(pt_indices), 2),
    np.round(cos_w.take(pt_indices), 2),
    np.round(s_w.take(pt_indices), 3),
    np.round(n_w.take(pt_indices)).astype(int)
))

tab1, tab2 = st.tabs(["Круговая диаграмма (ГОСТ)", "Рабочие характеристики"])

all_x = [0.0, x_H, x_C, x_A, x_B, x_Q, x_R, x_O1 + R, x_O1 - R]
all_y = [0.0, y_H, y_C, y_A, y_B, y_Q, y_R, y_O1 + R, y_O1]
pad = max(25.0, R * 0.22)
x_min = int(np.floor((min(all_x) - pad) / 10.0) * 10)
x_max = int(np.ceil((max(all_x) + pad * 1.3) / 10.0) * 10)
y_min = int(np.floor((min(all_y) - pad * 0.8) / 10.0) * 10)
y_max = int(np.ceil((max(all_y) + pad) / 10.0) * 10)

plt.rcParams['font.family'] = 'DejaVu Serif'
plt.rcParams['mathtext.fontset'] = 'stix'

fig = plt.figure(figsize=(14, 10), dpi=200)
ax = fig.add_axes((0.03, 0.05, 0.94, 0.92))

ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_aspect('equal', adjustable='box')
ax.set_autoscale_on(False)

step_minor = max(1, int(round((x_max - x_min) / 280)))
ax.vlines(np.arange(x_min, x_max + 1, step_minor), y_min, y_max, colors='#E6E6E6', lw=0.22, zorder=0)
ax.hlines(np.arange(y_min, y_max + 1, step_minor), x_min, x_max, colors='#E6E6E6', lw=0.22, zorder=0)
ax.vlines(np.arange(x_min, x_max + 1, step_minor * 5), y_min, y_max, colors='#CACACA', lw=0.4, zorder=0)
ax.hlines(np.arange(y_min, y_max + 1, step_minor * 5), x_min, x_max, colors='#CACACA', lw=0.4, zorder=0)
ax.vlines(np.arange(x_min, x_max + 1, step_minor * 10), y_min, y_max, colors='#A0A0A0', lw=0.65, zorder=0)
ax.hlines(np.arange(y_min, y_max + 1, step_minor * 10), x_min, x_max, colors='#A0A0A0', lw=0.65, zorder=0)
ax.vlines(np.arange(0, x_max + 1, step_minor * 50), y_min, y_max, colors='#7A7A7A', lw=0.95, zorder=0)
ax.hlines(np.arange(0, y_max + 1, step_minor * 50), x_min, x_max, colors='#7A7A7A', lw=0.95, zorder=0)

ax.annotate('', xy=(0, y_max - pad * 0.2), xytext=(0, y_min + pad * 0.2), arrowprops=dict(arrowstyle='->', lw=1.3, color='black'), zorder=3)
ax.annotate('', xy=(x_max - pad * 0.3, 0), xytext=(x_min + pad * 0.2, 0), arrowprops=dict(arrowstyle='->', lw=1.3, color='black'), zorder=3)
ax.text(-pad * 0.35, y_max - pad * 0.45, '+1', fontsize=11, fontweight='bold')
ax.text(x_max - pad * 0.6, pad * 0.15, '+j', fontsize=11, fontweight='bold')
ax.text(-pad * 0.25, -pad * 0.28, 'O', fontsize=10, fontweight='bold')
R_cos = min(135.0, (y_O1 + R) * 0.65)
ax.add_patch(patches.Arc((0, 0), 2 * R_cos, 2 * R_cos, theta1=0, theta2=90, color='black', lw=0.9, zorder=3))
ax.plot(0, R_cos, 'ko', markersize=2.2, zorder=4)
ax.text(-pad * 0.25, R_cos - 1, 'h', fontsize=10)
ang_A_circ = np.arctan2(y_A - y_O1, x_A - x_O1)
theta_arc = np.linspace(ang_H + 0.14, ang_A_circ - 0.12, 600)
ax.plot(x_O1 + R * np.cos(theta_arc), y_O1 + R * np.sin(theta_arc), 'k-', lw=1.4, zorder=3)
ax.annotate('', xy=(x_H, y_H), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.0, color='black'), zorder=3)
ax.annotate('', xy=(x_D, y_D), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.0, color='black'), zorder=3)
ax.annotate('', xy=(x_C, y_C), xytext=(0, 0), arrowprops=dict(arrowstyle='->', lw=1.0, color='black'), zorder=3)
ax.text(x_H * 0.62 - pad * 0.28, y_H * 0.62 + 1, "$I'0$", fontsize=9.5)
ax.text(x_D * 0.74 - pad * 0.32, y_D * 0.74 + 1, "$I{1н}$", fontsize=9.5)
ax.text(x_C * 0.56 + pad * 0.1, y_C * 0.56 - pad * 0.16, "$I'_{1к}$", fontsize=9.5)
ang_OD = np.arctan2(y_D, x_D)
xf, yf = R_cos * np.cos(ang_OD), R_cos * np.sin(ang_OD)
ax.plot((0, xf), (yf, yf), 'k--', lw=0.85, zorder=3)
ax.plot((0, xf), (yf, yf), 'ko', markersize=2.2, zorder=4)
ax.text(-pad * 0.25, yf - pad * 0.1, 'k', fontsize=10)
ax.text(xf - pad * 0.06, yf + pad * 0.1, 'f', fontsize=10)
ax.plot((x_H, x_R), (y_H, y_R), 'k-', lw=1.0, zorder=3)
ax.plot((x_H, x_B), (y_H, y_B), 'k-', lw=0.95, zorder=3)
ax.plot((x_H, x_A), (y_H, y_A), 'k-', lw=0.95, zorder=3)
ax.plot((x_D, x_D), (0, y_D), 'k-', lw=0.8, zorder=3)
ax.text(x_D - pad * 0.06, -pad * 0.25, 'E', fontsize=10)
proj_D = (x_D - x_H) * dx_HA + (y_D - y_H) * dy_HA
xa, ya = x_H + proj_D * dx_HA, y_H + proj_D * dy_HA
ax.plot((x_D, xa), (y_D, ya), 'k-', lw=0.8, zorder=3)
ax.plot((x_H, x_G), (y_H, y_G), 'k-', lw=0.9, zorder=3)
ax.plot((x_Q, x_R), (y_Q, y_R), 'k-', lw=1.1, zorder=3)
s_vals = np.array((0.0, 0.25, 0.5, 0.75, 1.0))
sx_arr, sy_arr = x_Q + s_vals * (x_R - x_Q), y_Q + s_vals * (y_R - y_Q)
nx, ny = -dy_HB * (pad * 0.11), dx_HB * (pad * 0.11)
ax.plot(np.vstack((sx_arr, sx_arr + nx)), np.vstack((sy_arr, sy_arr + ny)), 'k-', lw=0.85, zorder=3)
list(map(lambda k: ax.text(sx_arr.item(k) + nx - pad * 0.08, sy_arr.item(k) + ny + pad * 0.08, ('0', '0,25', '0,5', '0,75', '1,0')[k], fontsize=8.5, rotation=6), range(5)))
ax.plot(pts_x, pts_y, 'ko', markersize=2.3, zorder=4)
ax.plot(x_D, y_D, 'ko', markersize=4.5, zorder=5)
tx_arr = pts_x + ((pts_x - x_O1) / R) * (pad * 0.18) - pad * 0.05
ty_arr = pts_y + ((pts_y - y_O1) / R) * (pad * 0.18) - pad * 0.05
list(map(lambda i: ax.text(float(tx_arr.item(i)), float(ty_arr.item(i)), str(i + 1), fontsize=8.5), range(11)))
ax.text(x_H - pad * 0.24, y_H + pad * 0.05, 'H', fontsize=10, fontweight='bold')
ax.text(x_D - pad * 0.34, y_D + pad * 0.24, 'D', fontsize=10.5, fontweight='bold')
ax.text(x_F - pad * 0.24, y_F + pad * 0.24, 'F', fontsize=10, fontweight='bold')
ax.text(x_C + pad * 0.14, y_C - pad * 0.08, 'C(s=1)', fontsize=10)
ax.text(x_B + pad * 0.14, y_B - pad * 0.06, 'B(s=±∞)', fontsize=10)
ax.text(x_A + pad * 0.14, y_A - pad * 0.08, 'A', fontsize=10, fontweight='bold')
ax.text(x_O1 + pad * 0.04, y_O1 - pad * 0.26, '$O_1$', fontsize=10)
ax.text(x_Q - pad * 0.22, y_Q - pad * 0.06, 'Q', fontsize=10, fontweight='bold')
ax.text(x_R + pad * 0.1, y_R - pad * 0.06, 'R', fontsize=10, fontweight='bold')
ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
fig.text(0.5, 0.015, 'Уточнённая круговая диаграмма асинхронного двигателя (ГОСТ / миллиметровка А4)', ha='center', fontsize=11, style='italic')
buf = io.BytesIO()
fig.savefig(buf, format='png', dpi=250)
tab1.pyplot(fig)
plt.close(fig)
tab1.download_button("Скачать круговую диаграмму (PNG)", data=buf.getvalue(), file_name="circular_diagram_A4.png", mime="image/png")
tab2.subheader("Данные для построения рабочих характеристик")
headers = ("№ п/п", "I1, А", "P1, Вт", "P2, Вт", "M2, Н·м", "η, о.е.", "cos φ1, о.е.", "s, о.е.", "n, об/мин")
table_dict = dict(zip(headers, zip(*rows_data)))
tab2.dataframe(table_dict, use_container_width=True, hide_index=True)
csv_lines = [";".join(headers)] + [";".join(str(v).replace('.', ',') for v in r) for r in rows_data]
tab2.download_button("Скачать данные для Excel (CSV)", data="\n".join(csv_lines).encode('utf-8-sig'), file_name="working_characteristics.csv", mime="text/csv")
sn = max(1e-6, float(np.max(n_w))) / 85.0
sP1 = max(1e-6, float(np.max(P1_w))) / 85.0
sI1 = max(1e-6, float(np.max(I1_w))) / 85.0
sM2 = max(1e-6, float(np.max(M2_w))) / 85.0
seta = max(1e-6, float(np.max(eta_w))) / 85.0
scos = max(1e-6, float(np.max(cos_w))) / 85.0
fig2, ax2 = plt.subplots(figsize=(11, 7), dpi=200)
x_lim2 = max(10.0, P2_max_val * 1.15)
ax2.set_xlim(0, x_lim2)
ax2.set_ylim(0, 105)
ax2.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
P2_pts = P2_w.take(pt_indices)
ax2.plot(P2_w, n_w / sn, color='#0284C7', lw=2.2, label=f'n (1 дел. = {sn:.1f} об/мин)')
ax2.scatter(P2_pts, n_w.take(pt_indices) / sn, color='white', edgecolor='#0284C7', s=44, lw=1.8, zorder=4)
ax2.plot(P2_w, P1_w / sP1, color='#7C3AED', lw=2.2, label=f'P₁ (1 дел. = {sP1:.2f} Вт)')
ax2.scatter(P2_pts, P1_w.take(pt_indices) / sP1, color='white', edgecolor='#7C3AED', s=44, lw=1.8, zorder=4)
ax2.plot(P2_w, I1_w / sI1, color='#111827', lw=2.2, label=f'I₁ (1 дел. = {sI1:.4f} А)')
ax2.scatter(P2_pts, I1_w.take(pt_indices) / sI1, color='white', edgecolor='#111827', s=44, lw=1.8, zorder=4)
ax2.plot(P2_w, M2_w / sM2, color='#92400E', lw=2.2, label=f'M₂ (1 дел. = {sM2:.4f} Н·м)')
ax2.scatter(P2_pts, M2_w.take(pt_indices) / sM2, color='white', edgecolor='#92400E', s=44, lw=1.8, zorder=4)
ax2.plot(P2_w, eta_w / seta, color='#16A34A', lw=2.2, label=f'η (1 дел. = {seta:.4f} о.е.)')
ax2.scatter(P2_pts, eta_w.take(pt_indices) / seta, color='white', edgecolor='#16A34A', s=44, lw=1.8, zorder=4)
ax2.plot(P2_w, cos_w / scos, color='#DC2626', lw=2.2, label=f'cos φ₁ (1 дел. = {scos:.4f} о.е.)')
ax2.scatter(P2_pts, cos_w.take(pt_indices) / scos, color='white', edgecolor='#DC2626', s=44, lw=1.8, zorder=4)
ax2.axvline(P2_target, color='#64748B', linestyle='--', linewidth=1.1, zorder=2)
ax2.text(P2_target - x_lim2 * 0.015, 4.0, f'P₂н = {P2_target:.1f} Вт', fontsize=10, color='#334155', ha='right')
ax2.set_xlabel('Полезная мощность P₂, Вт', fontsize=11, fontweight='bold')
ax2.set_ylabel('Относительные деления шкалы (0–100)', fontsize=11, fontweight='bold')
ax2.set_title('Рабочие характеристики двигателя I₁, P₁, M₂, η, cos φ₁, n = f(P₂)', fontsize=12, fontweight='bold')
ax2.legend(loc='upper left', fontsize=9, frameon=True, facecolor='white')
buf2 = io.BytesIO()
fig2.savefig(buf2, format='png', dpi=200)
tab2.pyplot(fig2)
plt.close(fig2)
tab2.download_button("Скачать график рабочих характеристик (PNG)", data=buf2.getvalue(), file_name="working_characteristics.png", mime="image/png")
