import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st

st.set_page_config(page_title="Круговая диаграмма АД", layout="wide")
st.title("Расчёт и построение круговой диаграммы асинхронного двигателя")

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
    nom_pos = st.slider("Положение номинальной точки D на дуге, %", min_value=15, max_value=80, value=40, step=5)
    auto_scale = st.checkbox("Автоматический подбор масштабов (mI, mP)", value=True)

S0_max = 3.0 * U1n * I0
Sk_max = 3.0 * U1k * I1k
if P0_3ph >= S0_max * 0.99:
    st.warning(f"Мощность ХХ P0 не может превышать полную мощность S0 = {S0_max:.1f} Вт (cos φ0 ≤ 1). Значение автоматически скорректировано.")
    P0_3ph = S0_max * 0.98
if Pk_3ph >= Sk_max * 0.99:
    st.warning(f"Мощность КЗ Pк не может превышать полную мощность Sк = {Sk_max:.1f} Вт (cos φк ≤ 1). Значение автоматически скорректировано.")
    Pk_3ph = Sk_max * 0.98

k_t = 310.0 / (235.0 + t0)
r1_75 = r10 * k_t

Z0 = U1n / I0
r0 = min(Z0 * 0.99, (P0_3ph / 3.0) / (I0 ** 2))
x0 = np.sqrt(max(1e-6, Z0 ** 2 - r0 ** 2))
r0_p = r0 * k_t
Z0_p = np.hypot(r0_p, x0)
I0_p = U1n / Z0_p
cos0_p = r0_p / Z0_p
P0_p_3ph = 3.0 * U1n * I0_p * cos0_p

Zk = U1k / I1k
rk = min(Zk * 0.99, (Pk_3ph / 3.0) / (I1k ** 2))
xk = np.sqrt(max(1e-6, Zk ** 2 - rk ** 2))
rk_75 = rk * k_t
Zk_p = np.hypot(rk_75, xk)
I1k_p = U1n / Zk_p
cosk_p = rk_75 / Zk_p
P1k_p_3ph = 3.0 * (I1k_p ** 2) * rk_75

with st.sidebar:
    if auto_scale:
        m_I = float(np.round(I1k_p / 185.0, 5))
        m_P = float(np.round(3.0 * U1n * m_I, 3))
        st.info(f"Автомасштаб:\n\nmI = {m_I} А/мм\n\nmP = {m_P} Вт/мм")
    else:
        m_I = st.number_input("Масштаб тока mI, А/мм", value=0.0055, format="%.4f", step=0.0005, min_value=0.00001)
        m_P = st.number_input("Масштаб мощности mP, Вт/мм", value=3.63, step=0.1, min_value=0.001)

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

ang_D = ang_H - (nom_pos / 100.0) * (ang_H - ang_C)
x_D = float(x_O1 + R * np.cos(ang_D))
y_D = float(y_O1 + R * np.sin(ang_D))
x_F, y_F = float(pts_x.item(6)), float(pts_y.item(6))

def intersect(x1, y1, dx1, dy1, x2, y2, dx2, dy2):
    det = dx1 * (-dy2) - dy1 * (-dx2)
    if abs(det) < 1e-6:
        return x1, y1
    t = ((x2 - x1) * (-dy2) - (y2 - y1) * (-dx2)) / det
    return x1 + t * dx1, y1 + t * dy1

ang_tang = 2 * gamma + np.pi / 2.0
x_G, y_G = x_H + (R * 1.32) * np.cos(ang_tang), y_H + (R * 1.32) * np.sin(ang_tang)
x_Q, y_Q = x_H + (R * 1.12) * np.cos(ang_tang), y_H + (R * 1.12) * np.sin(ang_tang)

dx_HA, dy_HA = np.cos(2 * gamma), np.sin(2 * gamma)
dx_HB, dy_HB = np.cos(angle_HB), np.sin(angle_HB)
len_HC = max(1e-6, np.hypot(x_C - x_H, y_C - y_H))
dx_HC, dy_HC = (x_C - x_H) / len_HC, (y_C - y_H) / len_HC
x_R, y_R = intersect(x_Q, y_Q, dx_HB, dy_HB, x_H, y_H, dx_HC, dy_HC)
QR_len = max(1e-6, np.hypot(x_R - x_Q, y_R - y_Q))

work_fracs = np.linspace(0.0, min(0.75, (nom_pos / 100.0) * 1.25), 6)
work_angs = ang_H - work_fracs * (ang_H - ang_C)
wx = x_O1 + R * np.cos(work_angs)
wy = y_O1 + R * np.sin(work_angs)

def calc_row(idx):
    px, py = float(wx.item(idx)), float(wy.item(idx))
    I1_v = np.hypot(px, py) * m_I
    P1_v = px * m_P
    proj_p = (px - x_H) * dx_HA + (py - y_H) * dy_HA
    pax, pay = x_H + proj_p * dx_HA, y_H + proj_p * dy_HA
    d_len = np.hypot(pax - px, pay - py)
    if d_len > 1e-6 and idx > 0:
        xc_p, yc_p = intersect(px, py, (pax - px) / d_len, (pay - py) / d_len, x_H, y_H, dx_HC, dy_HC)
        cD_mm = max(0.0, np.hypot(xc_p - px, yc_p - py))
    else:
        cD_mm = 0.0
    P2_v = cD_mm * m_P
    M2_v = cD_mm * m_M
    eta_v = P2_v / P1_v if P1_v > 0 else 0.0
    cos_v = px / max(1e-6, np.hypot(px, py))
    if idx == 0:
        s_v = 0.0
    else:
        hp_len = max(1e-6, np.hypot(px - x_H, py - y_H))
        xs_p, ys_p = intersect(x_H, y_H, (px - x_H) / hp_len, (py - y_H) / hp_len, x_Q, y_Q, dx_HB, dy_HB)
        s_v = np.clip(np.hypot(xs_p - x_Q, ys_p - y_Q) / QR_len, 0.0, 1.0)
    n_v = n1 * (1.0 - s_v)
    return (idx + 1, round(I1_v, 2), round(P1_v, 1), round(P2_v, 1), round(M2_v, 2), round(eta_v, 2), round(cos_v, 2), round(s_v, 3), int(round(n_v)))

rows_data = list(map(calc_row, range(6)))

tab1, tab2 = st.tabs(["Круговая диаграмма (ГОСТ)", "Таблица 2.5 и Рабочие характеристики"])

with tab1:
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
    ax.text(x_H * 0.62 - pad * 0.28, y_H * 0.62 + 1, "$I'_0$", fontsize=9.5)
    ax.text(x_D * 0.74 - pad * 0.32, y_D * 0.74 + 1, "$I_{1н}$", fontsize=9.5)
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
st.pyplot(fig)
plt.close(fig)
st.download_button("Скачать круговую диаграмму (PNG)", data=buf.getvalue(), file_name="circular_diagram_A4.png", mime="image/png")
with tab2:
st.subheader("Таблица 2.5. Данные для построения рабочих характеристик")
headers = ("№ п/п", "I1, А", "P1, Вт", "P2, Вт", "M2, Н·м", "η, о.е.", "cos φ1, о.е.", "s, о.е.", "n, об/мин")
table_dict = {h: [r[i] for r in rows_data] for i, h in enumerate(headers)}
st.dataframe(table_dict, use_container_width=True, hide_index=True)
csv_lines = [";".join(headers)] + [";".join(str(v).replace('.', ',') for v in r) for r in rows_data]
st.download_button("Скачать Таблицу 2.5 для Excel (CSV)", data="\n".join(csv_lines).encode('utf-8-sig'), file_name="table_2_5.csv", mime="text/csv")
P2_arr = np.array([r[3] for r in rows_data])
I1_arr = np.array([r[1] for r in rows_data])
P1_arr = np.array([r[2] for r in rows_data])
M2_arr = np.array([r[4] for r in rows_data])
eta_arr = np.array([r[5] for r in rows_data])
cos_arr = np.array([r[6] for r in rows_data])
n_arr = np.array([r[8] for r in rows_data], dtype=float)
def scale_to_100(arr):
mx = max(1e-6, float(np.max(arr)))
step = mx / 85.0
return arr / step, step
yn, sn = scale_to_100(n_arr)
yP1, sP1 = scale_to_100(P1_arr)
yI1, sI1 = scale_to_100(I1_arr)
yM2, sM2 = scale_to_100(M2_arr)
yeta, seta = scale_to_100(eta_arr)
ycos, scos = scale_to_100(cos_arr)
t_o = np.linspace(0, 1, 6)
t_s = np.linspace(0, 1, 300)
sm = lambda a: np.polyval(np.polyfit(t_o, a, 3), t_s)
fig2, ax2 = plt.subplots(figsize=(11, 7), dpi=200)
P2_s = sm(P2_arr)
x_lim2 = max(10.0, float(np.max(P2_arr)) * 1.15)
ax2.set_xlim(0, x_lim2)
ax2.set_ylim(0, 105)
ax2.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
plot_items = (
(sm(yn), yn, '#0284C7', f'$n$ (1 дел. = {sn:.1f} об/мин)'),
(sm(yP1), yP1, '#7C3AED', f'$P_1$ (1 дел. = {sP1:.2f} Вт)'),
(sm(yI1), yI1, '#111827', f'$I_1$ (1 дел. = {sI1:.4f} А)'),
(sm(yM2), yM2, '#92400E', f'$M_2$ (1 дел. = {sM2:.4f} Н·м)'),
(sm(yeta), yeta, '#16A34A', f'$\eta$ (1 дел. = {seta:.4f} о.е.)'),
(sm(ycos), ycos, '#DC2626', f'$\cos\varphi_1$ (1 дел. = {scos:.4f} о.е.)'),
)
list(map(lambda it: (ax2.plot(P2_s, it[0], color=it[2], lw=2.2, label=it[3]), ax2.scatter(P2_arr, it[1], color='white', edgecolor=it[2], s=42, lw=1.8, zorder=4)), plot_items))
ax2.set_xlabel('Полезная мощность $P_2$, Вт', fontsize=11, fontweight='bold')
ax2.set_ylabel('Относительные деления шкалы (0–100)', fontsize=11, fontweight='bold')
ax2.set_title('Рабочие характеристики двигателя $I_1, P_1, M_2, \eta, \cos\varphi_1, n = f(P_2)$', fontsize=12, fontweight='bold')
ax2.legend(loc='upper left', fontsize=9, frameon=True, facecolor='white')
buf2 = io.BytesIO()
fig2.savefig(buf2, format='png', dpi=200)
st.pyplot(fig2)
plt.close(fig2)
st.download_button("Скачать график рабочих характеристик (PNG)", data=buf2.getvalue(), file_name="working_characteristics.png", mime="image/png")
