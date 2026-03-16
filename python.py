import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. การตั้งค่าห้องทดลอง (เหมือนเดิม)
# ==========================================
m = 1.0
k = 4.0
c = 0.5  # *** เพิ่มสัมประสิทธิ์แรงต้าน ***

# สร้างข้อมูลจากเซ็นเซอร์ 10 จุดแรก (เหมือนเดิม)
t_data = np.linspace(0, 1, 10) 
omega_undamped = np.sqrt(k / m) # ความถี่แกว่งอุดมคติ
x_data = np.sin(omega_undamped * t_data) # แกล้งทำให้ข้อมูลเริ่มต้นเป็นการแกว่งอุดมคติ

t_data_tensor = torch.tensor(t_data, dtype=torch.float32).view(-1, 1)
x_data_tensor = torch.tensor(x_data, dtype=torch.float32).view(-1, 1)

# ==========================================
# 2. สร้างสมองกล (เหมือนเดิม)
# ==========================================
model = nn.Sequential(
    nn.Linear(1, 32),
    nn.Tanh(),
    nn.Linear(32, 32),
    nn.Tanh(),
    nn.Linear(32, 1)
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# ==========================================
# 3. กระบวนการฝึกสอน (แก้ไขเฉพาะบรรทัดสมการฟิสิกส์)
# ==========================================
epochs = 2000 

for epoch in range(epochs):
    optimizer.zero_grad() 

    # --- ส่วน Data Loss (เหมือนเดิม) ---
    x_predict = model(t_data_tensor)
    loss_data = torch.mean((x_predict - x_data_tensor)**2)
    
    # --- ส่วน Physics Loss (แก้ไขบรรทัดสมการ) ---
    t_physics = torch.linspace(0, 4, 100, requires_grad=True).view(-1, 1)
    x_predict_physics = model(t_physics)
    v_predict = torch.autograd.grad(x_predict_physics, t_physics, grad_outputs=torch.ones_like(x_predict_physics), create_graph=True)[0]
    a_pred = torch.autograd.grad(v_predict, t_physics, grad_outputs=torch.ones_like(v_predict), create_graph=True)[0]
    
    # *** แก้ไขสมการตรงนี้: เพิ่ม (c * v_predict) ***
    physics_residual = (m * a_pred) + (c * v_predict) + (k * x_predict_physics)
    loss_physics = torch.mean(physics_residual**2)

    # --- รวม Loss และอัปเดตความรู้ ---
    loss_total = loss_data + (0.1 * loss_physics)
    loss_total.backward()
    optimizer.step()

# ==========================================
# 4. แสดงผลลัพธ์ (เปรียบเทียบอุดมคติ vs มีแรงต้าน)
# ==========================================
t_plot = np.linspace(0, 4, 200)
t_plot_tensor = torch.tensor(t_plot, dtype=torch.float32).view(-1, 1)

with torch.no_grad():
    x_pred_damped = model(t_plot_tensor).numpy() # ผลทำนายจาก PINN ที่มีแรงต้าน

# พล็อตกราฟเปรียบเทียบ
plt.figure(figsize=(10, 5))
# พล็อตกราฟอุดมคติ (เส้นประสีเทา) เพื่อเป็นตัวเปรียบเทียบ
x_ideal = np.sin(omega_undamped * t_plot)
plt.plot(t_plot, x_ideal, label="Ideal (Undamped) - No Friction", linestyle="--", color="gray", alpha=0.5)

# พล็อตกราฟผลลัพธ์จาก AI (เส้นทึบสีน้ำเงิน) ที่เราใส่แรงต้าน c=0.5 ลงไป
plt.plot(t_plot, x_pred_damped, label=f"PINN Prediction (Damped, c={c})", color="blue", linewidth=2)

# พล็อตข้อมูลเซ็นเซอร์ 10 จุด (จุดสีแดง)
plt.scatter(t_data, x_data, label="Sensor Data (10 points)", color="red", zorder=5)

plt.title("Visualizing the Effect of Friction (Damping) in PINN")
plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.legend()
plt.grid(True)
plt.show()
